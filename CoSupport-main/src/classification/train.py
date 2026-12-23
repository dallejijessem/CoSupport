"""Entraînement / ré-entraînement du classifieur multi-tâche [REQ-C1-01, REQ-C1-02, REQ-D-02].

Usage :
    python -m src.classification.train [--retrain] [--epochs N] [--max-samples N] [--trigger X]

- Données : data/raw/tickets_historiques.csv (texte = sujet + ". " + corps), découpage stratifié
  train/val/test (graine de la config). Le jeu de test est découpé sur l'historique COMPLET avant
  tout sous-échantillonnage : il reste identique d'une version à l'autre (comparaison équitable).
- Ré-entraînement (REQ-D-02) : les corrections humaines (table `corrections`) remplacent
  l'étiquette du champ corrigé, sont dupliquées (sur-pondération) dans le jeu d'entraînement,
  puis marquées `used_in_model_version`.
- Perte = somme des 3 entropies croisées ; AdamW + warmup linéaire ; autocast fp16 sur CUDA.
- Sorties : models/classifier/<version>/ + CURRENT ; reports/classification/eval_<version>.{json,md}
  + matrices de confusion PNG + latest.md ; ModelVersion(active=True) en base si joignable.
- Analyse du seuil de confiance (REQ-C1-02) : part envoyée en revue et exactitude des tickets
  routés automatiquement pour des seuils de 0,40 à 0,90.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from src.common.config import category_for_team, data_path, get_config, path

from .model import TASKS, MultiTaskClassifier, _hf_cache, default_labels
from .predict import current_version, models_root, ticket_text

CORRECTION_WEIGHT = 3          # chaque correction est dupliquée 3 fois dans le jeu d'entraînement
TASK_FR = {"category": "Catégorie", "urgency": "Urgence", "sentiment": "Sentiment / frustration"}
THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- données
def load_history() -> pd.DataFrame:
    """Historique CSV -> colonnes text, category, urgency, sentiment, id."""
    df = pd.read_csv(data_path("raw", "tickets_historiques.csv"))
    out = pd.DataFrame({
        "id": df["id"],
        "text": [ticket_text(s, t) for s, t in zip(df["subject"], df["text"])],
        "category": df["true_category"], "urgency": df["true_urgency"], "sentiment": df["true_sentiment"],
    })
    return out.dropna(subset=["category", "urgency", "sentiment"]).reset_index(drop=True)


def split_data(df: pd.DataFrame, seed: int, max_samples: int | None):
    """Découpage stratifié (catégorie) 80/10/10 ; sous-échantillonnage du train seulement."""
    train_df, test_df = train_test_split(df, test_size=0.10, random_state=seed, stratify=df["category"])
    train_df, val_df = train_test_split(train_df, test_size=1 / 9, random_state=seed,
                                        stratify=train_df["category"])
    if max_samples and len(train_df) > max_samples:
        train_df, _ = train_test_split(train_df, train_size=max_samples, random_state=seed,
                                       stratify=train_df["category"])
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def load_corrections(labels: dict[str, list[str]]):
    """REQ-D-02 : exemples issus des corrections humaines (DB).

    Pour chaque ticket corrigé : étiquettes de départ = dernière prédiction (sinon vérité terrain
    stockée), puis la dernière correction de chaque champ remplace la valeur. Une correction
    d'équipe (`team`) est traduite en catégorie via la table équipe -> catégorie.
    Retourne (DataFrame d'exemples, liste des ids de corrections utilisées).
    """
    from sqlalchemy import select

    from src.common.db import Correction, Prediction, Ticket, init_db, session_scope

    init_db()
    rows, used_ids = [], []
    with session_scope() as s:
        corrs = s.scalars(select(Correction).order_by(Correction.created_at, Correction.id)).all()
        by_ticket: dict[str, list] = {}
        for c in corrs:
            by_ticket.setdefault(c.ticket_id, []).append(c)
        for tid, cs in by_ticket.items():
            t = s.get(Ticket, tid)
            if t is None:
                continue
            p = s.scalars(select(Prediction).where(Prediction.ticket_id == tid)
                          .order_by(Prediction.id.desc()).limit(1)).first()
            lab = {
                "category": (p.category if p else None) or t.true_category,
                "urgency": (p.urgency if p else None) or t.true_urgency,
                "sentiment": (p.sentiment if p else None) or t.true_sentiment,
            }
            ok_ids = []
            for c in cs:  # ordre chronologique : la dernière correction l'emporte
                field, value = c.field, c.new_value
                if field == "team":
                    field, value = "category", category_for_team(value)
                if field in TASKS and value in labels[field]:
                    lab[field] = value
                    ok_ids.append(c.id)
            if not ok_ids or any(lab[k] not in labels[k] for k in TASKS):
                continue
            rows.append({"id": tid, "text": ticket_text(t.subject, t.text), **lab})
            used_ids.extend(ok_ids)
    return pd.DataFrame(rows, columns=["id", "text", *TASKS]), used_ids


def _encode(df: pd.DataFrame, tokenizer, labels, max_len: int) -> list[dict]:
    enc = tokenizer(list(df["text"]), truncation=True, max_length=max_len)
    items = []
    for i in range(len(df)):
        item = {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}
        for t in TASKS:
            item[t] = labels[t].index(df[t].iloc[i])
        items.append(item)
    return items


def _batches(items: list[dict], batch_size: int, tokenizer, shuffle: bool, rng: random.Random):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), batch_size):
        chunk = [items[j] for j in idx[i:i + batch_size]]
        padded = tokenizer.pad([{"input_ids": c["input_ids"], "attention_mask": c["attention_mask"]}
                                for c in chunk], return_tensors="pt")
        y = {t: torch.tensor([c[t] for c in chunk]) for t in TASKS}
        yield padded["input_ids"], padded["attention_mask"], y


@torch.no_grad()
def _predict_items(model, items, tokenizer, device, batch_size=64) -> dict[str, np.ndarray]:
    model.eval()
    probs = {t: [] for t in TASKS}
    for ids, mask, _ in _batches(items, batch_size, tokenizer, False, random.Random(0)):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(ids.to(device), mask.to(device))
        for t in TASKS:
            probs[t].append(torch.softmax(logits[t].float(), -1).cpu().numpy())
    return {t: np.concatenate(probs[t]) for t in TASKS}


# --------------------------------------------------------------------------- évaluation
def evaluate(probs: dict[str, np.ndarray], df: pd.DataFrame, labels, out_dir: Path, version: str) -> dict:
    """Métriques par tâche + matrices de confusion PNG + analyse du seuil de confiance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics: dict = {"n_test": int(len(df)), "tasks": {}}
    preds = {}
    for t in TASKS:
        y_true = [labels[t].index(v) for v in df[t]]
        y_pred = probs[t].argmax(1)
        preds[t] = (np.array(y_true), y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels[t]))))
        png = out_dir / f"confusion_{t}_{version}.png"
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels[t])), labels[t], rotation=35, ha="right")
        ax.set_yticks(range(len(labels[t])), labels[t])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
        ax.set_title(f"{TASK_FR[t]} — {version}")
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        plt.close(fig)
        metrics["tasks"][t] = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "report": classification_report(y_true, y_pred, labels=list(range(len(labels[t]))),
                                            target_names=labels[t], output_dict=True, zero_division=0),
            "confusion_matrix": cm.tolist(),
            "confusion_png": png.name,
        }
    # Analyse du seuil (REQ-C1-02, ADR-09) : confiance = min(conf catégorie, conf urgence)
    conf = np.minimum(probs["category"].max(1), probs["urgency"].max(1))
    cat_ok = preds["category"][0] == preds["category"][1]
    urg_ok = preds["urgency"][0] == preds["urgency"][1]
    analysis = []
    for th in THRESHOLDS:
        auto = conf >= th
        analysis.append({
            "threshold": th,
            "share_review": round(float(1 - auto.mean()), 4),
            "n_auto": int(auto.sum()),
            "routing_accuracy_auto": round(float(cat_ok[auto].mean()), 4) if auto.any() else None,
            "urgency_accuracy_auto": round(float(urg_ok[auto].mean()), 4) if auto.any() else None,
            "routing_accuracy_review": round(float(cat_ok[~auto].mean()), 4) if (~auto).any() else None,
        })
    metrics["threshold_analysis"] = analysis
    metrics["confidence_threshold"] = float(get_config()["classifier"]["confidence_threshold"])
    return metrics


def write_reports(result: dict, labels, out_dir: Path) -> tuple[Path, Path]:
    version, m = result["version"], result["metrics"]
    jpath = out_dir / f"eval_{version}.json"
    jpath.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    L = [f"# Rapport d'évaluation du classifieur — {version}", "",
         "Exigences : REQ-C1-01 (modèle multi-tâche, F1 macro, matrices de confusion), "
         "REQ-C1-02 (seuil de confiance), REQ-D-02 (ré-entraînement avec corrections).", "",
         "## Contexte", "",
         f"- Modèle : `{result['base_model']}` — un encodeur partagé + 3 têtes (catégorie, urgence, sentiment) "
         f"— initialisé depuis `{result.get('init_from', result['base_model'])}`",
         f"- Déclencheur : `{result['trigger']}` — ré-entraînement : {'oui' if result['retrain'] else 'non'}",
         f"- Exemples : {result['n_train']} entraînement (dont {result['n_correction_examples']} issus de "
         f"{result['n_corrections']} corrections humaines), {result['n_val']} validation, {m['n_test']} test",
         f"- Époques : {result['epochs']} — taille de lot : {result['batch_size']} — lr : {result['lr']} — "
         f"max_len : {result['max_len']}",
         f"- Matériel : `{result['device']}` — durée d'entraînement : {result['train_seconds']:.0f} s",
         "- Jeu de test : 10 % de l'historique, stratifié par catégorie, identique entre versions (graine fixe).",
         "", "## Résultats par tâche (jeu de test)", "",
         "| Tâche | Exactitude | F1 macro |", "|---|---|---|"]
    for t in TASKS:
        L.append(f"| {TASK_FR[t]} | {m['tasks'][t]['accuracy']:.3f} | {m['tasks'][t]['f1_macro']:.3f} |")
    for t in TASKS:
        rep = m["tasks"][t]["report"]
        L += ["", f"### {TASK_FR[t]}", "", "| Classe | Précision | Rappel | F1 | Support |", "|---|---|---|---|---|"]
        for lab in labels[t]:
            r = rep[lab]
            L.append(f"| {lab} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |")
        L += ["", f"![Matrice de confusion {TASK_FR[t]}]({m['tasks'][t]['confusion_png']})"]
    L += ["", "## Analyse du seuil de confiance (REQ-C1-02, ADR-09)", "",
          "Confiance = min(probabilité max catégorie, probabilité max urgence). Sous le seuil, le ticket "
          "n'est pas routé automatiquement et part en file de revue humaine.", "",
          "| Seuil | Part en revue | Tickets routés auto | Routage correct (auto) | Urgence correcte (auto) | Routage correct (revue) |",
          "|---|---|---|---|---|---|"]
    fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    for a in m["threshold_analysis"]:
        mark = " **(retenu)**" if abs(a["threshold"] - m["confidence_threshold"]) < 1e-9 else ""
        L.append(f"| {a['threshold']:.2f}{mark} | {a['share_review']:.1%} | {a['n_auto']} | "
                 f"{fmt(a['routing_accuracy_auto'])} | {fmt(a['urgency_accuracy_auto'])} | "
                 f"{fmt(a['routing_accuracy_review'])} |")
    lo, hi = m["threshold_analysis"][0], m["threshold_analysis"][-1]
    L += ["", f"Lecture : de {lo['threshold']:.2f} à {hi['threshold']:.2f}, la part en revue passe de "
          f"{lo['share_review']:.1%} à {hi['share_review']:.1%} ; l'exactitude de l'urgence sur les tickets routés "
          f"automatiquement passe de {fmt(lo['urgency_accuracy_auto'])} à {fmt(hi['urgency_accuracy_auto'])} et celle "
          f"du routage (catégorie) de {fmt(lo['routing_accuracy_auto'])} à {fmt(hi['routing_accuracy_auto'])}. "
          "Une erreur de catégorie qui ne baisse pas avec le seuil vient surtout du bruit d'étiquetage injecté (5 %, "
          "ADR-01) : ces tickets sont prédits avec confiance mais leur étiquette est fausse. Le seuil retenu limite la "
          "charge de revue tout en filtrant les tickets ambigus.", "",
          "Limite : données synthétiques (ADR-01), les scores sont optimistes par rapport à des tickets réels."]
    mpath = out_dir / f"eval_{version}.md"
    mpath.write_text("\n".join(L) + "\n", encoding="utf-8")
    shutil.copyfile(mpath, out_dir / "latest.md")
    return jpath, mpath


def register_version(result: dict, used_correction_ids: list[int]) -> bool:
    """Enregistre ModelVersion(active=True) et marque les corrections utilisées (REQ-D-02)."""
    try:
        from sqlalchemy import update

        from src.common.db import Correction, ModelVersion, init_db, session_scope

        init_db()
        with session_scope() as s:
            s.execute(update(ModelVersion).values(active=False))
            s.add(ModelVersion(
                version=result["version"], path=result["path"],
                metrics={t: {k: result["metrics"]["tasks"][t][k] for k in ("accuracy", "f1_macro")}
                         for t in TASKS},
                n_train=result["n_train"], n_corrections=result["n_corrections"],
                trigger=result["trigger"], active=True))
            if used_correction_ids:
                s.execute(update(Correction).where(Correction.id.in_(used_correction_ids))
                          .values(used_in_model_version=result["version"]))
        return True
    except Exception as exc:  # la base est optionnelle pour l'entraînement
        print(f"[train] base indisponible, version non enregistrée : {exc.__class__.__name__}: {exc}")
        return False


# --------------------------------------------------------------------------- entraînement
def train(retrain: bool = False, epochs: int | None = None, max_samples: int | None = None,
          trigger: str = "initial") -> dict:
    """Entraîne (ou ré-entraîne) le modèle ; retourne {"version","metrics","path","n_corrections",...}."""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    cfg = get_config()
    ccfg = cfg["classifier"]
    seed = int(cfg["seed"])
    _seed_all(seed)
    if epochs is None:
        epochs = int(ccfg["retrain_epochs"] if retrain else ccfg["epochs"])
    if max_samples is None:
        max_samples = int(ccfg["retrain_max_samples"] if retrain else ccfg["max_train_samples"])
    batch_size, lr, max_len = int(ccfg["batch_size"]), float(ccfg["lr"]), int(ccfg["max_len"])
    # CLASSIFIER_DEVICE=cpu force le CPU (ex. mesurer le temps du ré-entraînement Airflow sur un poste avec GPU)
    device = os.environ.get("CLASSIFIER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    labels = default_labels()
    version = "v" + datetime.now().strftime("%Y%m%d-%H%M%S")

    # Données
    train_df, val_df, test_df = split_data(load_history(), seed, max_samples)
    corr_df, used_ids = pd.DataFrame(columns=["id", "text", *TASKS]), []
    if retrain:
        try:
            corr_df, used_ids = load_corrections(labels)
        except Exception as exc:
            print(f"[train] corrections indisponibles ({exc.__class__.__name__}: {exc}) : ré-entraînement sans corrections")
        if len(corr_df):
            # le texte corrigé l'emporte sur un éventuel doublon historique, puis sur-pondération
            train_df = train_df[~train_df["id"].isin(corr_df["id"])]
            train_df = pd.concat([train_df] + [corr_df] * CORRECTION_WEIGHT, ignore_index=True)

    # Ré-entraînement : reprise à chaud depuis le modèle courant (CURRENT) -> une époque courte sur CPU
    # suffit à intégrer les corrections sans repartir de camembert-base. Sinon : encodeur pré-entraîné.
    init_from = ccfg["base_model"]
    prev = current_version() if retrain else None
    if prev and (models_root() / prev / "heads.pt").exists():
        model, tokenizer, meta = MultiTaskClassifier.load(models_root() / prev, device=device)
        if meta["labels"] != labels:
            raise ValueError("Current model labels differ from the config: full retraining required")
        model.train()
        init_from = prev
    else:
        tokenizer = AutoTokenizer.from_pretrained(ccfg["base_model"], cache_dir=_hf_cache())
        model = MultiTaskClassifier.from_pretrained_base(ccfg["base_model"], labels).to(device)
    print(f"[train] {version} init={init_from} device={device} train={len(train_df)} val={len(val_df)} test={len(test_df)} "
          f"corrections={len(used_ids)} epochs={epochs}")
    # Plongements lexicaux gelés (24,6 M paramètres) : ~300 Mo de gradients + états AdamW en moins,
    # utile sur GPU 4 Go ; effet négligeable sur la qualité pour du fine-tuning court.
    model.encoder.embeddings.word_embeddings.weight.requires_grad_(False)
    tr_items = _encode(train_df, tokenizer, labels, max_len)
    va_items = _encode(val_df, tokenizer, labels, max_len)
    te_items = _encode(test_df, tokenizer, labels, max_len)

    optim = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr},
        # têtes neuves : lr x10 ; reprise à chaud : même lr que l'encodeur (ne pas casser les têtes apprises)
        {"params": model.heads.parameters(), "lr": lr if init_from != ccfg["base_model"] else lr * 10},
    ], weight_decay=0.01)
    steps = epochs * math.ceil(len(tr_items) / batch_size)
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    rng = random.Random(seed)
    history = []
    # micro-lot (accumulation de gradient) : GTX 1650 Ti 4 Go -> 8 par défaut sur CUDA
    micro = int(os.environ.get("CLASSIFIER_MICRO_BATCH", 8 if device == "cuda" else batch_size))

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for step, (ids, mask, y) in enumerate(_batches(tr_items, batch_size, tokenizer, True, rng), 1):
            while True:  # accumulation de gradient ; micro-lot divisé par 2 en cas de manque de mémoire GPU
                try:
                    optim.zero_grad(set_to_none=True)
                    batch_loss = 0.0
                    for a in range(0, len(ids), micro):
                        sl = slice(a, a + micro)
                        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                            logits = model(ids[sl].to(device), mask[sl].to(device))
                            loss = sum(loss_fn(logits[t].float(), y[t][sl].to(device)) for t in TASKS)
                            loss = loss * (len(ids[sl]) / len(ids))
                        scaler.scale(loss).backward()
                        batch_loss += loss.item()
                    break
                except RuntimeError as exc:  # torch.OutOfMemoryError ou « CUDA error: out of memory »
                    if "out of memory" not in str(exc) or micro <= 1:
                        raise
                    logits = loss = None
                    optim.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro = max(1, micro // 2)
                    print(f"[train] mémoire GPU insuffisante : micro-lot réduit à {micro}", flush=True)
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            tot += batch_loss
            n += 1
            if step % 50 == 0:
                print(f"[train] époque {ep} pas {step} perte={tot / n:.4f} ({time.time() - t0:.0f} s)", flush=True)
        vp = _predict_items(model, va_items, tokenizer, device)
        val = {t: round(float(f1_score([labels[t].index(v) for v in val_df[t]], vp[t].argmax(1),
                                       average="macro")), 4) for t in TASKS}
        history.append({"epoch": ep, "train_loss": round(tot / max(n, 1), 4), "val_f1_macro": val})
        print(f"[train] fin époque {ep} : perte={tot / max(n, 1):.4f} val F1 macro={val}", flush=True)
    train_seconds = time.time() - t0

    # Sauvegarde
    root = path("classifier_dir")
    out = root / version
    model.save(out, tokenizer, extra={"max_len": max_len, "base_model": ccfg["base_model"], "version": version})
    (root / "CURRENT").write_text(version, encoding="utf-8")

    # Évaluation sur le test
    rep_dir = path("reports_dir") / "classification"
    rep_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(_predict_items(model, te_items, tokenizer, device), test_df, labels, rep_dir, version)
    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    result = {
        "version": version, "path": str(out), "metrics": metrics, "n_corrections": len(used_ids),
        "n_correction_examples": int(len(corr_df) * CORRECTION_WEIGHT), "n_train": len(train_df),
        "n_val": len(val_df), "retrain": retrain, "trigger": trigger, "epochs": epochs,
        "batch_size": batch_size, "lr": lr, "max_len": max_len, "device": device,
        "base_model": ccfg["base_model"], "init_from": init_from, "train_seconds": round(train_seconds, 1),
        "model_size_mb": round(size_mb, 1), "history": history,
    }
    write_reports(result, labels, rep_dir)
    result["registered_in_db"] = register_version(result, used_ids)
    print("[train] terminé : " + ", ".join(
        f"{t} F1={metrics['tasks'][t]['f1_macro']:.3f}" for t in TASKS) + f" ({train_seconds:.0f} s)")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Entraînement du classifieur multi-tâche [REQ-C1-01, REQ-D-02]")
    ap.add_argument("--retrain", action="store_true", help="intègre les corrections humaines (REQ-D-02)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--trigger", default=None, help="initial | planifie | derive | manuel")
    a = ap.parse_args()
    trigger = a.trigger or ("planifie" if a.retrain else "initial")
    res = train(retrain=a.retrain, epochs=a.epochs, max_samples=a.max_samples, trigger=trigger)
    print(json.dumps({k: res[k] for k in ("version", "path", "n_corrections", "train_seconds", "model_size_mb")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
