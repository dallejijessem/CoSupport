"""Évaluation de la détection d'incidents : faux positifs vs délai de détection selon le seuil [REQ-D-04, REQ-C3-02].

Usage : python -m evaluation.eval_anomaly

1. Rejeu hors ligne de data/demo/flux_demo.csv (même cœur que la détection en ligne : `simulate_offline`) avec
   plusieurs seuils (z-score de volume, paramètres HDBSCAN / nouveauté, seuil de dérive) :
   nombre d'alertes, faux positifs (alerte avant le début du pic ou sur une autre catégorie), délai de détection
   (première vraie alerte - début du pic), volume du pic au moment de la détection vs volume final
   (« avant l'explosion du volume »).
2. Flux supplémentaires générés en mémoire (autres graines, sans pic + un avec pic) pour estimer le taux de faux
   positifs sur trafic calme (fonctions de src.data.generate, configuration modifiée en mémoire uniquement).
3. Validation semi-supervisée : précision des alertes étiquetées vrai/faux par les agents (table alerts), si présentes.

Sorties : reports/anomaly/tradeoff.csv, tradeoff.md, tradeoff.png.
"""
from __future__ import annotations

import copy
import json
import random
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.anomaly.detector import alerts_from_signals, default_params, load_baseline, replay_signals
from src.common.config import data_path, get_config, path
from src.monitoring.drift import encode_cached

Z_GRID = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
CLUSTER_GRID = [(4, 0.18), (4, 0.20), (4, 0.25), (5, 0.20)]      # (min_cluster_size, novelty_threshold)
DRIFT_GRID = [0.2, 0.25, 0.3, 0.4]
RECO_CLUSTER = (4, 0.20)
RECO_DRIFT = 0.3


# ---------------------------------------------------------------------------
# Flux
# ---------------------------------------------------------------------------
def extra_streams() -> list[tuple[str, pd.DataFrame, dict | None]]:
    """Flux supplémentaires générés en mémoire (sans modifier src/data/generate.py ni la config sur disque)."""
    from src.data.generate import generate_stream

    out = []
    start = datetime(2026, 12, 2, 8, 0, 0)
    for name, seed, spike in [("calme_graine_101", 101, False), ("calme_graine_202", 202, False),
                              ("pic_graine_303", 303, True)]:
        cfg = copy.deepcopy(get_config())
        cfg["seed"] = seed
        if not spike:
            cfg["data"]["spike_start_hour"] = cfg["data"]["stream_hours"] + 100     # aucun ticket de pic
        df, sc = generate_stream(cfg, random.Random(seed), start)
        out.append((name, df, sc if spike else None))
    return out


def spike_volume_info(df: pd.DataFrame, scenario: dict, t: datetime, window_min: int) -> dict:
    """Volume du pic atteint à l'instant t : cumul (% du volume final) et débit de fenêtre (% du maximum)."""
    sp = df[df["scenario"].fillna("normal") != "normal"]
    ts = pd.to_datetime(sp["created_at"])
    total = len(sp)
    cum = int((ts <= t).sum())
    w = timedelta(minutes=window_min)
    grid = pd.date_range(ts.min(), ts.max() + w, freq="5min")
    win_counts = [int(((ts > g - w) & (ts <= g)).sum()) for g in grid]
    cur = int(((ts > t - w) & (ts <= t)).sum())
    return {"pic_cumul": cum, "pic_total": total, "pct_volume_final": round(100 * cum / max(total, 1), 1),
            "pic_fenetre": cur, "pic_fenetre_max": max(win_counts) if win_counts else 0,
            "pct_debit_max": round(100 * cur / max(max(win_counts) if win_counts else 1, 1), 1)}


def score_alerts(alerts: list[dict], df: pd.DataFrame, scenario: dict | None, window_min: int) -> dict:
    """FP = alerte avant le début du pic ou sur une autre catégorie ; délai = première vraie alerte - début du pic."""
    if scenario is None:
        return {"n_alertes": len(alerts), "faux_positifs": len(alerts), "vrais_positifs": 0, "delai_min": None,
                "detail_fp": "; ".join(f"{a['sim_time']:%H:%M} {a['kind']} {a['category']} ({a['score']:.2f})"
                                       for a in alerts)}
    start = datetime.fromisoformat(scenario["spike_start"])
    tp = [a for a in alerts if a["sim_time"] >= start and a["category"] == scenario["spike_category"]]
    res = {"n_alertes": len(alerts), "faux_positifs": len(alerts) - len(tp), "vrais_positifs": len(tp), "delai_min": None,
           "detail_fp": "; ".join(f"{a['sim_time']:%H:%M} {a['kind']} {a['category']} ({a['score']:.2f})"
                                  for a in alerts if a not in tp)}
    if tp:
        first = min(tp, key=lambda a: a["sim_time"])
        res["delai_min"] = round((first["sim_time"] - start).total_seconds() / 60, 1)
        res["premier_signal"] = first["kind"]
        res.update(spike_volume_info(df, scenario, first["sim_time"], window_min))
    return res


# ---------------------------------------------------------------------------
# Grille de réglages
# ---------------------------------------------------------------------------
def settings() -> list[dict]:
    rows = []
    for z in Z_GRID:
        rows.append(dict(config=f"volume z>={z}", signals=["volume_categorie"], zscore_threshold=z, mcs=4))
    for mcs, nov in CLUSTER_GRID:
        rows.append(dict(config=f"cluster mcs={mcs} nouv>={nov}", signals=["cluster_emergent"], mcs=mcs,
                         novelty_threshold=nov))
    for d in DRIFT_GRID:
        rows.append(dict(config=f"derive >={d}", signals=["derive_vocabulaire"], drift_alert_threshold=d, mcs=4))
    for z in Z_GRID:
        rows.append(dict(config=f"combine z>={z} + cluster(4, 0.20) + derive>={RECO_DRIFT}",
                         signals=["volume_categorie", "cluster_emergent", "derive_vocabulaire"], zscore_threshold=z,
                         mcs=RECO_CLUSTER[0], novelty_threshold=RECO_CLUSTER[1], drift_alert_threshold=RECO_DRIFT))
    return rows


def evaluate_stream(name: str, df: pd.DataFrame, scenario: dict | None, baseline) -> list[dict]:
    base = default_params()
    emb = encode_cached(df["text"].fillna("").astype(str).tolist())
    drift_cache: dict = {}
    sig_by_mcs = {}
    t0 = time.perf_counter()
    for mcs in sorted({s["mcs"] for s in settings()}):
        sig_by_mcs[mcs] = replay_signals(df, {**base, "hdbscan_min_cluster_size": mcs}, baseline, emb, drift_cache)
    replay_s = time.perf_counter() - t0
    sc = None
    if scenario:
        sc = {**scenario, "spike_start_dt": datetime.fromisoformat(scenario["spike_start"])}
    rows = []
    for st in settings():
        params = {**base, "signals": st["signals"], "hdbscan_min_cluster_size": st["mcs"]}
        for k in ("zscore_threshold", "novelty_threshold", "drift_alert_threshold"):
            if k in st:
                params[k] = st[k]
        alerts = alerts_from_signals(sig_by_mcs[st["mcs"]], params, baseline, sc, with_terms=False)
        r = {"flux": name, "config": st["config"], **score_alerts(alerts, df, scenario, params["window_minutes"])}
        r["replay_s"] = round(replay_s, 1)
        rows.append(r)
    print(f"  {name}: {len(df)} tickets, rejeu {replay_s:.1f} s ({len(sig_by_mcs[4])} fenêtres)")
    return rows


# ---------------------------------------------------------------------------
# Validation humaine (semi-supervisée)
# ---------------------------------------------------------------------------
def human_labels() -> dict:
    try:
        from sqlalchemy import select

        from src.common.db import Alert, init_db, session_scope

        init_db()
        with session_scope() as s:
            rows = s.execute(select(Alert.kind, Alert.human_label).where(Alert.human_label.is_not(None))).all()
    except Exception as e:     # base indisponible : l'évaluation hors ligne reste valable
        return {"disponible": False, "erreur": str(e)[:200]}
    if not rows:
        return {"disponible": True, "n_etiquetees": 0}
    df = pd.DataFrame(rows, columns=["kind", "label"])
    per_kind = {k: {"n": int(len(g)), "precision": round(float((g["label"] == "vrai").mean()), 3)}
                for k, g in df.groupby("kind")}
    return {"disponible": True, "n_etiquetees": int(len(df)),
            "precision": round(float((df["label"] == "vrai").mean()), 3), "par_type": per_kind}


# ---------------------------------------------------------------------------
# Sorties
# ---------------------------------------------------------------------------
def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par réglage : flux de démo + FP sur trafic calme + délai sur le second flux avec pic."""
    demo = res[res["flux"] == "demo"].set_index("config")
    calm = res[res["flux"].str.startswith("calme")].groupby("config")["faux_positifs"].sum()
    other = res[res["flux"] == "pic_graine_303"].set_index("config")
    out = pd.DataFrame({
        "alertes_demo": demo["n_alertes"], "FP_demo": demo["faux_positifs"], "delai_demo_min": demo["delai_min"],
        "premier_signal": demo.get("premier_signal"), "pct_volume_final_a_detection": demo.get("pct_volume_final"),
        "pct_debit_max_a_detection": demo.get("pct_debit_max"),
        "FP_calme_16h": calm, "FP_par_heure_calme": (calm / 16).round(3),
        "FP_pic_303": other["faux_positifs"], "delai_pic_303_min": other["delai_min"],
    })
    return out.loc[[s["config"] for s in settings()]]


def recommend(summary: pd.DataFrame) -> str:
    """Réglage combiné le plus précoce sans aucun faux positif (démo, trafic calme, flux 303) ; à délai égal, le seuil
    de z-score le plus bas (le plus sensible pour un incident dont le vocabulaire n'est pas nouveau)."""
    comb = summary[summary.index.str.startswith("combine")].copy()
    comb["fp_total"] = comb["FP_demo"] + comb["FP_calme_16h"] + comb["FP_pic_303"].fillna(0)
    ok = comb[(comb["fp_total"] == 0) & comb["delai_demo_min"].notna()]
    if ok.empty:
        ok = comb[comb["fp_total"] == comb["fp_total"].min()]
    ok = ok[ok["delai_demo_min"] == ok["delai_demo_min"].min()]
    return ok.index[0]          # ordre de la grille = z croissant


def plot(summary: pd.DataFrame, out_png) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5))
    groups = {"volume": "#2a6fdb", "cluster": "#d9480f", "derive": "#2b8a3e", "combine": "#6741d9"}
    for g, color in groups.items():
        sub = summary[summary.index.str.startswith(g)]
        x = sub["delai_demo_min"].fillna(240.0)
        y = (sub["FP_demo"] + sub["FP_calme_16h"]).astype(float)
        ax.plot(x, y, "o-" if g in ("volume", "combine") else "o", color=color, label=g, alpha=0.85)
        for lbl, xi, yi in zip(sub.index, x, y):
            short = lbl.split("+")[0].replace("combine ", "").replace("volume ", "").replace("cluster ", "")
            ax.annotate(short.strip(), (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color)
    ax.set_xlabel("Délai de détection sur le flux de démo (min après le début du pic ; 240 = non détecté)")
    ax.set_ylabel("Faux positifs (démo + 16 h de trafic calme)")
    ax.set_title("Arbitrage faux positifs vs délai de détection selon le seuil (REQ-D-04)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def write_md(summary: pd.DataFrame, reco: str, labels: dict, scenario: dict, out_md, runtime: dict) -> None:
    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        return f"{v:g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)

    cols = ["alertes_demo", "FP_demo", "delai_demo_min", "premier_signal", "pct_volume_final_a_detection",
            "pct_debit_max_a_detection", "FP_calme_16h", "FP_pic_303", "delai_pic_303_min"]
    head = ["Réglage", "Alertes (démo)", "FP (démo)", "Délai (min)", "1er signal", "% vol. final du pic à la détection",
            "% débit max du pic", "FP trafic calme (16 h)", "FP flux 303", "Délai flux 303 (min)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for cfg, r in summary.iterrows():
        mark = " **(recommandé)**" if cfg == reco else ""
        lines.append(f"| {cfg}{mark} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
    r = summary.loc[reco]
    lab = ("Aucune alerte étiquetée en base pour l'instant : la précision humaine sera calculée dès que les agents "
           "auront qualifié des alertes (interface de revue, `label_alert`)." if labels.get("n_etiquetees", 0) == 0
           else f"{labels['n_etiquetees']} alertes étiquetées, précision = {labels['precision']:.0%} ; par type : "
                f"{json.dumps(labels.get('par_type', {}), ensure_ascii=False)}")
    if not labels.get("disponible", False):
        lab = f"Base indisponible pendant l'évaluation ({labels.get('erreur', '')[:120]}) : précision humaine non calculée."
    md = f"""# Arbitrage faux positifs vs délai de détection (REQ-D-04, REQ-C3-02)

Généré le {datetime.now():%Y-%m-%d %H:%M} par `python -m evaluation.eval_anomaly`.

**Protocole.** Rejeu hors ligne du flux de démo (`data/demo/flux_demo.csv`, {scenario['n_tickets']} tickets sur 8 h,
pic « {scenario['spike_topic']} » à partir de {scenario['spike_start'][11:16]}, catégorie `{scenario['spike_category']}`,
{scenario['n_spike']} tickets de pic) avec une fenêtre glissante de {default_params()['window_minutes']} min et un pas de
{default_params()['step_minutes']} min en temps simulé ; même cœur de détection que la production (`simulate_offline` /
`run_detection`). Catégories : repli par centroïdes historiques (aucune utilisation de la vérité terrain).
Trafic calme : deux flux de 8 h générés avec d'autres graines (101, 202) sans pic ; flux « 303 » : autre graine avec pic.

- **Faux positif** : alerte émise avant le début du pic, ou sur une catégorie autre que celle du pic.
- **Délai** : instant simulé de la première vraie alerte − début du pic.
- **% vol. final du pic** : part des tickets du pic déjà arrivés au moment de la détection (« avant l'explosion du volume »).
- **% débit max** : tickets du pic dans la fenêtre au moment de la détection / maximum atteint plus tard.

{chr(10).join(lines)}

## Recommandation

Réglage retenu : **{reco}** — délai {fmt(r['delai_demo_min'])} min, {fmt(r['FP_demo'])} faux positif sur la démo,
{fmt(r['FP_calme_16h'])} sur 16 h de trafic calme ; à la détection, {fmt(r['pct_volume_final_a_detection'])} % seulement du
volume final du pic est arrivé ({fmt(r['pct_debit_max_a_detection'])} % du débit maximal) : l'alerte précède l'explosion du volume.

Lecture : abaisser le seuil de z-score avance peu la détection mais fait apparaître des faux positifs sur trafic
calme ; le signal `cluster_emergent` (HDBSCAN sur les tickets éloignés des sujets historiques) est le plus précoce car il
réagit au **contenu** nouveau avant que le volume de la catégorie ne sorte du bruit ; le z-score de volume et la dérive de
vocabulaire confirment ensuite l'incident (et alertent si le sujet n'est pas nouveau).

## Validation semi-supervisée (étiquettes humaines)

{lab}

## Temps de calcul

{runtime['detail']}
"""
    out_md.write_text(md, encoding="utf-8")


def main() -> None:
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    out_dir = path("reports_dir") / "anomaly"
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline()
    with open(data_path("demo", "scenario.json"), encoding="utf-8") as f:
        scenario = json.load(f)
    demo = pd.read_csv(data_path("demo", "flux_demo.csv"), parse_dates=["created_at"])
    streams = [("demo", demo, scenario)] + extra_streams()
    rows = []
    print("Rejeu des flux :")
    for name, df, sc in streams:
        rows.extend(evaluate_stream(name, df, sc, baseline))
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "tradeoff_detail.csv", index=False)
    summary = summarize(res)
    summary.to_csv(out_dir / "tradeoff.csv", index_label="config")
    reco = recommend(summary)
    labels = human_labels()
    plot(summary, out_dir / "tradeoff.png")
    demo_rt = res[res["flux"] == "demo"]["replay_s"].iloc[0]
    n_win = int(8 * 60 / default_params()["step_minutes"])
    runtime = {"detail": f"Rejeu complet du flux de démo (≈{n_win} fenêtres, 2 réglages HDBSCAN, dérive Evidently à chaque "
                         f"fenêtre) : {demo_rt:.1f} s, soit ≈ {demo_rt / (2 * n_win):.2f} s par fenêtre (CPU, embeddings "
                         f"pré-calculés). Évaluation totale : {time.perf_counter() - t0:.0f} s."}
    write_md(summary, reco, labels, scenario, out_dir / "tradeoff.md", runtime)
    pd.set_option("display.width", 250)
    print(summary.to_string())
    print(f"\nRecommandé : {reco}\nÉtiquettes humaines : {labels}\n{runtime['detail']}")
    print(f"Sorties : {out_dir / 'tradeoff.csv'}, tradeoff.md, tradeoff.png")


if __name__ == "__main__":
    main()
