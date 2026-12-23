"""Dérive des embeddings avec EvidentlyAI — UN SEUL calcul, DEUX usages [REQ-D-01, REQ-C3-03, LIV-03, ADR-15].

`embedding_drift(ref_texts, cur_texts)` est l'unique calcul de dérive du projet :
1. **maintenance** (REQ-D-01 / LIV-03) : `weekly_drift_report()` compare un échantillon historique aux tickets
   des 7 derniers jours (temps simulé) ; si la dérive dépasse `drift.share_drifted_threshold`,
   `DriftRun.triggered_retrain = True` et le DAG Airflow déclenche le ré-étiquetage / ré-entraînement ;
2. **incident** (REQ-C3-03) : `src.anomaly.detector` appelle la MÊME fonction sur la fenêtre glissante courante ;
   un score >= `anomaly.drift_alert_threshold` produit une alerte métier `derive_vocabulaire`.

Méthode (choix documenté) :
- embeddings sentence-transformers (`src.common.embeddings.encode`, 384 dim., normalisés L2) ;
- ACP ajustée sur la référence (`drift.n_components` composantes) : réduit le bruit et rend le test par colonne
  pertinent ;
- Evidently `DataDriftTable` (legacy API 0.4.x) sur les composantes, **test de Kolmogorov-Smirnov** (p < 0.05)
  imposé pour toutes les colonnes. Par défaut Evidently choisit Wasserstein dès que la référence dépasse 1000 lignes ;
  or la distance de Wasserstein ne tient pas compte de la taille de l'échantillon courant et déclenche à tort
  sur une petite fenêtre (≈ 30-60 tickets en détection d'incident). K-S intègre la taille d'échantillon : un seul test
  convient aux deux usages (fenêtre de 30 min ET semaine).
- score = part des composantes en dérive, dans [0, 1] ; `drift_detected = score >= drift.share_drifted_threshold`.
  `EmbeddingsDriftMetric` (classifieur de domaine) a été écarté pour le score : il entraîne un modèle à chaque appel
  (plus lent, instable sur 30 tickets) ; il est en revanche ajouté au rapport HTML hebdomadaire à titre indicatif.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ROOT, data_path, get_config, path
from src.common.embeddings import encode
from src.monitoring.format_metrics import LABELS, format_metrics, row_format_features

KS_THRESHOLD = 0.05            # seuil de p-value du test K-S par composante
_EMB_CACHE: dict[str, np.ndarray] = {}     # texte -> embedding (évite de ré-encoder la référence à chaque fenêtre)
_PCA_CACHE: dict[str, object] = {}         # empreinte de la référence -> ACP ajustée


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def encode_cached(texts: list[str]) -> np.ndarray:
    """Encode avec cache mémoire par texte (les mêmes textes de référence reviennent à chaque fenêtre)."""
    texts = [str(t) if t is not None else "" for t in texts]
    missing = list(dict.fromkeys(t for t in texts if t not in _EMB_CACHE))
    if missing:
        for t, e in zip(missing, encode(missing)):
            _EMB_CACHE[t] = e
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    return np.stack([_EMB_CACHE[t] for t in texts]).astype(np.float32)


def _fingerprint(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _fit_pca(ref_emb: np.ndarray, n_components: int):
    from sklearn.decomposition import PCA

    key = f"{_fingerprint(ref_emb)}:{n_components}"
    if key not in _PCA_CACHE:
        n = int(min(n_components, ref_emb.shape[0] - 1, ref_emb.shape[1]))
        _PCA_CACHE[key] = PCA(n_components=max(n, 1), random_state=get_config()["seed"]).fit(ref_emb)
    return _PCA_CACHE[key]


def _components_frames(ref_emb: np.ndarray, cur_emb: np.ndarray, n_components: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    pca = _fit_pca(ref_emb, n_components)
    cols = [f"acp_{i + 1:02d}" for i in range(pca.n_components_)]
    return (pd.DataFrame(pca.transform(ref_emb), columns=cols),
            pd.DataFrame(pca.transform(cur_emb), columns=cols))


def _drift_table_metric(columns: list[str]):
    from evidently.metrics import DataDriftTable

    return DataDriftTable(columns=columns, stattest="ks", stattest_threshold=KS_THRESHOLD)


def _column_mapping(numerical: list[str]):
    from evidently import ColumnMapping

    return ColumnMapping(numerical_features=numerical, categorical_features=[], target=None, prediction=None)


def _parse_drift_table(result: dict) -> tuple[float, dict]:
    by_col = result.get("drift_by_columns", {})
    details = {c: {"p_value": round(float(v.get("drift_score", float("nan"))), 5), "derive": bool(v.get("drift_detected"))}
               for c, v in by_col.items()}
    n = int(result.get("number_of_columns", len(by_col)) or 0)
    n_drift = int(result.get("number_of_drifted_columns", sum(d["derive"] for d in details.values())))
    score = float(result.get("share_of_drifted_columns", n_drift / n if n else 0.0))
    return score, details


# ---------------------------------------------------------------------------
# Calcul unique de dérive (deux usages)
# ---------------------------------------------------------------------------
def embedding_drift(ref_texts: list[str], cur_texts: list[str], *, ref_emb: np.ndarray | None = None,
                    cur_emb: np.ndarray | None = None, threshold: float | None = None) -> dict:
    """Dérive des embeddings entre une référence et un lot courant (EvidentlyAI) [REQ-D-01, REQ-C3-03].

    MÊME fonction pour la maintenance du modèle (rapport hebdomadaire, déclenchement du ré-entraînement)
    et pour la détection d'incident (fenêtre glissante -> alerte `derive_vocabulaire`).

    `ref_emb` / `cur_emb` : embeddings déjà calculés (optionnels, pour éviter de ré-encoder).
    Retourne {"score": part des composantes ACP en dérive dans [0,1], "drift_detected": bool,
              "details": {"n_ref","n_cur","n_components","n_drifted","stattest","columns": {acp_i: {p_value, derive}}}}.
    """
    cfg = get_config()["drift"]
    threshold = cfg["share_drifted_threshold"] if threshold is None else threshold
    ref_emb = encode_cached(list(ref_texts)) if ref_emb is None else np.asarray(ref_emb, dtype=np.float32)
    cur_emb = encode_cached(list(cur_texts)) if cur_emb is None else np.asarray(cur_emb, dtype=np.float32)
    if len(ref_emb) < 10 or len(cur_emb) < 5:
        return {"score": 0.0, "drift_detected": False,
                "details": {"n_ref": len(ref_emb), "n_cur": len(cur_emb), "raison": "échantillon trop petit"}}

    from evidently.report import Report

    ref_df, cur_df = _components_frames(ref_emb, cur_emb, cfg["n_components"])
    cols = list(ref_df.columns)
    report = Report(metrics=[_drift_table_metric(cols)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report.run(reference_data=ref_df, current_data=cur_df, column_mapping=_column_mapping(cols))
    score, per_col = _parse_drift_table(report.as_dict()["metrics"][0]["result"])
    return {
        "score": round(score, 4),
        "drift_detected": bool(score >= threshold),
        "details": {"n_ref": int(len(ref_emb)), "n_cur": int(len(cur_emb)), "n_components": len(cols),
                    "n_drifted": int(sum(c["derive"] for c in per_col.values())),
                    "stattest": f"ks (p<{KS_THRESHOLD})", "threshold": threshold, "columns": per_col},
    }


# ---------------------------------------------------------------------------
# Référence historique
# ---------------------------------------------------------------------------
def load_historical(session=None) -> pd.DataFrame:
    """Tickets historiques : CSV généré (source de vérité de la démo), à défaut la table tickets (source=historique)."""
    csv = data_path("raw", "tickets_historiques.csv")
    if csv.exists():
        return pd.read_csv(csv, parse_dates=["created_at"])
    if session is not None:
        from sqlalchemy import select

        from src.common.db import Ticket

        rows = session.execute(select(Ticket.id, Ticket.subject, Ticket.text, Ticket.created_at)
                               .where(Ticket.source == "historique")).all()
        return pd.DataFrame(rows, columns=["id", "subject", "text", "created_at"])
    raise FileNotFoundError(f"{csv} introuvable : lancer `python -m src.data.generate`")


def reference_sample(hist: pd.DataFrame, size: int | None = None) -> pd.DataFrame:
    """Échantillon de référence déterministe (graine fixe) de taille `drift.reference_size`."""
    size = size or get_config()["drift"]["reference_size"]
    if len(hist) <= size:
        return hist.reset_index(drop=True)
    return hist.sample(n=size, random_state=get_config()["seed"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rapport hebdomadaire (LIV-03) + déclenchement du ré-entraînement (REQ-D-01)
# ---------------------------------------------------------------------------
def _current_week(session) -> tuple[pd.DataFrame, str]:
    """Tickets non historiques ingérés sur les 7 derniers jours de temps SIMULÉ (Ticket.created_at)."""
    from sqlalchemy import func, select

    from src.common.db import Ticket

    end = session.execute(select(func.max(Ticket.created_at)).where(Ticket.source != "historique")).scalar()
    if end is None:
        return pd.DataFrame(columns=["id", "subject", "text", "created_at"]), "aucun ticket entrant"
    start = end - timedelta(days=7)
    rows = session.execute(select(Ticket.id, Ticket.subject, Ticket.text, Ticket.created_at)
                           .where(Ticket.source != "historique", Ticket.created_at > start,
                                  Ticket.created_at <= end)).all()
    return (pd.DataFrame(rows, columns=["id", "subject", "text", "created_at"]),
            f"tickets entrants du {start:%Y-%m-%d %H:%M} au {end:%Y-%m-%d %H:%M} (temps simulé)")


def _format_section_html(fm_ref: dict, fm_cur: dict, drift: dict, usage: str, ref_desc: str, cur_desc: str) -> str:
    rows = []
    for k, label in LABELS.items():
        a, b = fm_ref.get(k, ""), fm_cur.get(k, "")
        flag = ""
        if k.startswith("part_") and isinstance(a, float) and isinstance(b, float) and abs(b - a) >= 0.05:
            flag = " style='background:#fde2e1'"
        rows.append(f"<tr{flag}><td>{label}</td><td>{a}</td><td>{b}</td></tr>")
    verdict = ("<b style='color:#b42318'>DÉRIVE DÉTECTÉE → déclenchement du ré-étiquetage / ré-entraînement</b>"
               if drift["drift_detected"] else "<b style='color:#067647'>Pas de dérive significative</b>")
    return f"""
<div style="font-family:Arial,sans-serif;max-width:1100px;margin:16px auto;padding:16px;border:1px solid #ccc;border-radius:8px">
<h1>Rapport de dérive hebdomadaire — triage support (LIV-03, REQ-D-01)</h1>
<p>Généré le {datetime.now():%Y-%m-%d %H:%M} · usage : <b>{usage}</b><br>
Référence : {ref_desc}<br>Courant : {cur_desc}</p>
<h2>Dérive des embeddings (sentence-transformers → ACP → test K-S Evidently)</h2>
<p>Score = part des composantes ACP en dérive : <b>{drift['score']:.2f}</b>
(seuil {drift['details'].get('threshold')}) — {drift['details'].get('n_drifted', 0)} / {drift['details'].get('n_components', 0)} composantes.
<br>{verdict}</p>
<h2>Métriques custom de format / complétude</h2>
<table border="1" cellpadding="4" style="border-collapse:collapse">
<tr><th>Métrique</th><th>Référence</th><th>Courant</th></tr>{''.join(rows)}</table>
<p style="color:#555">Lignes surlignées : écart absolu ≥ 5 points. Le détail Evidently (dérive par composante ACP,
dérive des embeddings par classifieur de domaine, distribution des colonnes de format) suit ci-dessous.</p>
</div>"""


def weekly_drift_report(session, usage: str = "maintenance", ref_texts: list[str] | None = None,
                        cur_texts: list[str] | None = None, cur_df: pd.DataFrame | None = None):
    """Rapport Evidently hebdomadaire (LIV-03) + signal de ré-entraînement (REQ-D-01) -> `DriftRun`.

    - référence : échantillon historique (`drift.reference_size`) ou `ref_texts` ;
    - courant   : tickets non historiques des 7 derniers jours de temps simulé, ou `cur_texts` / `cur_df`
                  (DataFrame avec `text` et éventuellement `subject`, pour les métriques de format) ;
    - UN rapport HTML Evidently : dérive par composante ACP (même calcul que `embedding_drift`),
      dérive des embeddings (EmbeddingsDriftMetric, indicatif), colonnes de format/complétude
      (dérive + résumé de colonne) et une section HTML récapitulative en tête ;
    - écrit reports/drift/drift_<horodatage>.html, reports/drift/latest.html et un résumé JSON ;
    - enregistre `DriftRun(triggered_retrain=drift_detected)` : le DAG Airflow lit ce champ pour lancer le ré-entraînement.
    """
    from evidently.metrics import ColumnSummaryMetric, EmbeddingsDriftMetric
    from evidently.metrics.data_drift.embedding_drift_methods import model as emb_model_method
    from evidently.report import Report

    from src.common.db import DriftRun

    cfg = get_config()["drift"]
    # --- référence
    hist = None
    if ref_texts is None:
        hist = load_historical(session)
        ref_df_raw = reference_sample(hist)
        ref_desc = f"échantillon de {len(ref_df_raw)} tickets historiques (graine fixe)"
    else:
        ref_df_raw = pd.DataFrame({"text": list(ref_texts)})
        ref_desc = f"{len(ref_df_raw)} textes de référence fournis"
    # --- courant
    if cur_df is not None:
        cur_df_raw, cur_desc = cur_df.reset_index(drop=True), f"{len(cur_df)} tickets fournis"
    elif cur_texts is not None:
        cur_df_raw, cur_desc = pd.DataFrame({"text": list(cur_texts)}), f"{len(cur_texts)} textes fournis"
    else:
        cur_df_raw, cur_desc = _current_week(session)

    ref_emb = None
    if ref_texts is None:
        # même échantillon que la référence de la détection d'incident : embeddings en cache (models/anomaly_baseline.npz)
        from src.anomaly.detector import load_baseline

        bl = load_baseline(session)
        if len(bl.ref_emb) == len(ref_df_raw):
            ref_emb = bl.ref_emb
    if ref_emb is None:
        ref_emb = encode_cached(ref_df_raw["text"].fillna("").astype(str).tolist())
    cur_emb = encode_cached(cur_df_raw["text"].fillna("").astype(str).tolist())
    drift = embedding_drift([], [], ref_emb=ref_emb, cur_emb=cur_emb)       # calcul unique (ADR-15)
    fm_ref, fm_cur = format_metrics(ref_df_raw), format_metrics(cur_df_raw)

    # --- rapport Evidently unique
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = path("reports_dir") / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"drift_{ts}.html"
    report_ok = False
    if len(cur_emb) >= 5 and len(ref_emb) >= 10:
        from evidently import ColumnMapping

        ref_comp, cur_comp = _components_frames(ref_emb, cur_emb, cfg["n_components"])
        comp_cols = list(ref_comp.columns)
        ref_full = pd.concat([ref_comp, row_format_features(ref_df_raw).reset_index(drop=True)], axis=1)
        cur_full = pd.concat([cur_comp, row_format_features(cur_df_raw).reset_index(drop=True)], axis=1)
        fmt_cols = [c for c in ref_full.columns if c not in comp_cols]
        mapping = ColumnMapping(numerical_features=comp_cols + fmt_cols, categorical_features=[],
                                target=None, prediction=None, embeddings={"embeddings_acp": comp_cols})
        metrics = [_drift_table_metric(comp_cols),
                   EmbeddingsDriftMetric("embeddings_acp", drift_method=emb_model_method(threshold=0.55, bootstrap=None,
                                                                                         quantile_probability=0.95,
                                                                                         pca_components=None)),
                   _drift_table_metric(fmt_cols)]
        metrics += [ColumnSummaryMetric(column_name=c) for c in fmt_cols]
        report = Report(metrics=metrics)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report.run(reference_data=ref_full, current_data=cur_full, column_mapping=mapping)
        report.save_html(str(html_path))
        html = html_path.read_text(encoding="utf-8")
        section = _format_section_html(fm_ref, fm_cur, drift, usage, ref_desc, cur_desc)
        i = html.find("<body")
        j = html.find(">", i) + 1 if i >= 0 else 0
        html_path.write_text(html[:j] + section + html[j:], encoding="utf-8")
        report_ok = True
    else:
        html_path.write_text("<!DOCTYPE html><html><body>"
                             + _format_section_html(fm_ref, fm_cur, drift, usage, ref_desc, cur_desc)
                             + "<p>Lot courant trop petit pour le rapport Evidently détaillé.</p></body></html>",
                             encoding="utf-8")
    shutil.copyfile(html_path, out_dir / "latest.html")

    summary = {"timestamp": ts, "usage": usage, "reference": ref_desc, "current": cur_desc,
               "drift_score": drift["score"], "drift_detected": drift["drift_detected"],
               "threshold": cfg["share_drifted_threshold"], "triggered_retrain": drift["drift_detected"],
               "drift_details": drift["details"], "format_metrics": {"reference": fm_ref, "current": fm_cur},
               "report_path": str(html_path.relative_to(ROOT)).replace("\\", "/"), "evidently_report": report_ok}
    for p in (out_dir / f"drift_{ts}.json", out_dir / "latest.json"):
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    run = DriftRun(usage=usage, reference_desc=ref_desc[:200], current_desc=cur_desc[:200],
                   drift_score=float(drift["score"]), drift_detected=bool(drift["drift_detected"]),
                   format_metrics={"reference": fm_ref, "current": fm_cur, "drift": drift["details"]},
                   report_path=summary["report_path"], triggered_retrain=bool(drift["drift_detected"]))
    session.add(run)
    session.flush()
    return run


if __name__ == "__main__":   # python -m src.monitoring.drift : rapport hebdomadaire (utilisé par le job /jobs/drift)
    from src.common.db import init_db, session_scope

    init_db()
    with session_scope() as s:
        r = weekly_drift_report(s)
        print(json.dumps({"id": r.id, "score": r.drift_score, "drift_detected": r.drift_detected,
                          "triggered_retrain": r.triggered_retrain, "report": r.report_path}, ensure_ascii=False))
