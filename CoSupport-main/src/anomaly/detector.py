"""Détection d'incidents sur le flux de tickets — Composant 3 [REQ-C3-01, REQ-C3-02, REQ-C3-03, REQ-D-04].

Traitement par **micro-lots sur fenêtre glissante** en temps SIMULÉ (`Ticket.created_at`, ADR-10) [REQ-C3-01] :
à chaque pas (`anomaly.step_minutes`), la fenêtre ]now - window_minutes, now] est analysée par trois signaux.

a) `volume_categorie` [REQ-C3-02] : nombre de tickets par catégorie dans la fenêtre vs base.
   Base = moyenne des fenêtres de même longueur, non chevauchantes, sur les `anomaly.baseline_hours` précédentes
   du flux ; plancher = part historique de la catégorie × volume total des fenêtres (le flux démarrant à froid, les
   premières fenêtres n'ont pas d'historique de flux). z = (n - base) / sqrt(base · (1 + 1/k)) (Poisson, k = nb de
   fenêtres de base : l'incertitude de la moyenne est prise en compte). Alerte si z >= zscore_threshold et
   n >= min_window_count.
b) `cluster_emergent` [REQ-C3-01/02] : k-means (k = 200 micro-sujets) sur les embeddings historiques, calculé une
   fois (cache models/anomaly_baseline.npz). Dans la fenêtre : (1) tickets « inhabituels » = 1 - cos max aux
   centroïdes >= ticket_novelty_min ; (2) HDBSCAN (sklearn) sur ces tickets. Cluster émergent si
   nouveauté moyenne >= novelty_threshold ET cohésion (cos moyen au centre) >= cluster_min_cohesion ET taille en
   croissance (plus de membres que de tickets similaires dans la fenêtre précédente).
   Mesures sur le flux de démo : k = 28 centroïdes trop grossiers (cos max médian normal 0.81 vs pic 0.72,
   catégorie de repli juste à 73 %) ; k = 200 : 0.91 vs 0.74 et 93 %. Les clusters de bruit (tickets dégradés,
   anglais, fautes) ont une cohésion <= 0.80, ceux du pic >= 0.85.
c) `derive_vocabulaire` [REQ-C3-03] : `src.monitoring.drift.embedding_drift` (MÊME calcul que le rapport de
   maintenance hebdomadaire, ADR-15) entre l'échantillon historique de référence et la fenêtre ;
   alerte si score >= drift_alert_threshold ; chaque calcul est enregistré en `DriftRun(usage="incident")`.

Catégorie d'une alerte (b, c) = catégorie majoritaire PRÉDITE (table predictions) ; à défaut, catégorie du centroïde
historique le plus proche (majorité des étiquettes historiques du centroïde). `true_category` n'est JAMAIS utilisée ici.
Dé-duplication : pas de nouvelle alerte de même type et même catégorie pendant `cooldown_minutes` (temps simulé),
sauf si le score dépasse `rearm_factor` × le score de la dernière alerte.

`run_detection` (base de données) et `simulate_offline` (pur, sans base, utilisé par l'évaluation et les tests)
partagent le même cœur : `compute_window_signals` (signaux bruts) puis `decide_alerts` (seuils + dé-duplication).
"""
from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.common.config import data_path, get_config, path, team_for
from src.monitoring.format_metrics import EN_STOPWORDS, FR_STOPWORDS

KIND_LABELS = {"volume_categorie": "Volume spike", "cluster_emergent": "Emerging topic",
               "derive_vocabulaire": "Vocabulary drift"}
BASELINE_FILE = "anomaly_baseline.npz"
N_CENTROIDS = 200    # micro-sujets : k≈25-30 trop grossier (cos max normal 0.81 vs pic 0.72 ; catégorie 73 %) ; k=200 : 0.91 vs 0.74, 93 %
_EMB_BY_ID: dict[str, np.ndarray] = {}       # cache mémoire des embeddings par id de ticket (perf. temps réel)


# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
def default_params() -> dict:
    """Paramètres de détection : section `anomaly` de la config + valeurs par défaut des réglages internes."""
    p = dict(get_config()["anomaly"])
    p.setdefault("cooldown_minutes", 60)
    p.setdefault("ticket_novelty_min", 0.15)      # filtre (1) : ticket « inhabituel » si 1 - cos max centroïdes >= 0.15
    p.setdefault("cluster_min_cohesion", 0.85)    # cos moyen au centre : sujet homogène (incident) vs bruit hétérogène
    p.setdefault("hdbscan_min_samples", 3)
    p.setdefault("rearm_factor", 1.5)
    p.setdefault("signals", ["volume_categorie", "cluster_emergent", "derive_vocabulaire"])
    return p


# ---------------------------------------------------------------------------
# Référence historique (calculée une fois, mise en cache)
# ---------------------------------------------------------------------------
@dataclass
class Baseline:
    centroids: np.ndarray                  # (k, 384) normalisés
    centroid_category: list[str]           # catégorie majoritaire (étiquettes historiques) de chaque centroïde
    category_share: dict[str, float]       # part historique de chaque catégorie
    ref_emb: np.ndarray                    # échantillon de référence (drift.reference_size, 384)
    ref_texts: list[str] = field(default_factory=list)

    def nearest(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(indice du centroïde le plus proche, cosinus max) pour chaque ligne."""
        if len(emb) == 0:
            return np.zeros(0, dtype=int), np.zeros(0)
        sims = emb @ self.centroids.T
        return sims.argmax(1), sims.max(1)

    def infer_categories(self, emb: np.ndarray) -> list[str]:
        """Catégorie de repli (pas de prédiction C1) : catégorie du centroïde historique le plus proche."""
        idx, _ = self.nearest(emb)
        return [self.centroid_category[i] for i in idx]

    def group_category(self, centre: np.ndarray, k: int = 10) -> str:
        """Catégorie de repli d'un GROUPE de tickets : vote des k centroïdes les plus proches du centre, pondéré par
        le cosinus. Plus robuste que le plus proche voisin pour un sujet nouveau (ex. « personne ne peut se connecter
        au VPN GlobalConnect » : 1-NN -> compte_acces, vote pondéré -> reseau)."""
        sims = self.centroids @ (centre / (np.linalg.norm(centre) + 1e-9))
        votes: dict[str, float] = {}
        for i in np.argsort(-sims)[:k]:
            votes[self.centroid_category[i]] = votes.get(self.centroid_category[i], 0.0) + float(sims[i])
        return max(votes, key=votes.get)


_BASELINE: Baseline | None = None


def load_baseline(session=None, force: bool = False) -> Baseline:
    """Charge (ou calcule puis met en cache dans models/anomaly_baseline.npz) la référence historique."""
    global _BASELINE
    from sklearn.cluster import KMeans

    from src.monitoring.drift import encode_cached, load_historical, reference_sample

    if _BASELINE is not None and not force:
        return _BASELINE
    cfg = get_config()
    hist = load_historical(session)
    hist["text"] = hist["text"].fillna("").astype(str)
    ref = reference_sample(hist)
    signature = f"{len(hist)}|{hist['id'].iloc[0]}|{hist['id'].iloc[-1]}|{len(ref)}|{N_CENTROIDS}"
    f = path("models_dir") / BASELINE_FILE
    if f.exists() and not force:
        z = np.load(f, allow_pickle=False)
        if str(z["signature"]) == signature:
            _BASELINE = Baseline(z["centroids"], [str(c) for c in z["centroid_category"]],
                                 json.loads(str(z["category_share"])), z["ref_emb"].astype(np.float32),
                                 ref["text"].tolist())
            return _BASELINE
    emb = encode_cached(hist["text"].tolist())
    km = KMeans(n_clusters=N_CENTROIDS, random_state=cfg["seed"], n_init=1).fit(emb)
    cent = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    # Étiquettes historiques = étiquettes validées par les agents (tickets résolus) : usage légitime en production.
    labels = hist["true_category"].fillna("inconnue").astype(str).values if "true_category" in hist else \
        np.array(["inconnue"] * len(hist))
    cent_cat = [Counter(labels[km.labels_ == i]).most_common(1)[0][0] for i in range(N_CENTROIDS)]
    share = {c: float(v) for c, v in pd.Series(labels).value_counts(normalize=True).items()}
    ref_emb = encode_cached(ref["text"].tolist())
    np.savez_compressed(f, centroids=cent.astype(np.float32), centroid_category=np.array(cent_cat),
                        category_share=json.dumps(share), ref_emb=ref_emb.astype(np.float32), signature=signature)
    _BASELINE = Baseline(cent.astype(np.float32), cent_cat, share, ref_emb, ref["text"].tolist())
    return _BASELINE


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def load_scenario() -> dict | None:
    """Métadonnées du pic injecté (data/demo/scenario.json) : sert uniquement à mesurer le délai de détection."""
    f = data_path("demo", "scenario.json")
    if not f.exists():
        return None
    with open(f, encoding="utf-8") as fh:
        sc = json.load(fh)
    sc["spike_start_dt"] = datetime.fromisoformat(sc["spike_start"])
    return sc


def detection_delay(scenario: dict | None, category: str | None, sim_time: datetime) -> float | None:
    """Délai de détection (s) = instant simulé de l'alerte - début du pic, si l'alerte porte sur la catégorie du pic."""
    if not scenario or category != scenario.get("spike_category"):
        return None
    start = scenario.get("spike_start_dt") or datetime.fromisoformat(scenario["spike_start"])
    return float((sim_time - start).total_seconds()) if sim_time >= start else None


def topic_terms(texts: list[str], ref_texts: list[str], k: int = 6) -> str:
    """Termes TF-IDF les plus distinctifs d'un groupe de tickets par rapport à la référence historique."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not texts:
        return ""
    ref = list(ref_texts[:600])
    vec = TfidfVectorizer(stop_words=sorted(FR_STOPWORDS | EN_STOPWORDS), token_pattern=r"(?u)\b[^\W\d_]{3,}\b|\b\d{3,}\b",
                          lowercase=True, sublinear_tf=True, min_df=1)
    try:
        X = vec.fit_transform(ref + list(texts))
    except ValueError:
        return ""
    cur = np.asarray(X[len(ref):].mean(0)).ravel()
    base = np.asarray(X[:len(ref)].mean(0)).ravel() if ref else 0
    score = cur - base
    terms = np.array(vec.get_feature_names_out())
    top = [terms[i] for i in np.argsort(-score)[:k] if score[i] > 0]
    return ", ".join(top)


def _group_category(sub: pd.DataFrame, members_emb: np.ndarray, baseline: Baseline) -> str | None:
    """Catégorie d'un groupe (cluster b, tickets en dérive c) : majorité des catégories PRÉDITES par C1 (table
    predictions) si les tickets en ont ; sinon vote pondéré des centroïdes historiques autour du centre du groupe."""
    if len(sub) == 0:
        return None
    if "category_from_pred" in sub and sub["category_from_pred"].any():
        return Counter(sub.loc[sub["category_from_pred"], "category"]).most_common(1)[0][0]
    return baseline.group_category(members_emb.mean(0))


def _team(category: str | None) -> str | None:
    try:
        return team_for(category) if category else None
    except KeyError:
        return None


# ---------------------------------------------------------------------------
# Cœur commun : signaux bruts d'une fenêtre
# ---------------------------------------------------------------------------
def compute_window_signals(df: pd.DataFrame, emb: np.ndarray, now: datetime, baseline: Baseline, params: dict,
                           stream_start: datetime | None = None, drift_cache: dict | None = None) -> dict:
    """Calcule les signaux bruts (sans seuil) de la fenêtre ]now - window, now] [REQ-C3-01].

    `df` : tickets du flux (colonnes id, text, created_at, category = catégorie prédite ou inférée), triés ou non,
    couvrant au moins [now - window - baseline_hours, now] ; `emb` : embeddings alignés sur `df`.
    """
    from src.monitoring.drift import embedding_drift

    w = timedelta(minutes=params["window_minutes"])
    ws = now - w
    ts = df["created_at"].values
    stream_start = stream_start or (df["created_at"].min() if len(df) else ws)
    in_win = (ts > np.datetime64(ws)) & (ts <= np.datetime64(now))
    win = df[in_win]
    win_emb = emb[in_win]
    cats = list(baseline.category_share)
    out = {"now": now, "window_start": ws, "n_window": int(in_win.sum()), "volume": {}, "clusters": [], "drift": None}

    # ---- a) volume par catégorie vs base
    if "volume_categorie" in params["signals"]:
        n_prev = int(params["baseline_hours"] * 60 // params["window_minutes"])
        prev_counts, prev_totals = [], []
        for i in range(1, n_prev + 1):
            a, b = ws - i * w, ws - (i - 1) * w
            if a < stream_start - timedelta(minutes=1):
                break
            m = (ts > np.datetime64(a)) & (ts <= np.datetime64(b))
            prev_counts.append(df.loc[m, "category"].value_counts())
            prev_totals.append(int(m.sum()))
        k = len(prev_counts)
        total_ref = float(np.mean(prev_totals)) if k else float(len(win))
        win_counts = win["category"].value_counts()
        for c in cats:
            n = int(win_counts.get(c, 0))
            floor = baseline.category_share.get(c, 0.0) * total_ref
            b_stream = float(np.mean([pc.get(c, 0) for pc in prev_counts])) if k else 0.0
            base = max(b_stream, floor, 0.5)
            z = (n - base) / np.sqrt(base * (1 + 1 / max(k, 1)))
            out["volume"][c] = {"count": n, "baseline": round(base, 2), "z": round(float(z), 3), "k": k,
                                "ids": win.loc[win["category"] == c, "id"].tolist()}

    # ---- b) HDBSCAN sur les embeddings de la fenêtre -> clusters nouveaux et en croissance
    # Deux étapes : (1) on ne garde que les tickets éloignés des micro-sujets historiques
    # (nouveauté individuelle >= ticket_novelty_min) ; (2) HDBSCAN regroupe ceux qui se ressemblent entre eux.
    # Sans le filtre (1), HDBSCAN sur toute la fenêtre agrège des sujets connus en gros clusters hétérogènes.
    min_cs = params["hdbscan_min_cluster_size"]
    if "cluster_emergent" in params["signals"] and len(win) >= min_cs:
        from sklearn.cluster import HDBSCAN

        _, maxcos_win = baseline.nearest(win_emb)
        cand = (1 - maxcos_win) >= params.get("ticket_novelty_min", 0.15)
        if cand.sum() >= min_cs:
            cand_emb = win_emb[cand]
            # euclidien sur vecteurs L2-normalisés ~ cosinus ; allow_single_cluster : au début d'un incident,
            # le pic est souvent le SEUL groupe dense parmi les tickets inhabituels (sinon rejeté en bruit).
            labels = HDBSCAN(min_cluster_size=min_cs, min_samples=params.get("hdbscan_min_samples", 3),
                             metric="euclidean", allow_single_cluster=True, copy=True).fit_predict(cand_emb)
            prev_m = (ts > np.datetime64(ws - w)) & (ts <= np.datetime64(ws))
            prev_emb = emb[prev_m]
            cand_df = win[cand]
            for lab in sorted(set(labels) - {-1}):
                mm = labels == lab
                members = cand_emb[mm]
                novelty = float(1 - maxcos_win[cand][mm].mean())
                centre = members.mean(0)
                centre /= np.linalg.norm(centre) + 1e-9
                radius = float(np.min(members @ centre))
                n_prev_sim = int(((prev_emb @ centre) >= radius).sum()) if len(prev_emb) else 0
                sub = cand_df[mm]
                out["clusters"].append({
                    "size": int(mm.sum()), "prev_size": n_prev_sim, "novelty": round(novelty, 4),
                    "cohesion": round(float((members @ centre).mean()), 4),
                    "category": _group_category(sub, members, baseline),
                    "ids": sub["id"].tolist(), "texts": sub["text"].tolist()})

    # ---- c) dérive de vocabulaire : MÊME calcul que la maintenance (REQ-C3-03, ADR-15)
    if "derive_vocabulaire" in params["signals"] and len(win) >= 5:
        key = (ws, now, len(win))
        if drift_cache is not None and key in drift_cache:
            d = drift_cache[key]
        else:
            d = embedding_drift([], [], ref_emb=baseline.ref_emb, cur_emb=win_emb)
            if drift_cache is not None:
                drift_cache[key] = d
        # tickets qui « portent » la dérive : quartile le plus éloigné des centroïdes historiques
        _, maxcos = baseline.nearest(win_emb)
        far = maxcos <= np.quantile(maxcos, 0.25)
        sub = win[far]
        out["drift"] = {"score": d["score"], "drift_detected": d["drift_detected"], "details": d["details"],
                        "category": _group_category(sub, win_emb[far], baseline),
                        "ids": sub["id"].tolist(), "texts": sub["text"].tolist()}
    return out


# ---------------------------------------------------------------------------
# Cœur commun : seuils + dé-duplication -> alertes
# ---------------------------------------------------------------------------
def _message(kind: str, team: str | None, category: str | None, n: int, minutes: int, detail: str, terms: str) -> str:
    dest = team or "Support"
    t = f" Salient terms: {terms}." if terms else ""
    return (f"[{dest}] {KIND_LABELS[kind]} alert on category \"{category}\": {n} tickets in the last "
            f"{minutes} minutes ({detail}).{t} Please check for an ongoing incident "
            f"and label the alert (true / false incident).")


def decide_alerts(signals: dict, params: dict, state: dict, baseline: Baseline,
                  scenario: dict | None = None, with_terms: bool = True) -> list[dict]:
    """Applique les seuils et la dé-duplication aux signaux d'une fenêtre -> alertes (dicts) [REQ-C3-02, REQ-C3-03].

    `state` : {(kind, category): (sim_time, score)} de la dernière alerte émise (mis à jour en place).
    """
    now, ws, minutes = signals["now"], signals["window_start"], params["window_minutes"]
    cands: list[dict] = []
    for c, v in signals["volume"].items():
        if v["z"] >= params["zscore_threshold"] and v["count"] >= params["min_window_count"]:
            cands.append(dict(kind="volume_categorie", category=c, score=v["z"], n_tickets=v["count"],
                              baseline=v["baseline"], ids=v["ids"], texts=None,
                              detail=f"expected baseline {v['baseline']:.1f}, z = {v['z']:.1f}"))
    for cl in signals["clusters"]:
        if (cl["novelty"] >= params["novelty_threshold"] and cl["size"] >= params["hdbscan_min_cluster_size"]
                and cl["cohesion"] >= params["cluster_min_cohesion"] and cl["size"] > cl["prev_size"]):
            cands.append(dict(kind="cluster_emergent", category=cl["category"], score=cl["novelty"],
                              n_tickets=cl["size"], baseline=float(cl["prev_size"]), ids=cl["ids"], texts=cl["texts"],
                              detail=f"novelty {cl['novelty']:.2f} vs historical topics, cohesion {cl['cohesion']:.2f}, "
                                     f"{cl['prev_size']} similar in the previous window"))
    d = signals.get("drift")
    if d and d["score"] >= params["drift_alert_threshold"]:
        cands.append(dict(kind="derive_vocabulaire", category=d["category"], score=d["score"],
                          n_tickets=signals["n_window"], baseline=None, ids=d["ids"], texts=d["texts"],
                          detail=f"{d['score']:.0%} of embedding components drifting (Evidently)"))
    alerts = []
    for a in cands:
        if a["kind"] not in params.get("signals", KIND_LABELS):
            continue
        key = (a["kind"], a["category"])
        last = state.get(key)
        if last is not None:
            last_t, last_s = last
            if now - last_t < timedelta(minutes=params["cooldown_minutes"]) and a["score"] < params["rearm_factor"] * last_s:
                continue
        state[key] = (now, a["score"])
        team = _team(a["category"])
        texts = a["texts"]
        if texts is None and with_terms:
            texts = [t for t, i in zip(signals.get("_win_texts", []), signals.get("_win_ids", [])) if i in set(a["ids"])]
        terms = topic_terms(texts or [], baseline.ref_texts) if with_terms else ""
        alerts.append(dict(sim_time=now, window_start=ws, window_end=now, kind=a["kind"], category=a["category"],
                           team=team, topic_terms=terms[:300] or None, score=round(float(a["score"]), 4),
                           n_tickets=int(a["n_tickets"]), baseline=a["baseline"],
                           detection_delay_s=detection_delay(scenario, a["category"], now),
                           message=_message(a["kind"], team, a["category"], int(a["n_tickets"]), minutes, a["detail"], terms),
                           example_ticket_ids=list(a["ids"][:5])))
    return alerts


# ---------------------------------------------------------------------------
# Rejeu hors ligne (pur, sans base) — évaluation et tests [REQ-D-04]
# ---------------------------------------------------------------------------
def prepare_stream(df_stream: pd.DataFrame, baseline: Baseline, embeddings: np.ndarray | None = None
                   ) -> tuple[pd.DataFrame, np.ndarray]:
    """Trie le flux, calcule (ou reprend) les embeddings, et la catégorie : `pred_category` si fournie,
    sinon repli centroïde historique. `true_category` n'est jamais utilisée."""
    from src.monitoring.drift import encode_cached

    df = df_stream.copy()
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["text"] = df["text"].fillna("").astype(str)
    order = np.argsort(df["created_at"].values, kind="stable")
    df = df.iloc[order].reset_index(drop=True)
    emb = encode_cached(df["text"].tolist()) if embeddings is None else np.asarray(embeddings, np.float32)[order]
    fallback = baseline.infer_categories(emb)
    if "pred_category" in df:
        df["category_from_pred"] = df["pred_category"].notna()
        df["category"] = [p if isinstance(p, str) else f for p, f in zip(df["pred_category"], fallback)]
    else:
        df["category_from_pred"], df["category"] = False, fallback
    return df, emb


def replay_signals(df_stream: pd.DataFrame, params: dict | None = None, baseline: Baseline | None = None,
                   embeddings: np.ndarray | None = None, drift_cache: dict | None = None) -> list[dict]:
    """Rejoue le flux pas à pas (anomaly.step_minutes) et retourne les signaux bruts de chaque fenêtre."""
    params = {**default_params(), **(params or {})}
    baseline = baseline or load_baseline()
    df, emb = prepare_stream(df_stream, baseline, embeddings)
    if df.empty:
        return []
    start, end = df["created_at"].min().to_pydatetime(), df["created_at"].max().to_pydatetime()
    step = timedelta(minutes=params["step_minutes"])
    t = start.replace(second=0, microsecond=0) + step
    out = []
    while t <= end + step:
        sig = compute_window_signals(df, emb, t, baseline, params, stream_start=start, drift_cache=drift_cache)
        m = (df["created_at"] > t - timedelta(minutes=params["window_minutes"])) & (df["created_at"] <= t)
        sig["_win_ids"], sig["_win_texts"] = df.loc[m, "id"].tolist(), df.loc[m, "text"].tolist()
        out.append(sig)
        t += step
    return out


def alerts_from_signals(signals: list[dict], params: dict | None = None, baseline: Baseline | None = None,
                        scenario: dict | None = None, with_terms: bool = False) -> list[dict]:
    """Applique seuils + dé-duplication à une suite de signaux (permet de balayer les seuils sans tout recalculer)."""
    params = {**default_params(), **(params or {})}
    baseline = baseline or load_baseline()
    state: dict = {}
    alerts = []
    for sig in signals:
        alerts.extend(decide_alerts(sig, params, state, baseline, scenario, with_terms=with_terms))
    return alerts


def simulate_offline(df_stream: pd.DataFrame, params: dict | None = None) -> list[dict]:
    """Rejoue un flux hors ligne (sans base) avec le même cœur que `run_detection` -> liste d'alertes (dicts).

    `params` : surcharges de la section `anomaly` + clés optionnelles `embeddings` (np.ndarray aligné sur df_stream),
    `scenario` (dict scenario.json, pour le délai), `baseline` (Baseline), `with_terms` (bool, défaut True).
    """
    params = dict(params or {})
    emb = params.pop("embeddings", None)
    scenario = params.pop("scenario", None)
    baseline = params.pop("baseline", None) or load_baseline()
    with_terms = params.pop("with_terms", True)
    if scenario and "spike_start_dt" not in scenario:
        scenario = {**scenario, "spike_start_dt": datetime.fromisoformat(scenario["spike_start"])}
    sigs = replay_signals(df_stream, params, baseline, emb)
    return alerts_from_signals(sigs, params, baseline, scenario, with_terms=with_terms)


# ---------------------------------------------------------------------------
# Détection en ligne (base de données) [REQ-C3-01..03]
# ---------------------------------------------------------------------------
def run_detection(session, now: datetime | None = None) -> list:
    """Micro-lot de détection sur la fenêtre ]now - window, now] du temps simulé -> alertes enregistrées.

    `now` par défaut = max(created_at) des tickets non historiques. Enregistre aussi un `DriftRun(usage="incident")`
    (même calcul de dérive que la maintenance, REQ-C3-03). Retourne les `Alert` nouvellement créées.
    """
    from sqlalchemy import func, select

    from src.common.db import Alert, DriftRun, Prediction, Ticket
    from src.monitoring.drift import encode_cached

    t0 = time.perf_counter()
    params = default_params()
    baseline = load_baseline(session)
    flux = Ticket.source != "historique"
    if now is None:
        now = session.execute(select(func.max(Ticket.created_at)).where(flux)).scalar()
        if now is None:
            return []
    stream_start = session.execute(select(func.min(Ticket.created_at)).where(flux)).scalar() or now
    lookback = now - timedelta(minutes=params["window_minutes"]) - timedelta(hours=params["baseline_hours"])
    rows = session.execute(select(Ticket.id, Ticket.text, Ticket.created_at)
                           .where(flux, Ticket.created_at > lookback, Ticket.created_at <= now)).all()
    if not rows:
        return []
    df = pd.DataFrame(rows, columns=["id", "text", "created_at"])
    df["text"] = df["text"].fillna("").astype(str)
    df = df.sort_values("created_at").reset_index(drop=True)
    # Embeddings : cache par id (seuls les nouveaux tickets sont encodés)
    todo = [i for i in df["id"] if i not in _EMB_BY_ID]
    if todo:
        sub = df.set_index("id").loc[todo, "text"].tolist()
        for i, e in zip(todo, encode_cached(sub)):
            _EMB_BY_ID[i] = e
    emb = np.stack([_EMB_BY_ID[i] for i in df["id"]])
    # Catégorie prédite (C1) la plus récente ; repli : centroïde historique le plus proche
    preds = session.execute(select(Prediction.ticket_id, Prediction.category, Prediction.id)
                            .where(Prediction.ticket_id.in_(df["id"].tolist()))).all()
    pred_map = {t: c for t, c, _ in sorted(preds, key=lambda r: r[2])}
    fallback = baseline.infer_categories(emb)
    df["category"] = [pred_map.get(i, fb) for i, fb in zip(df["id"], fallback)]
    df["category_from_pred"] = [i in pred_map for i in df["id"]]

    sig = compute_window_signals(df, emb, now, baseline, params, stream_start=stream_start)
    m = (df["created_at"] > sig["window_start"]) & (df["created_at"] <= now)
    sig["_win_ids"], sig["_win_texts"] = df.loc[m, "id"].tolist(), df.loc[m, "text"].tolist()

    # État de dé-duplication depuis la base (dernière alerte par type+catégorie dans la période de refroidissement)
    state: dict = {}
    recent = session.execute(select(Alert.kind, Alert.category, Alert.sim_time, Alert.score)
                             .where(Alert.sim_time > now - timedelta(minutes=params["cooldown_minutes"]),
                                    Alert.sim_time <= now).order_by(Alert.sim_time)).all()
    for k, c, st, sc in recent:
        state[(k, c)] = (st, sc)
    if any(st == now for _, _, st, _ in recent):   # micro-lot déjà traité pour cet instant
        return []

    new = decide_alerts(sig, params, state, baseline, load_scenario(), with_terms=True)
    created = []
    for a in new:
        obj = Alert(**a)
        session.add(obj)
        created.append(obj)
    d = sig.get("drift")
    if d is not None:
        session.add(DriftRun(usage="incident", reference_desc=f"historical sample ({len(baseline.ref_emb)} tickets)",
                             current_desc=f"fenêtre {sig['window_start']:%Y-%m-%d %H:%M} → {now:%H:%M} "
                                          f"({sig['n_window']} tickets, temps simulé)",
                             drift_score=float(d["score"]),
                             drift_detected=bool(d["score"] >= params["drift_alert_threshold"]),
                             format_metrics={"drift": d["details"], "latence_s": round(time.perf_counter() - t0, 3)},
                             report_path=None, triggered_retrain=False))
    session.flush()
    return created


def label_alert(session, alert_id: int, label: str, agent: str) -> None:
    """Étiquetage humain d'une alerte : « vrai » ou « faux » incident (validation semi-supervisée, REQ-D-04)."""
    from src.common.db import Alert

    if label not in {"vrai", "faux"}:
        raise ValueError("label must be 'vrai' (true) or 'faux' (false)")
    alert = session.get(Alert, alert_id)
    if alert is None:
        raise KeyError(f"alert {alert_id} not found")
    alert.human_label, alert.labeled_by, alert.labeled_at = label, agent, datetime.now()
    session.flush()


if __name__ == "__main__":   # python -m src.anomaly.detector : un micro-lot sur la base
    from src.common.db import init_db, session_scope

    init_db()
    with session_scope() as s:
        for a in run_detection(s):
            print(a.sim_time, a.kind, a.category, a.score, a.message)
