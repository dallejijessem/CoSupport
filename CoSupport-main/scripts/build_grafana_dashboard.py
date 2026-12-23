"""Génère grafana/dashboards/triage.json (LIV-02) : taux de mauvais routage, taux d'adoption, alertes d'anomalies
de volume, latence, coût tokens (+ contexte : file de revue, dérive, versions de modèle).

Usage : python scripts/build_grafana_dashboard.py
Les panneaux de flux utilisent le temps SIMULÉ des tickets (flux de démo du 2026-12-01).
"""
from __future__ import annotations

import json
from pathlib import Path

DS = {"type": "grafana-postgresql-datasource", "uid": "triage-pg"}
_id = 0


def _next_id() -> int:
    global _id
    _id += 1
    return _id


def target(sql: str, fmt: str = "table") -> dict:
    return {"datasource": DS, "editorMode": "code", "format": fmt, "rawQuery": True, "rawSql": sql.strip(), "refId": "A"}


def stat(title, sql, x, y, w=4, h=4, unit="none", decimals=1, thresholds=None, desc=""):
    steps = thresholds or [{"color": "green", "value": None}]
    return {"id": _next_id(), "type": "stat", "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": [target(sql)],
            "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals,
                                         "thresholds": {"mode": "absolute", "steps": steps}}, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": "background", "graphMode": "none", "textMode": "value_and_name"}}


def panel(ptype, title, sql, x, y, w, h, fmt="table", desc="", options=None, field_defaults=None):
    return {"id": _next_id(), "type": ptype, "title": title, "description": desc, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": [target(sql, fmt)],
            "fieldConfig": {"defaults": field_defaults or {}, "overrides": []}, "options": options or {}}


def row(title, y):
    return {"id": _next_id(), "type": "row", "title": title, "collapsed": False, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}


RED_ABOVE = lambda v: [{"color": "green", "value": None}, {"color": "orange", "value": v / 2}, {"color": "red", "value": v}]

panels = [
    row("Indicateurs clés (LIV-02)", 0),
    stat("Taux de mauvais routage", """
SELECT COALESCE(100.0 * COUNT(DISTINCT c.ticket_id)
       / NULLIF((SELECT COUNT(DISTINCT ticket_id) FROM predictions WHERE auto_routed), 0), 0) AS "Mauvais routage (%)"
FROM corrections c JOIN predictions p ON p.ticket_id = c.ticket_id AND p.auto_routed
WHERE c.field IN ('category', 'team')""", 0, 1, unit="percent", thresholds=RED_ABOVE(15),
         desc="Corrections de catégorie/équipe sur des tickets routés automatiquement / tickets routés automatiquement"),
    stat("Adoption : envoyées telles quelles", """
SELECT COALESCE(100.0 * COUNT(*) FILTER (WHERE status = 'telle_quelle') / NULLIF(COUNT(*), 0), 0) AS "Telles quelles (%)"
FROM adoption""", 4, 1, unit="percent", thresholds=[{"color": "red", "value": None}, {"color": "orange", "value": 30}, {"color": "green", "value": 60}]),
    stat("Alertes d'anomalies non traitées", "SELECT COUNT(*) AS \"Alertes ouvertes\" FROM alerts WHERE human_label IS NULL",
         8, 1, decimals=0, thresholds=RED_ABOVE(2)),
    stat("Latence classification (moy.)", "SELECT COALESCE(AVG(latency_ms), 0) AS \"ms\" FROM predictions", 12, 1, unit="ms", decimals=0),
    stat("Latence génération RAG (moy.)", "SELECT COALESCE(AVG(latency_ms), 0) AS \"ms\" FROM suggestions", 16, 1, unit="ms", decimals=0),
    stat("Coût tokens estimé", "SELECT COALESCE(SUM(cost_eur), 0) AS \"€\" FROM suggestions", 20, 1, unit="currencyEUR", decimals=4,
         desc="Tokens comptés à chaque génération x tarif de référence configurable (ADR-06)"),

    row("Adoption des réponses suggérées et coût", 5),
    panel("piechart", "Taux d'adoption (telle quelle / modifiée / rejetée)",
          "SELECT status AS \"Statut\", COUNT(*) AS \"Nombre\" FROM adoption GROUP BY status", 0, 6, 8, 8,
          options={"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": True},
                   "pieType": "donut", "legend": {"displayMode": "table", "placement": "right", "values": ["value", "percent"]}}),
    panel("bargauge", "Tokens consommés", """
SELECT COALESCE(SUM(tokens_in), 0) AS "Tokens entrée", COALESCE(SUM(tokens_out), 0) AS "Tokens sortie",
       COUNT(*) AS "Réponses générées" FROM suggestions""", 8, 6, 8, 8,
          options={"orientation": "horizontal", "displayMode": "gradient", "reduceOptions": {"calcs": ["lastNotNull"], "values": False}}),
    panel("table", "Latence (ms) : moyenne et p95", """
SELECT 'Classification (C1)' AS "Étape", ROUND(AVG(latency_ms)::numeric, 1) AS "Moyenne",
       ROUND(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 1) AS "p95", COUNT(*) AS "N"
FROM predictions
UNION ALL
SELECT 'Génération RAG (C2)', ROUND(AVG(latency_ms)::numeric, 1),
       ROUND(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 1), COUNT(*)
FROM suggestions""", 16, 6, 8, 8),

    row("Flux entrant et incidents (temps simulé)", 14),
    panel("timeseries", "Volume de tickets par catégorie prédite (pas de 10 min)", """
SELECT date_trunc('hour', t.created_at) + floor(extract(minute FROM t.created_at) / 10) * interval '10 minute' AS time,
       p.category AS metric, COUNT(*) AS value
FROM tickets t JOIN predictions p ON p.ticket_id = t.id
WHERE t.source <> 'historique'
GROUP BY 1, 2 ORDER BY 1""", 0, 15, 16, 9, fmt="time_series",
          field_defaults={"custom": {"drawStyle": "line", "lineWidth": 2, "fillOpacity": 10}}),
    panel("timeseries", "Alertes d'anomalies (score)", """
SELECT sim_time AS time, kind AS metric, score AS value FROM alerts ORDER BY 1""", 16, 15, 8, 9, fmt="time_series",
          field_defaults={"custom": {"drawStyle": "points", "pointSize": 10}}),
    panel("table", "Alertes d'anomalies de volume adressées aux équipes", """
SELECT sim_time AS "Détectée à (simulé)", kind AS "Type", team AS "Équipe", category AS "Catégorie",
       ROUND(score::numeric, 2) AS "Score", n_tickets AS "Tickets", ROUND((detection_delay_s / 60.0)::numeric, 1) AS "Délai (min)",
       COALESCE(human_label, 'à valider') AS "Étiquette humaine", topic_terms AS "Termes"
FROM alerts ORDER BY sim_time DESC LIMIT 50""", 0, 24, 24, 8),

    row("Qualité, dérive et modèle", 32),
    stat("Tickets en file de revue (faible confiance)",
         "SELECT COUNT(*) AS \"En revue\" FROM tickets WHERE status = 'en_revue'", 0, 33, w=6, decimals=0),
    stat("Réponses non ancrées", """
SELECT COALESCE(100.0 * COUNT(*) FILTER (WHERE grounded = false) / NULLIF(COUNT(*), 0), 0) AS "Non ancrées (%)" FROM suggestions""",
         6, 33, w=6, unit="percent", thresholds=RED_ABOVE(30)),
    stat("Corrections humaines tracées", "SELECT COUNT(*) AS \"Corrections\" FROM corrections", 12, 33, w=6, decimals=0),
    stat("Dernier score de dérive", "SELECT COALESCE((SELECT drift_score FROM drift_runs ORDER BY created_at DESC LIMIT 1), 0) AS \"Dérive\"",
         18, 33, w=6, decimals=2, thresholds=RED_ABOVE(0.3)),
    panel("table", "Exécutions de dérive (maintenance / incident)", """
SELECT created_at AS "Date", usage AS "Usage", ROUND(drift_score::numeric, 3) AS "Score", drift_detected AS "Dérive",
       triggered_retrain AS "Ré-entraînement déclenché", report_path AS "Rapport"
FROM drift_runs ORDER BY created_at DESC LIMIT 20""", 0, 37, 12, 8),
    panel("table", "Versions du classifieur", """
SELECT version AS "Version", created_at AS "Date", trigger AS "Déclencheur", n_train AS "Exemples",
       n_corrections AS "Corrections utilisées", active AS "Active",
       metrics->'category'->>'f1_macro' AS "F1 catégorie", metrics->'urgency'->>'f1_macro' AS "F1 urgence",
       metrics->'sentiment'->>'f1_macro' AS "F1 sentiment"
FROM model_versions ORDER BY created_at DESC""", 12, 37, 12, 8),
]

dashboard = {
    "uid": "triage-main", "title": "Triage support — exploitation (LIV-02)", "tags": ["triage", "LIV-02"],
    "timezone": "utc", "schemaVersion": 39, "version": 1, "editable": True, "refresh": "10s",
    "time": {"from": "2026-12-01T07:30:00.000Z", "to": "2026-12-01T16:30:00.000Z"},
    "panels": panels,
    "links": [{"title": "Interface de revue", "type": "link", "url": "http://localhost:8501", "targetBlank": True},
              {"title": "Airflow", "type": "link", "url": "http://localhost:8080", "targetBlank": True}],
}

out = Path(__file__).resolve().parents[1] / "grafana" / "dashboards" / "triage.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Dashboard écrit : {out} ({len(panels)} panneaux)")
