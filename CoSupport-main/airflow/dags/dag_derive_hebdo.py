"""LIV-03 / REQ-D-01 — CoSupport weekly EvidentlyAI drift report (embeddings + format/completeness metrics).

If the drift exceeds the threshold: alert (Airflow log + drift_runs row) and trigger the retraining DAG.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

from triage_api import run_job


def _drift(**_):
    return run_job("drift")


def _derive_detectee(ti, **_):
    result = ti.xcom_pull(task_ids="rapport_derive_evidently") or {}
    detected = bool(result.get("triggered_retrain"))
    print(("DRIFT ALERT: score=%s -> retraining triggered" if detected else "No significant drift (score=%s)")
          % result.get("drift_score"))
    return detected


with DAG(
    dag_id="triage_derive_hebdo",
    description="CoSupport — weekly Evidently drift report + retraining trigger [LIV-03, REQ-D-01]",
    doc_md=__doc__,
    schedule="@weekly",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    is_paused_upon_creation=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["triage", "LIV-01", "LIV-03"],
) as dag:
    drift = PythonOperator(task_id="rapport_derive_evidently", python_callable=_drift)
    check = ShortCircuitOperator(task_id="derive_detectee", python_callable=_derive_detectee)
    trigger = TriggerDagRunOperator(task_id="declencher_reentrainement", trigger_dag_id="triage_reentrainement",
                                    conf={"trigger": "derive"})
    drift >> check >> trigger
