"""LIV-01 / REQ-D-01 / REQ-D-02 — CoSupport retraining DAG for the multi-task classifier.

Consumes the tracked human corrections (`corrections` table); triggered by the drift DAG
(conf {"trigger": "derive"}) or manually / on a schedule (trigger "planifie").
After training, the vector index is rebuilt.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from triage_api import run_job


def _retrain(**context):
    conf = (context.get("dag_run").conf or {}) if context.get("dag_run") else {}
    return run_job("retrain", {"trigger": conf.get("trigger", "planifie")}, poll_s=20)


with DAG(
    dag_id="triage_reentrainement",
    description="CoSupport — multi-task CamemBERT (re)training with human corrections [LIV-01, REQ-D-01, REQ-D-02]",
    doc_md=__doc__,
    schedule=None,                 # triggered by triage_derive_hebdo or manually
    start_date=datetime(2026, 12, 1),
    catchup=False,
    is_paused_upon_creation=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["triage", "LIV-01"],
) as dag:
    retrain = PythonOperator(task_id="reentrainer_classifieur", python_callable=_retrain)
    reindex = PythonOperator(task_id="reindexer_base_vectorielle", python_callable=run_job, op_kwargs={"name": "reindex"})
    retrain >> reindex
