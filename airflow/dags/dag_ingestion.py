"""LIV-01 — CoSupport ingestion DAG: next batch of the incoming stream -> classification/routing (C1) -> anomaly detection (C3).

Scheduled every hour (paused at creation so it does not disturb the demo: enable it or trigger it
manually from the Airflow UI).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from triage_api import run_job

default_args = {"retries": 2, "retry_delay": timedelta(minutes=1)}

with DAG(
    dag_id="triage_ingestion",
    description="CoSupport — ticket stream ingestion + classification + incident detection [LIV-01, REQ-C1, REQ-C3-01]",
    doc_md=__doc__,
    schedule="@hourly",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    is_paused_upon_creation=True,
    default_args=default_args,
    tags=["triage", "LIV-01"],
) as dag:
    ingest = PythonOperator(task_id="ingerer_lot", python_callable=run_job, op_kwargs={"name": "ingest", "params": {"n": 200}})
    detect = PythonOperator(task_id="detecter_anomalies", python_callable=run_job, op_kwargs={"name": "anomaly"})
    faq = PythonOperator(task_id="detecter_trous_faq", python_callable=run_job, op_kwargs={"name": "faq_gaps"})
    ingest >> [detect, faq]
