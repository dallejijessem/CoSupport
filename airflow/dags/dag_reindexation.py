"""LIV-01 / REQ-C2-02 — CoSupport periodic re-indexing of the RAG vector index
(resolved tickets + FAQ articles, including those validated by a human, REQ-C2-04)."""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from triage_api import run_job

with DAG(
    dag_id="triage_reindexation",
    description="CoSupport — FAISS re-indexing: resolved tickets + validated FAQ [LIV-01, REQ-C2-02]",
    doc_md=__doc__,
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    is_paused_upon_creation=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["triage", "LIV-01"],
) as dag:
    PythonOperator(task_id="reindexer", python_callable=run_job, op_kwargs={"name": "reindex"})
