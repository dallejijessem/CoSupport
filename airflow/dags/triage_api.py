"""Helper shared by the CoSupport DAGs: starts a job on the API, then waits for it to finish (ADR-12).

The Airflow image stays the official one: the heavy work (torch, embeddings, Evidently) runs
in the `api` service; Airflow orchestrates, schedules, logs and handles errors/retries.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

API = os.environ.get("TRIAGE_API_URL", "http://api:8000")


def _call(method: str, path: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(payload or {}).encode() if method == "POST" else None
    req = urllib.request.Request(API + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def run_job(name: str, params: dict | None = None, poll_s: int = 10, max_wait_s: int = 3 * 3600) -> dict:
    """POST /jobs/{name} then GET /jobs/{id} until success/failed. Raises on failure (Airflow retries)."""
    qs = ""
    if params:
        qs = "?" + "&".join(f"{k}={v}" for k, v in params.items())
    job = _call("POST", f"/jobs/{name}{qs}", params or {})
    job_id = job["job_id"]
    print(f"Job {name} started: {job_id}")
    waited = 0
    while waited < max_wait_s:
        state = _call("GET", f"/jobs/{job_id}")
        if state["status"] == "success":
            print(f"Job {name} finished: {state.get('result')}")
            return state.get("result") or {}
        if state["status"] == "failed":
            raise RuntimeError(f"Job {name} failed: {state.get('error')}")
        time.sleep(poll_s)
        waited += poll_s
    raise TimeoutError(f"Job {name}: timed out")
