"""Scénario de démo (`make demo`) [ENV-01, docs/05_plan_validation_demo.md].

(a) envoie les 4 tickets scénarisés de data/demo/tickets_demo.csv (clair, ambigu, frustré, trou FAQ MFA) ;
(b) indique où regarder dans l'interface ;
(c) rejoue le flux de démo à grande vitesse (pic VPN GlobalConnect -> alerte à l'équipe Réseau).

Usage : python scripts/demo.py [--api URL] [--speed 600] [--reset] [--skip-replay] [--until-hour H]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_stream import replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEMO_CSV = ROOT / "data" / "demo" / "tickets_demo.csv"
UI_URL = os.environ.get("UI_URL", "http://localhost:8501")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000")


def wait_api(api: str, timeout_s: int = 180) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(f"{api}/health", timeout=5)
            if r.ok:
                return r.json()
        except requests.RequestException:
            pass
        print("Waiting for the API…", flush=True)
        time.sleep(3)
    sys.exit(f"API unreachable at {api}")


def send_demo_tickets(api: str) -> None:
    df = pd.read_csv(DEMO_CSV)
    for row in df.to_dict("records"):
        tid = row["id"]
        if requests.get(f"{api}/tickets/{tid}", timeout=30).status_code == 200:
            print(f"  {tid}: already present, skipped.")
            continue
        payload = {k: (None if pd.isna(v) else v) for k, v in row.items()
                   if k in ("id", "subject", "text", "created_at", "source")}
        r = requests.post(f"{api}/tickets", json=payload, timeout=300)
        if r.status_code != 200:
            print(f"  {tid}: error {r.status_code} — {r.json().get('detail', r.text)}")
            continue
        p = r.json()
        dest = f"review queue (confidence {p['confidence']:.0%})" if p["needs_review"] else f"routed to {p['team']}"
        print(f"  {tid}: {p['category']} / {p['urgency']} / {p['sentiment']} -> {dest}, "
              f"priority {p['priority_score']:.2f}")


GUIDE = """
Where to look in the CoSupport interface ({ui}):
  1. "Agent view": DEMO-CLAIR (routed, confidence above the threshold) -> generate a suggestion:
     answer + numbered sources; send it as is / edit it / reject it (adoption, REQ-D-03).
  2. "Low-confidence queue": DEMO-AMBIGU below the threshold, not routed -> correct it, then "Validate and route"
     (traced correction, visible in "Correction history", REQ-D-02).
  3. "Processing queue & load": DEMO-FRUSTRE at the top (urgency + frustration); raise a team's load
     with the sliders -> the order changes (REQ-C1-04).
  4. "FAQ to validate": after the stream, detect poorly covered questions -> MFA draft to validate (REQ-C2-04).
  5. "Incident alerts": during the replay, the "VPN GlobalConnect" spike (H+5) raises an alert for
     the Network & Infra Team, with its detection delay; label it true / false (REQ-D-04).
  Grafana ({grafana}): misrouting, adoption, alerts, latency, token cost (LIV-02).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="CoSupport demo scenario")
    ap.add_argument("--api", default=os.environ.get("API_URL", "http://localhost:8000"))
    ap.add_argument("--speed", type=float, default=600, help="replay speed-up (600: 8 h in ~1-2 min)")
    ap.add_argument("--batch-minutes", type=float, default=5)
    ap.add_argument("--until-hour", type=float, default=None)
    ap.add_argument("--reset", action="store_true", help="reset the demo before starting")
    ap.add_argument("--skip-replay", action="store_true")
    a = ap.parse_args()
    api = a.api.rstrip("/")

    h = wait_api(api)
    print(f"API ready: db={'ok' if h.get('db') else 'KO'} model={h.get('model_version_current')} "
          f"index={'yes' if h.get('index_present') else 'no'} ollama={'yes' if h.get('ollama') else 'no'}")
    if a.reset:
        print("Demo reset:", requests.post(f"{api}/demo/reset", timeout=120).json())

    print("\n(a) Scripted tickets:")
    send_demo_tickets(api)
    print(GUIDE.format(ui=UI_URL, grafana=GRAFANA_URL))
    if not a.skip_replay:
        print("(c) Replaying the demo stream:")
        replay(api, speed=a.speed, batch_minutes=a.batch_minutes, from_start=a.reset, until_hour=a.until_hour)


if __name__ == "__main__":
    main()
