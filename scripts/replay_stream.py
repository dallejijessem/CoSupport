"""Rejeu accéléré du flux de démo vers l'API [REQ-C3-01, REQ-C3-02, ADR-10, ENV-01].

Lit data/demo/flux_demo.csv et envoie les tickets par micro-lots de temps SIMULÉ (chaque lot = les
tickets des `--batch-minutes` minutes suivantes) à `POST /tickets/batch?detect=true`, en attendant
batch_minutes*60/speed secondes réelles entre deux lots. Affiche la progression et les alertes émises
(avec leur délai de détection).

Exemples :
  python scripts/replay_stream.py --api http://localhost:8000 --speed 120
  python scripts/replay_stream.py --speed 600 --until-hour 6        # s'arrête à H+6 (après le début du pic)
  python scripts/replay_stream.py --from-start --limit 300

Reprise : par défaut, le rejeu repart après le dernier ticket du flux déjà ingéré ; l'API ignore de
toute façon les identifiants déjà présents (idempotent).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "demo" / "flux_demo.csv"
SCENARIO = ROOT / "data" / "demo" / "scenario.json"
COLUMNS = ["id", "subject", "text", "created_at", "source", "true_category", "true_urgency",
           "true_sentiment", "topic", "scenario"]


def _records(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df[[c for c in COLUMNS if c in df.columns]].to_dict("records"):
        rec = {}
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                v = None
            elif isinstance(v, pd.Timestamp):
                v = v.isoformat()
            rec[k] = v
        rec["text"] = rec.get("text") or ""
        out.append(rec)
    return out


def _print_alert(a: dict) -> None:
    delay = a.get("detection_delay_s")
    delay_txt = f"detection delay {delay / 60:.0f} min" if delay is not None else "delay not measured"
    print(f"   >>> ALERT [{a.get('kind')}] team {a.get('team') or '?'} · category {a.get('category') or '?'} · "
          f"score {a.get('score', 0):.2f} · {delay_txt}\n       {a.get('message', '')}", flush=True)


def replay(api: str, speed: float = 120, batch_minutes: float = 5, from_start: bool = False,
           limit: int | None = None, until_hour: float | None = None, detect: bool = True,
           csv: Path = CSV) -> dict:
    api = api.rstrip("/")
    if not csv.exists():
        sys.exit(f"{csv} not found: run `python -m src.data.generate` (make data).")
    df = pd.read_csv(csv)
    df["created_at"] = pd.to_datetime(df["created_at"])
    df = df.sort_values("created_at").reset_index(drop=True)
    stream_start = df["created_at"].iloc[0].floor("min")
    spike_start = None
    if SCENARIO.exists():
        sc = json.loads(SCENARIO.read_text(encoding="utf-8"))
        stream_start = pd.Timestamp(sc.get("stream_start", stream_start))
        spike_start = pd.Timestamp(sc["spike_start"]) if sc.get("spike_start") else None

    if not from_start:
        try:
            last = requests.get(f"{api}/metrics/summary", timeout=30).json().get("dernier_ticket_flux")
        except (requests.RequestException, ValueError):
            last = None
        if last:
            df = df[df["created_at"] > pd.Timestamp(last)]
            print(f"Resuming after the last ingested ticket ({last}). Use --from-start to replay everything.")
    if until_hour is not None:
        df = df[df["created_at"] < stream_start + timedelta(hours=until_hour)]
    if limit:
        df = df.head(limit)
    if df.empty:
        print("Nothing to replay: stream already ingested (use POST /demo/reset or --reset to start over).")
        return {"n_sent": 0, "n_alerts": 0}

    step = timedelta(minutes=batch_minutes)
    t0 = df["created_at"].iloc[0].floor("min")
    df["lot"] = ((df["created_at"] - t0) / step).astype(int)
    n_lots = int(df["lot"].max()) + 1
    pause = batch_minutes * 60 / speed if speed > 0 else 0
    print(f"Replaying {len(df)} tickets in {n_lots} batches of {batch_minutes:g} simulated min "
          f"(speed x{speed:g}, pause {pause:.1f} s)." +
          (f" Injected spike starts at {spike_start:%H:%M}." if spike_start is not None else ""), flush=True)

    totals = {"n_sent": 0, "n_processed": 0, "n_review": 0, "n_alerts": 0}
    for lot in range(n_lots):
        chunk = df[df["lot"] == lot]
        sim_end = t0 + step * (lot + 1)
        if not chunk.empty:
            try:
                r = requests.post(f"{api}/tickets/batch", params={"detect": str(detect).lower()},
                                  json=_records(chunk), timeout=600)
            except requests.RequestException as e:
                print(f"[{sim_end:%H:%M}] API unreachable: {e}", flush=True)
                break
            if r.status_code != 200:
                try:
                    detail = r.json().get("detail", r.text)
                except ValueError:
                    detail = r.text
                print(f"[{sim_end:%H:%M}] Error {r.status_code}: {detail}", flush=True)
                break
            res = r.json()
            totals["n_sent"] += len(chunk)
            totals["n_processed"] += res["n_processed"]
            totals["n_review"] += res["n_review"]
            h = (sim_end - stream_start).total_seconds() / 3600
            spike = " [spike ongoing]" if spike_start is not None and sim_end > spike_start else ""
            print(f"[sim {sim_end:%H:%M} | H+{h:4.2f}] batch {lot + 1}/{n_lots}: {res['n_processed']} processed, "
                  f"{res['n_skipped']} already present, {res['n_review']} in review — total {totals['n_processed']}"
                  f"{spike}", flush=True)
            if res.get("detection_error"):
                print(f"   (detection unavailable: {res['detection_error']})", flush=True)
            for a in res.get("alerts") or []:
                totals["n_alerts"] += 1
                _print_alert(a)
        if pause and lot < n_lots - 1:
            time.sleep(pause)
    print(f"Done: {totals['n_processed']} tickets processed, {totals['n_review']} in the review queue, "
          f"{totals['n_alerts']} alert(s).", flush=True)
    return totals


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Accelerated replay of the demo ticket stream (ADR-10)")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--speed", type=float, default=120, help="speed-up factor (0 = no pause)")
    ap.add_argument("--batch-minutes", type=float, default=5, help="simulated duration of a micro-batch")
    ap.add_argument("--from-start", action="store_true", help="restart from the beginning of the stream")
    ap.add_argument("--limit", type=int, default=None, help="maximum number of tickets")
    ap.add_argument("--until-hour", type=float, default=None, help="stop at H+x from the stream start")
    ap.add_argument("--no-detect", action="store_true", help="do not run anomaly detection")
    ap.add_argument("--reset", action="store_true", help="reset the demo first (POST /demo/reset)")
    a = ap.parse_args(argv)
    if a.reset:
        print("Reset:", requests.post(f"{a.api.rstrip('/')}/demo/reset", timeout=120).json())
    replay(a.api, a.speed, a.batch_minutes, a.from_start or a.reset, a.limit, a.until_hour, not a.no_detect)


if __name__ == "__main__":
    main()
