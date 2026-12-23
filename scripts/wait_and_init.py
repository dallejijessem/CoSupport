"""Initialisation après `docker compose up` (ENV-01) — uniquement la bibliothèque standard (tout Python 3 de l'hôte).

1. attend que l'API réponde ; 2. charge l'historique + la FAQ en base (idempotent) ;
3. télécharge le SLM de base dans Ollama si absent, et crée `support-gemma2` si l'adaptateur QLoRA est présent ;
4. construit l'index FAISS s'il manque ; 5. signale si le classifieur n'est pas encore entraîné (make train).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sh(*args: str) -> int:
    print("$", " ".join(args), flush=True)
    return subprocess.call(list(args), cwd=ROOT)


def get_json(url: str, timeout: int = 5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--model", default="gemma2:2b")
    a = ap.parse_args()

    print("Waiting for the API...", flush=True)
    for _ in range(120):
        try:
            get_json(a.api + "/health")
            break
        except Exception:
            time.sleep(5)
    else:
        sys.exit("The API is not responding: docker compose logs api")

    sh("docker", "compose", "exec", "-T", "api", "python", "-m", "src.service.seed")

    try:
        tags = get_json("http://localhost:11434/api/tags")
        names = [m["name"] for m in tags.get("models", [])]
    except Exception:
        names = []
    if not any(n.startswith(a.model) for n in names):
        sh("docker", "compose", "exec", "-T", "ollama", "ollama", "pull", a.model)

    # REQ-C2-01 : modèle adapté (base + adaptateur QLoRA) si l'adaptateur a été récupéré depuis Colab
    if (ROOT / "models" / "qlora_adapter" / "adapter_config.json").exists():
        if not any(n.startswith("support-gemma2") for n in names):
            sh("docker", "compose", "exec", "-T", "ollama", "ollama", "create", "support-gemma2",
               "-f", "/models/Modelfile.support-gemma2-adapter")
        env = ROOT / ".env"
        if "OLLAMA_MODEL" not in (env.read_text(encoding="utf-8") if env.exists() else ""):
            print("Tip: add OLLAMA_MODEL=support-gemma2 to .env, then `docker compose up -d api` "
                  "to serve the fine-tuned model (see .env.example).")
    else:
        print("No QLoRA adapter (models/qlora_adapter/): the copilot uses gemma2:2b (see docs/finetuning.md).")

    if not (ROOT / "models" / "index" / "index.faiss").exists():
        sh("docker", "compose", "exec", "-T", "api", "python", "-m", "src.rag.index")

    if not (ROOT / "models" / "classifier" / "CURRENT").exists():
        print("\n/!\\ Classifier not trained: run `make train` (local GPU/CPU) or `make train-docker`.\n")

    print("\nCoSupport is ready:\n  Review interface : http://localhost:8501\n  API (Swagger)    : http://localhost:8000/docs\n"
          "  Airflow          : http://localhost:8080 (admin/admin)\n  Grafana          : http://localhost:3000 (admin/admin)\n"
          "Demo: docker compose exec api python scripts/demo.py --reset")


if __name__ == "__main__":
    main()
