# CoSupport — an AI copilot for Incident Response in ITSM

Academic project (topic 2): a tool that **classifies** support tickets (category, urgency, sentiment), **routes** them to the right team with a **confidence score** (human review below a threshold), **prioritises** them according to team workload, **suggests a sourced answer** (RAG + Gemma-2-2B SLM) and **detects emerging incidents** (abnormal spikes) in the incoming stream.

Everything runs **locally** (Docker) and is presented as a reproducible **demo**.

> **Language note:** the ticket dataset and the LLM prompts are in French on purpose (a French-speaking service desk; CamemBERT and the QLoRA adapter are trained on French), while the interface and documentation are in English.

## Architecture

```
            ┌───────────── Airflow (LocalExecutor) ──────────────┐
            │ ingestion · retraining · re-indexing · drift        │──► calls the API (/jobs/...)
            └─────────────────────────────────────────────────────┘
replayed stream ──► FastAPI API (:8000) ──► C1 multi-task CamemBERT ──► confidence < threshold? ──► review queue
                   │                         └─► routing + priority (urgency, sentiment, load)
                   ├─► C2 RAG: FAISS (resolved tickets + FAQ) + Gemma-2-2B (Ollama) ──► answer + sources ──► agent validation
                   │          └─► poorly covered questions ──► FAQ drafts ──► human validation
                   └─► C3 sliding windows: volume (z-score) + HDBSCAN + vocabulary drift ──► team alerts
                                     │
                              PostgreSQL (:5432)
                    ┌────────────────┼──────────────────┐
              Grafana (:3000)   Evidently reports    Streamlit review interface (:8501)
```

| Service | URL | Credentials |
|---|---|---|
| Review interface + agent view | http://localhost:8501 | — |
| API (Swagger) | http://localhost:8000/docs | — |
| Airflow | http://localhost:8080 | admin / admin |
| Grafana | http://localhost:3000 | admin / admin (anonymous read access enabled) |

## Prerequisites
- Docker Desktop (Windows: WSL2; **at least 8 GB of RAM allocated to Docker**), ~15 GB of disk.
- Python 3.11 on the host (only to train the classifier). NVIDIA GPU optional.
- `make` (optional: every target is a plain `docker compose` command, see the `Makefile`).

## Setup on a new machine
```bash
git clone <repo> && cd <repo>
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make setup            # torch + dependencies
make data             # (already versioned) French synthetic dataset, fixed seed
make train            # REQUIRED once: multi-task CamemBERT (~25 min on a 4 GB GPU, 1-2 h on CPU) -> models/classifier/
make up               # starts everything + loads history/FAQ + downloads gemma2:2b (1.6 GB) + builds the index
make demo             # defense scenario
```
Without local Python (or without a GPU): `make train-docker` trains inside the container (CPU, slower), after `make up`.

**Models (`models/`) are not versioned in Git** (443 MB for the classifier): on a clean machine,
`make train` is a **one-time, mandatory** step before the demo (otherwise `make up` reports it and the API returns 503
for classification). The FAISS index and the base SLM are created automatically by `make up`.
The QLoRA adapter (REQ-C2-01) is obtained from the Colab notebook: see `docs/finetuning.md`.

## Commands
| Command | Role | Requirements |
|---|---|---|
| `make data` | generates the synthetic data | ENV-01 |
| `make train` | trains the classifier + evaluation report | REQ-C1-01 |
| `make up` | starts the stack, initialises the database, the index and the SLM | ENV-01 |
| `make demo` / `make demo-fast` | scripted tickets + accelerated replay of the stream with an incident spike | docs/05 |
| `make reset` | resets the demo | ENV-01 |
| `make eval` | RAG and anomaly evaluations | REQ-D-03, REQ-D-04 |
| `
## Demo scenario (≈ 10–15 min)
Run `make demo` (or `python scripts/demo.py`); it prints, step by step, where to look in the interface.

## QLoRA fine-tuning (REQ-C2-01)
See `docs/finetuning.md`: Colab T4 notebook `notebooks/finetune_qlora_gemma2.ipynb`, then loading of the adapter in Ollama (`OLLAMA_MODEL=support-gemma2`).

## Documentation
- `docs/finetuning.md` (QLoRA fine-tuning of the answer model)
- Final-year project report, slides and speech: `docs/rapport_pfe/`
- Preparation material (original topic, numbered requirements `docs/00`–`05`, plan, build log, design decisions, interface contracts, tests, Windows task runner, course-kit files) is kept outside the project, in the separate `preparations/` folder
- Reports: `reports/classification/`, `reports/rag/`, `reports/anomaly/`, `reports/drift/`
