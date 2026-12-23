# Commandes du projet.
# PY = Python 3.11 de l'environnement local (entraînement GPU/CPU). Les services tournent dans Docker.
PY ?= python
COMPOSE ?= docker compose
API ?= http://localhost:8000

.PHONY: help setup data train train-docker index up seed down reset demo demo-fast eval logs ps dashboard ollama-model

help:
	@echo "setup | data | train | train-docker | index | up | demo | demo-fast | eval | reset | down | logs"

setup:            ## Environnement Python local (3.11) : torch + dépendances
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121 || $(PY) -m pip install torch==2.5.1
	$(PY) -m pip install -r requirements.txt peft==0.14.0 datasets==3.2.0

data:             ## Jeu synthétique FR à graine fixe [ENV-01, ADR-01]
	$(PY) -m src.data.generate

train:            ## Entraînement CamemBERT multi-tâche (GPU si dispo) [REQ-C1-01]
	$(PY) -m src.classification.train

train-docker:     ## Même entraînement dans le conteneur (CPU, plus lent)
	$(COMPOSE) run --rm api python -m src.classification.train

index:            ## Index FAISS tickets résolus + FAQ [REQ-C2-02]
	$(COMPOSE) exec api python -m src.rag.index

up:               ## Démarre tout : Postgres, Ollama, API, interface, Airflow, Grafana [ENV-01]
	$(COMPOSE) up -d --build
	$(PY) scripts/wait_and_init.py --api $(API)

seed:
	$(COMPOSE) exec api python -m src.service.seed

ollama-model:     ## Télécharge le SLM de base (gemma2:2b) dans le conteneur Ollama
	$(COMPOSE) exec ollama ollama pull gemma2:2b

demo:             ## Scénario de soutenance (tickets scénarisés + rejeu du flux avec pic) [docs/05]
	$(COMPOSE) exec api python scripts/demo.py --api http://localhost:8000 --speed 240

demo-fast:
	$(COMPOSE) exec api python scripts/demo.py --api http://localhost:8000 --speed 2000

reset:            ## Remet la démo à zéro (garde l'historique, le modèle et l'index)
	$(COMPOSE) exec api python scripts/reset_demo.py

eval:             ## Évaluations : classifieur, RAG, anomalies [REQ-C1-01, REQ-D-03, REQ-D-04]
	$(COMPOSE) exec api python -m evaluation.eval_rag --n 20
	$(COMPOSE) exec api python -m evaluation.eval_anomaly


dashboard:
	$(PY) scripts/build_grafana_dashboard.py

logs:
	$(COMPOSE) logs -f --tail 100 api ui

ps:
	$(COMPOSE) ps

down:
	$(COMPOSE) down
