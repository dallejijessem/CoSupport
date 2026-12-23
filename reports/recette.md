# CoSupport end-to-end acceptance — 2026-12-17 01:40

Command: `python scripts/acceptance.py` · duration 318 s · **21/21 OK**

| Requirement | Result | Evidence |
|---|---|---|
| ENV-01 | ✅ | /health : {"status": "ok", "db": true, "model_version_current": "v20261216-021822", "model_version_loaded": "v20261216-021822", "index_present": true, "ollama": true} |
| REQ-C1-01 | ✅ | model v20261216-021822 loaded; report reports\classification\latest.md present=True |
| REQ-C1-02 | ✅ | DEMO-AMBIGU confidence 0.34 < threshold, team=None, in review queue=True |
| REQ-C1-03 | ✅ | DEMO-CLAIR → facturation → Billing Team (confidence 0.97) |
| REQ-C1-04 | ✅ | load of 'Billing Team' set to 100 %: its first ticket moves from rank 31 to rank 11 (order changed=True); load reset to 0 |
| REQ-C2-02 | ✅ | index present=True; eval: {"hit_at_k": 1.0, "mrr": 0.9833, "share_with_faq": 0.9667} |
| REQ-C2-03 | ✅ | suggestion #13 (support-gemma2): 4 sources, grounding 1.0, pending validation (not sent)=True |
| REQ-C2-01 | ✅ | notebook=True, local adapter=True, Ollama models=['support-gemma2:latest', 'gemma2:2b'], suggestion model=support-gemma2 |
| REQ-C2-04 | ✅ | 4 drafts (Sites internes inaccessibles : que faire ?, Export PDF en échec : que faire ?, Double authentification : que faire ?, Changement de coordonnées bancaires : que faire ?); 'Sites internes inaccessibles : que faire ?' approved by a human |
| REQ-C3-01 | ✅ | sliding-window detection (30 min window, 5 min step) during the replay: 7 alerts |
| REQ-C3-02 | ✅ | first alert 'cluster_emergent' → Network & Infra Team after 29 min of spike; 7 alerts, 0 to a wrong team |
| REQ-C3-03 | ✅ | alert types emitted: ['cluster_emergent', 'derive_vocabulaire', 'volume_categorie'] (derive_vocabulaire = Evidently drift computation reused from maintenance) |
| REQ-D-01 | ✅ | HTML report=True, drift score=0.45 (threshold 0.3), triggered_retrain=True |
| REQ-D-02 | ✅ | 1 traced correction(s) on DEMO-AMBIGU (agent, date, before → after); retraining not run (--with-retrain) |
| REQ-D-03 | ✅ | adoption recorded: {'telle_quelle': 0, 'modifiee': 1, 'rejetee': 0}; RAG eval script: reports/rag/eval_rag.md (3 keys found) |
| REQ-D-04 | ✅ | alert #57 labelled 'vrai' (true); false-positive / delay table present=True |
| REQ-D-05 | ✅ | agent view DEMO-CLAIR: confidence=0.97, sources=4, alerts=0 |
| LIV-01 | ✅ | last run: derive_hebdo=success, ingestion=success, reentrainement=success, reindexation=success |
| LIV-02 | ✅ | 22 panels; indicators: misrouting=yes, adoption=yes, alerts=yes, latency=yes, token cost=yes |
| LIV-03 | ✅ | reports\drift\latest.html (3779 KB), format/completeness metrics present=True |
| LIV-04 | ✅ | interface http://localhost:8501 → 200; queues: review=65, suggestions=0, FAQ=3 |
