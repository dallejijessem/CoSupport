# QLoRA fine-tuning of Gemma-2-2B — REQ-C2-01 (ADR-02, ADR-03)

The QLoRA adapter is trained on a T4 GPU (Colab), then loaded **locally** by Ollama on top of `gemma2:2b`
(`ADAPTER` directive, the retained route). The "merge + GGUF" route remains available as an option.
Until it is installed, the application uses the base model `gemma2:2b` (same code, a single environment variable).

## 1. Prepare the instruction dataset (local)
```bash
python -m src.rag.index               # FAISS index (resolved tickets + FAQ)
python -m src.rag.build_sft_dataset   # -> data/processed/sft.jsonl (800) + sft_eval.jsonl (100)
```
Each example = the exact inference prompt (`src/rag/suggest.py:build_prompt`: ticket + 3 retrieved sources, the ticket
itself excluded) → an agent answer derived from the historical resolution, citing the source of the same topic `[n]`.
If no retrieved source covers the topic, the target answer says so and announces a hand-over to the team
(the model learns not to invent).

## 2. Train on Colab (T4)
1. Copy `data/processed/sft.jsonl` and `sft_eval.jsonl` to **My Drive/triage/** (otherwise the notebook asks you to upload them).
2. Open `notebooks/finetune_qlora_gemma2.ipynb` in Colab, select the **T4** GPU, then **Runtime > Run all**
   (Drive access is optional: without Drive, upload the two files in the Files panel before running).
3. Recipe: `unsloth/gemma-2-2b-it` (unrestricted mirror, no HF token), 4-bit NF4, LoRA r=16 / alpha=32 / dropout 0.05
   on q,k,v,o,gate,up,down, 1 epoch, 768 tokens, batch 2 × accumulation 8, `paged_adamw_8bit`, fp16.
   Measured duration (T4): ~3 min of evaluation before, ~12 min of training (50 steps), ~7 min of evaluation after.
4. The notebook shows the loss curve, ROUGE-L and the citation rate **before / after**, 3 examples, then writes:
   - `My Drive/triage/qlora_adapter/` (+ downloaded `qlora_adapter.zip`) with `eval_avant_apres.json`;
   - `/content/qlora_adapter.zip` (~84 MB) to download (Files panel > Download);
   - optionally, `support-gemma2.Q4_K_M.gguf` (section 9, `DO_GGUF = True`, ~15 more minutes).

### Measured results (20 evaluation tickets, `eval_avant_apres.json`)
| | Base Gemma-2-2B-it | After QLoRA (1 epoch) |
|---|---|---|
| ROUGE-L vs reference answer | 0.499 | **0.756** (0.782 on a first training run) |
| Source citation rate `[n]` | 90 % | **100 %** |

Training loss: 0.94 → 0.05 in 50 steps (800 examples, 20.8 M trained parameters = 0.79 %).

## 3. Load the adapted model in Ollama (local) — retained route
```bash
# 1) unzip qlora_adapter.zip: only adapter_config.json + adapter_model.safetensors are needed
#    -> models/qlora_adapter/   (mounted as /models in the ollama container)
# 2) create the model (done automatically by `make up` if the adapter is present)
docker compose exec ollama ollama create support-gemma2 -f /models/Modelfile.support-gemma2-adapter
# 3) use it: cp .env.example .env  (OLLAMA_MODEL=support-gemma2), then
docker compose up -d api
```
**Ollama version**: 0.5.4 crashes when applying a LoRA adapter to the quantised base (`llama_lora_adapter_init`,
exit status 2); the stack therefore uses `ollama/ollama:0.6.8`, which loads the adapter correctly.

Alternative route (merged GGUF): `DO_GGUF = True` in the notebook, copy `support-gemma2.Q4_K_M.gguf` into `models/`,
then `ollama create support-gemma2 -f /models/Modelfile.support-gemma2`.

Base vs adapted comparison on the full pipeline: `reports/rag/eval_rag_gemma2_base.md` (base) and
`reports/rag/eval_rag.md` (adapted), produced by `python -m evaluation.eval_rag --n 30`; re-scored with the current
grounding metric in `reports/rag/comparaison_modeles.md`.

## 4. Fallback: local GPU (GTX 1650 Ti, 4 GB)
`python -m src.rag.finetune_local` — same recipe, adapted to 4 GB of VRAM: 512 tokens, batch 1 × accumulation 8,
gradient checkpointing. Requires `peft` and `bitsandbytes` (≥ 0.43 for Windows). Several hours; produces
`models/qlora_adapter/`, then loaded as in section 3. (Downloading the base model, ~5 GB, is the slow part
on a modest connection: this is why Colab is the main route.)

## Limits
- Synthetic dataset: target answers reuse standard resolutions; the measured gain is mostly about format
  (citations, tone, concision) rather than new knowledge.
- CPU inference in Docker: a few tens of seconds per answer (see `reports/rag/eval_rag.md`).
