"""Repli local du fine-tuning QLoRA de Gemma-2-2B [REQ-C2-01, ADR-03].

Même recette que notebooks/finetune_qlora_gemma2.ipynb (Colab T4), adaptée à une GTX 1650 Ti 4 Go :
NF4 4 bits, LoRA r=16 / alpha=32 / dropout 0,05 sur q,k,v,o,gate,up,down, max_seq_len 512, batch 1,
accumulation 8, gradient checkpointing, paged_adamw_8bit, fp16 (pas de bf16 sur Turing).
NON exécuté automatiquement : l'intégrateur décide (prévoir plusieurs heures et ~3,8 Go de VRAM).

Usage : python -m src.rag.finetune_local [--epochs 1] [--max-samples 800] [--out models/qlora_adapter]
Prérequis : pip install peft bitsandbytes (bitsandbytes >= 0.43 supporte Windows) ; data/processed/sft.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.common.config import ROOT, data_path

BASE_MODEL = "unsloth/gemma-2-2b-it"   # miroir non restreint de google/gemma-2-2b-it (pas de jeton HF)
MAX_SEQ_LEN = 512
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_examples(p: Path, max_samples: int | None) -> list[dict]:
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:max_samples] if max_samples else rows


def tokenize(tok, ex: dict) -> dict:
    """Tokens du prompt masqués (-100) : la perte ne porte que sur la réponse."""
    prompt = tok.apply_chat_template([{"role": "user", "content": ex["instruction"]}], tokenize=False,
                                     add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(ex["output"] + "<end_of_turn>\n", add_special_tokens=False)["input_ids"]
    # trop long : on coupe le milieu du prompt (sources) en gardant l'instruction et le ticket, jamais la réponse
    keep = MAX_SEQ_LEN - len(a_ids)
    if len(p_ids) > keep > 0:
        p_ids = p_ids[: keep // 2] + p_ids[len(p_ids) - (keep - keep // 2):]
    ids = (p_ids + a_ids)[:MAX_SEQ_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_SEQ_LEN]
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels)


def main() -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                              Trainer, TrainingArguments)

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-samples", type=int, default=800)
    ap.add_argument("--out", default=str(ROOT / "models" / "qlora_adapter"))
    a = ap.parse_args()
    assert torch.cuda.is_available(), "GPU CUDA requis pour QLoRA (bitsandbytes 4 bits)"

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0},
                                                 torch_dtype=torch.float16, attn_implementation="eager")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS,
                                             bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    rows = load_examples(data_path("processed", "sft.jsonl"), a.max_samples)
    ds = Dataset.from_list([tokenize(tok, r) for r in rows])
    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "qlora_runs"), num_train_epochs=a.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_ratio=0.05, logging_steps=5, save_strategy="no",
        fp16=True, optim="paged_adamw_8bit", gradient_checkpointing=True, report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    (Path(a.out) / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    print(f"Adaptateur enregistré dans {a.out} (fusion + GGUF : voir docs/finetuning.md)")


if __name__ == "__main__":
    main()
