#!/usr/bin/env python3
"""QLoRA finetune of Qwen4-35B-A3B on godot4 GDScript data.

This is the FEASIBLE backend for the godot4 finetuned-qwen4 artifact. A
jolt-native transformer/GDN/MoE backward is research-grade (jolt.gpu is
forward-only; distilla does not exist), so the model finetune runs on
transformers + peft + bitsandbytes (QLoRA, 4-bit NF4). The godot-qwen4 (jolt)
project orchestrates data/config/eval and spins out the jolt-native finetune
library (examples/finetune-byte-gla.clj is the jolt-native proof).

Verified prerequisites on halo (Strix Halo 8060S, ROCm):
  - bitsandbytes 0.51.0 Linear4bit works on cuda/bf16 (runtime-checked).
  - transformers 5.27.1, peft 0.22.0, accelerate, datasets installed.
  - Qwen/Qwen4-35B-A3B (BF16, ~114GB) downloaded to ~/models/Qwen4-35B-A3B.
  - 123GB unified RAM; 4-bit 35B-A3B (~28GB) + LoRA + activations fit.

Data: JSONL of {"instruction","input","output"} (godot.qwen4.data format).
Prompt template + IGNORE_INDEX masking ported from godot-dodo finetune/train.py.

Usage (on halo):
  python3 qlora_finetune.py --model ~/models/Qwen4-35B-A3B \\
      --data /tmp/godot4_train.jsonl --out ~/models/godot4-qwen4-adapter
"""
import argparse, json, os
import torch
import transformers.modeling_utils as _mu
# transformers sizes the allocator warmup off the FULL bf16 model (~114GB) before
# 4-bit quantization, OOMing a 107GiB Strix Halo GPU; the quantized model is ~28GB,
# so disable the warmup. (expandable_segments set via env on halo.)
_mu.caching_allocator_warmup = lambda *a, **k: None
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TrainingArguments, Trainer)
from peft import LoraConfig, get_peft_model

IGNORE_INDEX = -100
# Ported verbatim from godot-dodo finetune/train.py.
PROMPT_TEMPLATE = (
    "Below is an instruction that describes a GDScript coding task. "
    "Write code that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:")

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj"]


def load_records(path, limit):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
            if limit and len(recs) >= limit:
                break
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen4-35B-A3B"))
    ap.add_argument("--data", default="/tmp/godot4_train.jsonl")
    ap.add_argument("--out", default=os.path.expanduser("~/models/godot4-qwen4-adapter"))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--device-map", default="auto",
                    help="auto | single (all on GPU) | cpu (offload; for ROCm "
                         "gfx1151 where bnb 4-bit GPU kernels are unsupported)")
    ap.add_argument("--prompt-template", default="",
                    help="instruction template with {instruction}; defaults to the "
                         "GDScript template. Pass a blender/godot-specific template per dataset.")
    args = ap.parse_args()

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    # Strix Halo exposes unified memory to ROCm as device 0; give accelerate an
    # explicit budget so it doesn't offload to CPU/disk on a single-GPU box.
    free_gib = (torch.cuda.mem_get_info()[0] / 2**30) if torch.cuda.is_available() else 0.0
    max_mem = {0: f"{int(free_gib - 8)}GiB"} if torch.cuda.is_available() else None
    print("== gpu free GiB:", round(free_gib, 1), "max_memory:", max_mem, flush=True)
    print("== tokenizer ==", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print("== model (4-bit nf4) ==", flush=True)
    dmap = {"": 0} if args.device_map == "single" else ("cpu" if args.device_map == "cpu" else "auto")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map=dmap,
        trust_remote_code=True, torch_dtype=torch.bfloat16)
    model.gradient_checkpointing_enable()
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    # NOTE: do NOT call prepare_model_for_kbit_training (it dequantizes the full
    # model and OOM-killed the 123GB Strix Halo box, RSS >90GB) and do NOT set
    # requires_grad on 4-bit params manually (bitsandbytes rejects it). get_peft_model
    # freezes the base and adds trainable LoRA adapters; enable_input_require_grads
    # makes the 4-bit inputs differentiable for the LoRA path.
    model.enable_input_require_grads()

    lora = LoraConfig(r=args.lora_r, lora_alpha=32, lora_dropout=0.05,
                      task_type="CAUSAL_LM", target_modules=targets)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    recs = load_records(args.data, args.limit)
    print("== records:", len(recs), flush=True)

    def fmt(r):
        instr = r.get("instruction", "") or ""
        inp = r.get("input", "") or ""
        tpl = args.prompt_template or PROMPT_TEMPLATE
        prompt = tpl.format(instruction=instr + (("\n" + inp) if inp else ""))
        return prompt, (r.get("output", "") or "")

    eos = tok.eos_token_id
    class DS(Dataset):
        def __len__(self):
            return len(recs)
        def __getitem__(self, i):
            p, c = fmt(recs[i])
            pt = tok(p, add_special_tokens=False)["input_ids"]
            ct = tok(c, add_special_tokens=False)["input_ids"]
            ids = (pt + ct + [eos])[:args.max_len]
            labels = ([IGNORE_INDEX] * len(pt) + ct + [eos])[:args.max_len]
            return {"input_ids": ids, "labels": labels}

    def collate(fs):
        mx = max(len(f["input_ids"]) for f in fs)
        ii, am, lb = [], [], []
        for f in fs:
            n = len(f["input_ids"]); pad = mx - n
            ii.append(f["input_ids"] + [tok.pad_token_id] * pad)
            am.append([1] * n + [0] * pad)
            lb.append(f["labels"] + [IGNORE_INDEX] * pad)
        return {"input_ids": torch.tensor(ii), "attention_mask": torch.tensor(am),
                "labels": torch.tensor(lb)}

    on_cpu = (args.device_map == "cpu")
    ta = TrainingArguments(
        output_dir=args.out, max_steps=args.steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, bf16=(not on_cpu), use_cpu=on_cpu, logging_steps=10,
        save_steps=args.steps, save_total_limit=1,
        gradient_checkpointing=True, lr_scheduler_type="cosine",
        remove_unused_columns=False, report_to=[])
    trainer = Trainer(model=model, args=ta, train_dataset=DS(), data_collator=collate)
    print("== finetuning ==", flush=True)
    trainer.train()
    print("== saving adapter ==", flush=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("ADAPTER-SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()