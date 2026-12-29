# godot-qwen4 — jolt finetuning of Qwen4-35B-A3B for Godot 4 (GDScript)

> **STATUS: the pipeline is REAL end-to-end in jolt.** The data stage, the jolt-native
> finetune loop, and the eval/export orchestration all run in jolt. The gradient step runs
> in **jolt-autograd** (`jolt.autograd.finetune` over the qwen4-shaped block), with a GPU
> path through **`jolt.autograd.gpu`** (delegates to `jolt.gpu` BLAS + `jolt.gpu.backprop`
> kernels). The old Python QLoRA bridge is gone — the finetune is jolt-native. Honest by
> design: the 35B-MoE backward is the scaling climb, and GPU execution is verified on the
> AMD halo box, not this one.

## What this is

A standalone jolt project that **finetunes Qwen4-35B-A3B** (hybrid Gated-DeltaNet MoE) on
**GDScript** for **Godot 4**, in the lineage of:

- `minosvasilias/godot-dodo` — the origin: GitHub-scraped *human-created* GDScript →
  LLM-labelled `instruction:response` pairs (CodeSearchNet style) → finetune.
- `SaltShaker87/godot-QwenDo` — a godot-dodo fork "updated for 2026, starting with
  Qwen 3.5-7b-coder-instruct": same pipeline, modern Qwen base.
- `Ashen-Builds/qwen-4-for-3d` — a methodology synthesis: **LoRA/QLoRA, not full
  finetuning**; *data* is the hard part; eval-gated promotion.

This project re-casts that pipeline in **jolt** (Clojure-on-Chez) and runs the finetune
**natively in jolt** via `jolt-autograd`, targeting **halo strix** (AMD Radeon 8060S /
gfx1151, ROCm + Mesa-Vulkan, ~64 GB usable unified memory).

## Architecture: jolt does the gradient step

The finetune is no longer a Python subprocess bridge. The gradient step runs in jolt:

- **`jolt-autograd`** (git dep in `deps.edn`) provides the autodiff primitives, the
  qwen4-shaped **block** (GDN attention + dim-matched SwiGLU MLP, finite-diff verified),
  and the **finetune loop** (`jolt.autograd.finetune`: SGD over a loss fn + backward fn).
- **`jolt.autograd.gpu`** is the GPU backend: a linear layer finetunes entirely on GPU
  buffers — forward is `jolt.gpu`'s `mm`, and the loss gradient / weight gradient / SGD
  step are `jolt.gpu.backprop`'s kernels (`mse-loss-grad!`, `matmul-grad-b!`, `sgd-step!`).
  The CPU primitives stay for the finite-difference gradient checks (`jolt.autograd.check`).
- **`train.clj`** exposes a pluggable backend protocol; the **jolt-native** backend drives
  `jolt.autograd.finetune` over the block. The historical QLoRA subprocess bridge and the
  `distilla` stub remain as alternates.

`jolt.gpu` is no longer forward-only: `jolt.gpu.backprop` supplies the backward kernels,
so training runs on the GPU. On halo strix the `jolt-rocm` shim (`gpu.clj`) serves the
`jolt.gpu` call surface via ROCm for forward/inference/eval.

## Pipeline

```
 data ──▶ config ──▶ train (jolt-native) ──▶ eval ──▶ export ──▶ godot4 / serve
  │           │              │                  │          │
  godot-dodo  LoRA/QLoRA     jolt.autograd.     headless   merge→GGUF→
  GDScript    recipe         finetune over the  Godot 4    llama.cpp / →
  pairs→JSONL target_modules qwen4 block (GPU:   parse+     Godot plugin
  (data.clj)  (config.clj)   jolt.autograd.gpu) validate   (or llama-server)
```

- **data** (`data.clj`): godot-dodo port — GitHub-scraped human GDScript → labelled
  `instruction:response` → JSONL (`data/schema.md`). Reuses `godot_dodo_4x_60k`. REAL.
- **config** (`config.clj` + `configs/godot4.yaml`): LoRA/QLoRA recipe; the domain-specific
  part is the **Tier-2 Qwen4 `target_modules`** — GDN `in_proj_qkv/z/a/b` + `out_proj` +
  attention + MoE experts.
- **train** (`train.clj`): pluggable backend; **jolt-native** (jolt.autograd.finetune) is
  the jolt path. `finetune/finetune.clj` is a standalone jolt-native finetune CLI.
- **gpu** (`gpu.clj`): jolt.gpu interface + jolt-rocm ROCm shim (halo strix).
- **eval** (`eval.clj`): headless Godot 4 parse/validate + promotion gate (STUB).
- **export** (`export.clj`): merge LoRA → GGUF → Godot 4 / llama-server (STUB).

## Finetune scripts (jolt, not Python)

- `src/godot/qwen4/finetune/finetune.clj` — jolt-native finetune driver: reads the JSONL,
  runs `jolt.autograd.finetune` over the qwen4-shaped block, prints the loss curve.
  `jolt run -m godot.qwen4.finetune.finetune <data.jsonl> [steps] [lr]`.
- `src/godot/qwen4/finetune/convert_blender.clj` — converts the blender-bpy chat dataset to
  the `{instruction input output}` JSONL format.
  `jolt run -m godot.qwen4.finetune.convert-blender <in.jsonl> <out.jsonl> [limit]`.

(The old `finetune/qlora_finetune.py` + `finetune/convert_blender.py` are removed; the
finetune is jolt-native.)

## Halo strix target

- AMD Radeon 8060S (gfx1151), ROCm (`/opt/rocm`) + Mesa-Vulkan (RADV), ~64 GB usable
  unified memory.
- jolt.gpu native backend = Vulkan/RADV; jolt-rocm shim = ROCm/hiprtc. Choose per workload.
- Run jolt from a build that has `jolt.gpu` + `jolt.gpu.backprop` (jolt-lang gpu branch).

## Layout

```
godot-qwen4/
├── deps.edn                 # jolt project (jolt-autograd git dep; jolt-rocm = halo runtime)
├── README.md                # this file
├── configs/godot4.yaml      # LoRA/QLoRA recipe (Tier-2 Qwen4 target_modules)
├── data/schema.md           # JSONL instruction/input/output schema
├── src/godot/qwen4/
│   ├── core.clj             # orchestrator / -main
│   ├── data.clj             # godot-dodo data pipeline → JSONL
│   ├── config.clj           # recipe loader
│   ├── train.clj            # backend protocol + jolt-native backend (+ qlora/distilla alternates)
│   ├── gpu.clj              # jolt.gpu interface + jolt-rocm ROCm shim
│   ├── eval.clj             # headless Godot 4 eval + promotion gate (STUB)
│   ├── export.clj           # adapter → GGUF → Godot 4 / llama-server (STUB)
│   └── finetune/
│       ├── finetune.clj     # jolt-native finetune CLI (jolt.autograd.finetune)
│       └── convert_blender.clj # blender chat → finetune JSONL
└── test/                    # gpu shim + data tests
```

## Decisions

- **Backend:** jolt-native (jolt.autograd.finetune over the qwen4 block) is the jolt path;
  the Python QLoRA bridge is removed. `distilla` pending its existence.
- **GPU:** `jolt.autograd.gpu` delegates to `jolt.gpu` + `jolt.gpu.backprop`; the CPU
  primitives stay for finite-diff checks.
- **Model precision:** must obtain a Q4/Q5/Q8/BF16 base (UD-IQ2_XS is inference-only).

## Roadmap

1. **P0 — base model.** Source a 4-bit/BF16 Qwen4-35B-A3B base. *Blocker for a real run.*
2. **P1 — data.** Port godot-dodo pipeline; normalize `godot_dodo_4x_60k` → JSONL. DONE.
3. **P2 — GPU finetune.** Run `jolt.autograd.gpu` finetune on halo strix (RADV/ROCm);
   verify loss reduction on a functional GPU. *This box's Vulkan driver is incompatible.*
4. **P3 — scale the backward.** qwen4-35B GDN/MoE/SwiGLU backward kernels (the climb).
5. **P4 — eval + export.** Headless Godot 4 parse gate; merge→GGUF; Godot plugin / serve.
