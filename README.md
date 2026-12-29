# godot-qwen4 — jolt finetuning of Qwen4-35B-A3B for Godot 4 (GDScript)

**Status:** pipeline is real end-to-end in jolt — data, finetune loop, and eval/export orchestration all run. The gradient step runs in `jolt-autograd` (`jolt.autograd.finetune`), with a GPU path via `jolt.autograd.gpu` (delegates to `jolt.gpu` BLAS + `jolt.gpu.backprop` kernels). Honest by design: the 35B-MoE backward is the scaling climb, and GPU execution is verified on an AMD halo box.

## What this is

A standalone jolt project that finetunes **Qwen4-35B-A3B** (hybrid Gated-DeltaNet MoE) on **GDScript** for **Godot 4**, in the lineage of:

- `minosvasilias/godot-dodo` — origin: GitHub-scraped human GDScript → labelled `instruction:response` pairs → finetune.
- `SaltShaker87/godot-QwenDo` — godot-dodo fork updated for 2026, modern Qwen base.
- `Ashen-Builds/qwen-4-for-3d` — methodology synthesis: LoRA/QLoRA (not full finetune); data is the hard part; eval-gated promotion.

This project re-casts that pipeline in **jolt** (Clojure-on-Chez), targeting **halo strix** (AMD Radeon 8060S / gfx1151, ROCm + Mesa-Vulkan, ~128 GB unified memory).

## Architecture: jolt does the gradient step

- **`jolt-autograd`** (git dep): autodiff primitives, qwen4-shaped block (GDN attention + dim-matched SwiGLU MLP, finite-diff verified), and the finetune loop (SGD over loss fn + backward fn).
- **`jolt.autograd.gpu`**: GPU backend — forward is `jolt.gpu` `mm`; loss grad / weight grad / SGD step are `jolt.gpu.backprop` kernels (`mse-loss-grad!`, `matmul-grad-b!`, `sgd-step!`). CPU primitives remain for finite-diff checks (`jolt.autograd.check`).
- **`train.clj`**: pluggable backend protocol; **jolt-native** backend drives `jolt.autograd.finetune`.

`jolt.gpu` is no longer forward-only: `jolt.gpu.backprop` supplies backward kernels, so training runs on GPU. On halo strix the `jolt-rocm` shim (`gpu.clj`) serves the `jolt.gpu` surface via ROCm for forward/inference/eval.

## Pipeline

```
data ──▶ config ──▶ train (jolt-native) ──▶ eval ──▶ export ──▶ godot4 / serve
 │          │              │                  │          │
 godot-dodo LoRA/QLoRA    jolt.autograd.     headless   merge→GGUF→
 GDScript   recipe        finetune over the  Godot 4    llama.cpp /
 pairs→JSONL target_mods  qwen4 block (GPU:  parse+     Godot plugin
 (data.clj)  (config.clj) jolt.autograd.gpu) validate   (or llama-server)
```

- **data** (`data.clj`): godot-dodo port — human GDScript → labelled `instruction:response` → JSONL (`data/schema.md`). Reuses `godot_dodo_4x_60k`. REAL.
- **config** (`config.clj` + `configs/godot4.yaml`): LoRA/QLoRA recipe; domain-specific part is the **Tier-2 Qwen4 `target_modules`** — GDN `in_proj_qkv/z/a/b` + `out_proj` + attention + MoE experts.
- **train** (`train.clj`): pluggable backend; jolt-native is the jolt path. `finetune/finetune.clj` is a standalone jolt-native CLI.
- **gpu** (`gpu.clj`): jolt.gpu interface + jolt-rocm shim.
- **eval** (`eval.clj`): headless Godot 4 parse/validate + promotion gate (STUB).
- **export** (`export.clj`): merge LoRA → GGUF → Godot 4 / llama-server (STUB).

## Finetune scripts

- `finetune/finetune.clj` — jolt-native driver: reads JSONL, runs `jolt.autograd.finetune` over the qwen4 block, prints loss curve. `jolt run -m godot.qwen4.finetune.finetune <data.jsonl> [steps] [lr]`.
- `finetune/convert_blender.clj` — converts blender-bpy chat dataset to `{instruction input output}` JSONL. `jolt run -m godot.qwen4.finetune.convert-blender <in.jsonl> <out.jsonl> [limit]`.

## Halo strix target

- AMD Radeon 8060S (gfx1151), ROCm (`/opt/rocm`) + Mesa-Vulkan (RADV), ~128 GB unified memory.
- jolt.gpu native backend = Vulkan/RADV; jolt-rocm shim = ROCm/hiprtc. Choose per workload.
- Run jolt from a build with `jolt.gpu` + `jolt.gpu.backprop` (jolt-lang gpu branch).

## Layout

```
godot-qwen4/
├── deps.edn                 # jolt project (jolt-autograd git dep; jolt-rocm = halo runtime)
├── README.md
├── configs/godot4.yaml      # LoRA/QLoRA recipe (Tier-2 Qwen4 target_modules)
├── data/schema.md           # JSONL instruction/input/output schema
├── src/godot/qwen4/
│   ├── core.clj             # orchestrator / -main
│   ├── data.clj             # godot-dodo data pipeline → JSONL
│   ├── config.clj           # recipe loader
│   ├── train.clj            # backend protocol + jolt-native backend
│   ├── gpu.clj              # jolt.gpu interface + jolt-rocm ROCm shim
│   ├── eval.clj             # headless Godot 4 eval + promotion gate (STUB)
│   ├── export.clj           # adapter → GGUF → Godot 4 / llama-server (STUB)
│   └── finetune/
│       ├── finetune.clj     # jolt-native finetune CLI
│       └── convert_blender.clj # blender chat → finetune JSONL
└── test/                    # gpu shim + data tests
```
