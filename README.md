# godot-qwen4 — jolt finetuning of Qwen4-35B-A3B for Godot 4 (GDScript)

> **STATUS: SCAFFOLD + PLAN; the data stage is REAL.** This is a skeleton, not a working
> finetuner. Read **Hard constraints** before building on it. Nothing here *trains* a
> model yet; the finetuning backend is an unresolved dependency (see below). The **data
> pipeline** (`godot.qwen4.data`) IS implemented and verified against the real
> godot_dodo_4x_60k dataset (62,533 → 62,465 records, jolt-builtin `clojure.data/json`).
> Honest by design — no overclaiming.

## What this is

A standalone jolt project that **orchestrates** finetuning **Qwen4-35B-A3B** on
**GDScript** for **Godot 4**, in the lineage of:

- `minosvasilias/godot-dodo` — the origin: GitHub-scraped *human-created* GDScript →
  LLM-labelled `instruction:response` pairs (CodeSearchNet style) → finetune
  (HF/Python), starcoder/llama. Only MIT-licensed code is trained on.
- `SaltShaker87/godot-QwenDo` — a godot-dodo fork "updated for 2026, starting with
  Qwen 3.5-7b-coder-instruct": same pipeline, modern Qwen base.
- `Ashen-Builds/qwen-4-for-3d` — a methodology synthesis (141 community replies):
  **LoRA/QLoRA, not full finetuning**; *data* is the hard part (~70% data / 25% eval /
  5% config); a few hundred–1k *verified* examples suffice; hours per run on one GPU;
  eval-gated promotion.

This submodule re-casts that pipeline in **jolt** (Clojure-on-Chez), targets
**Qwen4-35B-A3B** (hybrid Gated-DeltaNet MoE), and is built to run on **halo strix**
(AMD Radeon 8060S / gfx1151, ROCm + Mesa-Vulkan, ~64 GB usable unified memory).

## Hard constraints (read first — these decide the architecture)

1. **`jolt.gpu` is forward-only.** It exposes GPU matmul / buffers / kernels
   (`mm!`, `mv!`, `rk!`, `buffer`, `compile-kernel`; Vulkan/SPIR-V + Metal backends)
   but has **no backward, no optimizer, no autodiff**. `jolt-rocm` (ROCm FFI:
   hipBLAS sgemm + hiprtc kernels) is likewise forward-only. **Backprop cannot run on
   jolt.gpu today.** They accelerate the *forward* pass, inference, and eval.
2. **`distilla` / `jolt train` does not exist.** `holon/jolt-finetune.md` references a
   `jolt train` CLI from a "distilla" project; no such repo is reachable
   (racklr-dev / jolt-lang / jlt-commons all 404) and none is vendored. The finetuning
   backend it implies is **unavailable**; `train.clj` treats it as a future adapter.
3. **The local Qwen4 weights are UD-IQ2_XS (~2-bit, 22.78 GiB)** at
   `~/projects/models/qwen4-35b-a3b/UD-IQ2_XS`. ~2-bit is **too low-precision to
   finetune** (QLoRA wants a 4-bit NF4 or 8-bit/BF16 base). A Q4/Q5/Q8 or BF16
   GGUF/safetensors base must be obtained first.
4. **35B-MoE finetuning on one Strix Halo iGPU is tight and unverified.** A3B = 3B
   *active* params helps inference, but QLoRA still needs base + LoRA + activations +
   optimizer state through ~30 Gated-DeltaNet layers. Feasibility on ~64 GB unified is
   **a real experiment, not an assumption**. (The halo qwen4 *serving* stack actually
   runs on a separate RTX-3050 laptop box per `halo/scripts/serve-qwen4.sh`.)
5. **godot-dodo's finetuner is HF/Python.** "Porting to jolt" = jolt *orchestrating* a
   QLoRA backend (subprocess bridge), not re-implementing transformer backprop in jolt.

## GPU architecture: jolt.gpu is the API, jolt-rocm shims it on AMD

`jolt.gpu` is the target interface. On halo strix (AMD gfx1151) **`jolt-rocm` shims
`jolt.gpu`** so the same call surface is served by ROCm, and when `jolt.gpu` later lands
the missing pieces (backward / training / fuller coverage) the shim follows. Swap what
we can now:

| jolt.gpu op            | ROCm shim backend        | status                       |
|------------------------|--------------------------|------------------------------|
| `buffer` / host<->dev  | `jolt.rocm alloc!/copy-h2d!/copy-d2h!` | **swap now** (forward) |
| `mm!` / `mm` (matmul)  | `jolt.rocm gemm!` (hipBLAS sgemm)      | **swap now** (forward) |
| `mv!` / `rk!`          | hipBLAS gemv/ger/syrk    | needs small jolt-rocm addns  |
| `kernel` / `compile-kernel` | `jolt.rocm kernel!` (hiprtc)     | **gap**: jolt.gpu lowers kernels to SPIR-V/MSL, not HIP — a HIP printer (ROCm analogue of `spirv.clj`) is the real build task |
| backward / optimizer   | —                        | **unavailable** (constraint 1) |

So: BLAS-level forward ops swap to ROCm today; custom-kernel execution needs a HIP
lowering backend; gradient training is out of reach until jolt.gpu (or a hand-written
backward, cf. holon's GLA) provides it. See `src/godot/qwen4/gpu.clj`.

## Finetuning backend (the crux — unresolved)

`train.clj` defines a pluggable backend protocol. Realistic options, in order:

1. **QLoRA subprocess bridge (recommended default).** jolt assembles data + config and
   drives Unsloth / axolotl / HF-PEFT (QLoRA, 4-bit base) via subprocess; jolt reads back
   the adapter. Matches qwen-4-for-3d's consensus and is actually feasible. *This is the
   default adapter sketched in `train.clj`.*
2. **`distilla` / `jolt train`** — the path `jolt-finetune.md` assumes. **Does not exist
   yet.** A future adapter; stubbed and flagged, not pretended to work.
3. **Hand-written backward in jolt** (cf. `holon.memory.gla`'s jolt.native forward+backward)
   — research-grade; not viable for a 35B MoE in this submodule.

jolt.gpu / jolt-rocm accelerate the **forward pass, inference, and eval** in all cases;
they do not perform the gradient step.

## Pipeline

```
 data ──▶ config ──▶ train (backend bridge) ──▶ eval ──▶ export ──▶ godot4 / serve
  │           │              │                     │          │
  godot-dodo  LoRA/QLoRA     QLoRA subprocess      headless   merge→GGUF→
  GDScript    recipe (Tier-2  bridge (Unsloth/     Godot 4    llama.cpp / →
  pairs→JSONL target_modules) axolotl/HF-PEFT)     parse+     Godot plugin
  (godot_dodo_4x_60k)        [jolt.gpu/jolt-rocm    validate  (or llama-server)
                              forward/eval accel)   gate
```

- **data** (`data.clj`): port of godot-dodo — GitHub-scraped human GDScript → labelled
  `instruction:response` → JSONL (`data/schema.md`). Reuses `godot_dodo_4x_60k`.
- **config** (`config.clj` + `configs/godot4.yaml`): LoRA/QLoRA recipe. The domain-specific
  part is the **Tier-2 Qwen4 `target_modules`** — GDN `in_proj_qkv/z/a/b` + `out_proj`
  (the ~30 linear-attention layers a generic LoRA config misses) + attention + MoE experts.
- **train** (`train.clj`): pluggable backend; QLoRA bridge default; distilla future.
- **gpu** (`gpu.clj`): jolt.gpu interface + jolt-rocm ROCm shim (halo strix).
- **eval** (`eval.clj`): headless Godot 4 parse/validate + held-out tasks + promotion gate
  (jolt-finetune.md cites 68%→88% held-out pass, 78%→98% script-parse with engine validation).
- **export** (`export.clj`): merge LoRA → GGUF → Godot 4 (llama.cpp) or llama-server.

## Halo strix target

- AMD Radeon 8060S (gfx1151), ROCm (`/opt/rocm`) + Mesa-Vulkan (RADV), ~64 GB usable
  unified memory (GTT default ~50% of 128 GB; BIOS-adjustable).
- jolt.gpu native backend = Vulkan/RADV (works here, verified on the gpu-matrices branch);
  jolt-rocm shim = ROCm/hiprtc (native AMD path). Choose per workload in `gpu.clj`.
- Run jolt from a build that has `jolt.gpu` (jolt-lang main / gpu-matrices).

## Layout

```
godot-qwen4/
├── deps.edn                 # jolt project (min-version, data.json; jolt-rocm = halo runtime)
├── README.md                # this plan
├── configs/godot4.yaml      # LoRA/QLoRA recipe (Tier-2 Qwen4 target_modules)
├── data/schema.md           # JSONL instruction/input/output schema
├── src/godot/qwen4/
│   ├── core.clj             # orchestrator / -main
│   ├── data.clj             # godot-dodo data pipeline → JSONL
│   ├── config.clj           # recipe loader
│   ├── train.clj            # finetuning backend protocol + QLoRA bridge + distilla stub
│   ├── gpu.clj              # jolt.gpu interface + jolt-rocm ROCm shim
│   ├── eval.clj             # headless Godot 4 eval + promotion gate
│   └── export.clj           # adapter → GGUF → Godot 4 / llama-server
└── test/                    # (stub) gpu shim + data tests
```

## Decisions (flagged — cheap to change)

- **Backend:** QLoRA subprocess bridge as the default train path (jolt orchestrates,
  Python trains). `distilla` pending its existence. *Confirm or redirect.*
- **Name/location:** `godot-qwen4` under `~/projects/jolt/`, namespace `godot.qwen4`
  (follows faraday-holon → `faraday.holon`). Org would be `racklr-dev` (not pushed).
- **GPU module:** jolt.gpu is the API; jolt-rocm shims it on AMD. Vulkan/RADV vs
  ROCm/hiprtc selectable per workload.
- **Model precision:** must obtain a Q4/Q5/Q8/BF16 base (IQ2_XS is too low).

## Roadmap

1. **P0 — resolve the backend + base model.** Decide QLoRA bridge vs build distilla;
   source a 4-bit/BF16 Qwen4-35B-A3B base. *Blocker for any real run.*
2. **P1 — data.** Port godot-dodo pipeline; normalize `godot_dodo_4x_60k` → JSONL;
   verification/dedup pass.
3. **P2 — GPU shim.** Implement the jolt-rocm shim for `buffer`+`mm!` (hipBLAS), then a
   HIP kernel printer for `compile-kernel`. Validate forward parity vs CPU on halo strix.
4. **P3 — train bridge.** QLoRA subprocess adapter; first adapter on a few hundred
   verified GDScript examples.
5. **P4 — eval + export.** Headless Godot 4 parse gate; merge→GGUF; Godot plugin /
   llama-server smoke.
6. **P5 — feasibility experiment.** Measure QLoRA memory/time for 35B-A3B on strix;
   report honestly (it may not fit — that's a result, not a failure).
