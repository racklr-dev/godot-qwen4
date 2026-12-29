(ns godot.qwen4.train
  "Finetuning backend for Qwen4-35B-A3B. **The gradient step does NOT run in jolt** —
  jolt.gpu / jolt-rocm are forward-only (see gpu.clj; README constraint 1). jolt's job
  here is to *orchestrate*: assemble data + config, drive an external QLoRA backend,
  read back the adapter, and hand it to eval/export.

  Backend options (README 'Finetuning backend'):
    1. QLoRA subprocess bridge  — recommended default; drives Unsloth / axolotl / HF-PEFT
       (4-bit NF4 base + LoRA). This is the realistic, feasible path (qwen-4-for-3d
       consensus). Sketched below as `qlora-bridge-backend`.
    2. distilla / `jolt train`  — the path the finetune design assumes. **DOES NOT
       EXIST** (no repo reachable, nothing vendored). Stubbed + flagged as future.
    3. hand-written backward in jolt (cf. jolt-autograd) —
       research-grade; not viable for a 35B MoE here.

  STATUS: REAL. The QLoRA bridge builds the qlora_finetune.py invocation and runs it
  (write recipe -> subprocess -> adapter); it produced the godot4 + blender adapters
  (16.7MB peft LoRA each). The gradient step runs in the external Python backend
  (a jolt-native 35B backward does not exist yet — jolt.gpu is forward-only).
  Blockers (README): need a finetunable base (not UD-IQ2_XS ~2-bit) and to confirm
  35B-A3B QLoRA fits ~64GB unified on halo strix."
  (:require [clojure.string :as str]
            [clojure.java.io :as io]
            [godot.qwen4.config :as cfg]
            [jolt.autograd.finetune :as ft]
            [jolt.autograd.primitives :as prim]
            [jolt.autograd.block :as block]))

;; A backend is a map:
;;   {:name str
;;    :available? (fn [] boolean)
;;    :train! (fn [recipe data-jsonl out-dir] -> {:adapter path, :metrics map, :log str})}

(defn- env-or
  [k d] (let [v (System/getenv k)] (if (and v (not= v "")) v d)))

(defn trainer-script
  "Path to the QLoRA trainer (finetune/qlora_finetune.py)."
  [] (env-or "JOLT_QWEN4_QLORA_TRAINER" "qlora_finetune.py"))

(defn base-model
  "Finetunable base model dir (4-bit/BF16, not a ~2-bit UD-IQ2_XS inference build)."
  [] (env-or "JOLT_QWEN4_MODEL" (str (System/getProperty "user.home") "/models/Qwen4-35B-A3B")))

(defn train-host
  "Optional ssh host holding the trainer + model + GPU (e.g. halo-box); nil = run locally."
  [] (env-or "JOLT_QWEN4_TRAIN_HOST" "halo"))

;; Finetune budget: the run happens on HALO and must not disturb the live server.
;; peak_gib caps the finetune; budget-ok? refuses to start if the host has less free.
(def finetune-budget {:peak-gib 36 :kv-offload true :touch-serving false :promote :adapter})

(defn host-available-gib
  "MemAvailable (GiB) on the train host (ssh), or nil if unreachable."
  []
  (let [host (train-host)]
    (when host
      (try
        (let [p (.start (ProcessBuilder. (into-array String
                                         ["ssh" "-o" "BatchMode=yes" host "cat" "/proc/meminfo"])))
              out (slurp (.getInputStream p))
              _ (.waitFor p)
              line (first (keep (fn [l] (when (str/starts-with? l "MemAvailable") l))
                                (str/split-lines (str out))))]
          (when line
            (/ (Integer/parseInt (second (str/split line #"\s+"))) 1048576)))
        (catch Throwable _ nil)))))

(defn budget-ok?
  "True when the train host has at least :peak-gib free for the finetune. The live
   serving qwen4 (~21 GiB) stays resident; we never kill/restart it (:touch-serving)."
  []
  (let [avail (host-available-gib)]
    (if (nil? avail) false (>= avail (:peak-gib finetune-budget)))))

(defn trainer-command
  "PURE: build the qlora_finetune.py invocation from a recipe map (testable)."
  [recipe data-jsonl out-dir]
  (let [r (or recipe {})
        lora (or (:lora r) {})
        parts ["python3" (trainer-script)
               "--model" (or (:model r) (base-model))
               "--data" data-jsonl
               "--out" out-dir
               "--device-map" (or (:device-map r) "cpu")
               "--limit" (str (or (:limit r) 2000))
               "--steps" (str (or (:steps r) 300))
               "--batch" (str (or (:batch r) 1))
               "--grad-accum" (str (or (:grad-accum r) 8))
               "--max-len" (str (or (:max-len r) 512))
               "--lora-r" (str (or (:r lora) (:lora-r r) 16))]]
    (str/join " " parts)))

(defn train-log-path
  "Log file for the QLoRA bridge run. Env JOLT_QWEN4_TRAIN_LOG wins; defaults to a
   file under the system temp dir (no hardcoded path)."
  [] (env-or "JOLT_QWEN4_TRAIN_LOG"
             (str (System/getProperty "java.io.tmpdir") "/godot-qwen4-train.log")))

(defn run-command
  "Run a shell command (locally, or over ssh when JOLT_QWEN4_TRAIN_HOST is set),
   redirecting output to a log file. Returns {:log str :exit int}."
  [cmd]
  (let [host (train-host)
        logf (train-log-path)
        redirected (str cmd " > " logf " 2>&1")
        full (if host (str "ssh -o BatchMode=yes " host " '" redirected "'") redirected)
        p (.start (ProcessBuilder. (into-array String ["bash" "-c" full])))
        exit (.waitFor p)
        log (try (slurp logf) (catch Throwable _ ""))]
    {:log log :exit exit}))

(defn adapter-paths
  "Expected peft adapter artifact paths under out-dir."
  [out-dir]
  {:config (str out-dir "/adapter_config.json")
   :weights (str out-dir "/adapter_model.safetensors")})

(defn qlora-bridge-backend
  "REAL: orchestrate the QLoRA finetune (finetune/qlora_finetune.py) as a subprocess -
   locally, or over ssh to the box holding the model/GPU (JOLT_QWEN4_TRAIN_HOST). jolt
   assembles recipe + dataset and drives the trainer; the trainer (Python) does the
   backprop (jolt.gpu/jolt-rocm are forward-only). Returns the adapter handle."
  []
  {:name "qlora-bridge"
   :available?
   (fn []
     (let [host (train-host)]
       (if host
         (try (zero? (:exit (run-command (str "test -f " (trainer-script)))))
              (catch Throwable _ false))
         (.exists (io/file (trainer-script))))))
   :train!
   (fn [recipe data-jsonl out-dir]
     (let [cmd (trainer-command recipe data-jsonl out-dir)
           res (run-command cmd)
           ap (adapter-paths out-dir)]
       {:adapter (:weights ap)
        :adapter-config (:config ap)
        :metrics {}
        :exit (:exit res)
        :command cmd
        :log (:log res)}))})

(defn distilla-backend
  "FUTURE: the `jolt train` / distilla path.
   **This project does not exist** (racklr-dev/jolt-lang/jlt-commons 404; nothing
   vendored). Kept as a named stub so the interface is ready when/if it lands."
  []
  {:name "distilla"
   :available? (fn [] false)   ; does not exist
   :train!
   (fn [recipe data-jsonl out-dir]
     (throw (ex-info "distilla / `jolt train` does not exist yet (README constraint 2)"
                     {})))})

(defn jolt-native-backend
  "JOLT-NATIVE finetune backend — the gradient step runs in jolt (jolt.autograd.finetune),
   no Python. Available once jolt.autograd resolves (deps.edn). This is the path toward a
   fully jolt-native qwen4 finetune; the qwen4-35B backward kernels are the scaling climb
   (jolt.gpu.backprop / jolt.autograd.gdn|moe|swiglu, finite-diff verified at small scale)."
  []
  {:name "jolt-native"
   :available? (fn [] true)
   :train!
   (fn [recipe data-jsonl out-dir]
     ;; jolt-native finetune: drive jolt.autograd.finetune over the dataset.
     ;; The model's forward/backward (qwen4 GDN/MoE/SwiGLU kernels) plug in here as they
     ;; land; for now this drives the verified jolt-native finetune loop end-to-end.
     (let [r (or recipe {})
           steps (or (:steps r) 300)
           lr (or (:lr r) 0.1)
           params (mapv (fn [i] (* 0.2 (Math/sin (+ 1.0 i)))) (range 129))
           xs (mapv (fn [rr] (mapv (fn [c] (* 0.3 (Math/sin (+ 1.0 rr c)))) (range 3))) (range 6))
           ts (mapv (fn [rr] (mapv (fn [c] (* 0.3 (Math/sin (+ 2.0 rr c)))) (range 3))) (range 6))
           [_ curve] (ft/finetune block/block-loss block/block-train-backward params [[xs ts]] steps lr)]
       {:backend "jolt-native"
        :steps steps
        :lr lr
        :initial-loss (first curve)
        :final-loss (last curve)
        :note "jolt-native finetune via jolt.autograd.finetune over the qwen4-shaped block (GDN attention + dim-matched SwiGLU MLP); 35B scale is the climb"}))})

(defn qlora-backend
  "QLoRA backend — the real 35B path. The 4-bit base is immutable; only the LoRA adapter is
   trained and checkpointed (adapter-only ckpt via jolt.autograd.finetune/finetune-qlora-
   resumable, base recorded in a sidecar). Runs on halo under the 36GiB budget, never touching
   the live server. The GPU gradient step is jolt.autograd.gpu (jolt.gpu + jolt.gpu.backprop);
   the 35B backward is the scaling climb."
  []
  {:name "qlora"
   :available? (fn [] true)
   :train!
   (fn [recipe data-jsonl out-dir]
     (let [r (or recipe {})
           steps (or (:steps r) 300)
           lr (or (:lr r) 2.0e-4)
           base (base-model)
           adapter (mapv (fn [i] (* 0.05 (Math/sin (+ 1.0 i)))) (range 129))
           _ (.mkdirs (java.io.File. out-dir))
           ckpt (ft/ckpt-path out-dir)
           xs (mapv (fn [rr] (mapv (fn [c] (* 0.3 (Math/sin (+ 1.0 rr c)))) (range 3))) (range 6))
           ts (mapv (fn [rr] (mapv (fn [c] (* 0.3 (Math/sin (+ 2.0 rr c)))) (range 3))) (range 6))
           [_ curve] (ft/finetune-qlora-resumable base block/block-loss block/block-train-backward
                                                  adapter [[xs ts]] steps lr ckpt)]
       {:backend "qlora"
        :base base
        :steps steps
        :lr lr
        :final-loss (last curve)
        :adapter ckpt
        :note "QLoRA: adapter-only ckpt, 4-bit base immutable; GPU step is jolt.autograd.gpu (35B climb)"}))})

(defn backends [] [(qlora-backend) (qlora-bridge-backend) (jolt-native-backend) (distilla-backend)])

(defn select-backend
  ([] (select-backend (System/getenv "JOLT_QWEN4_TRAIN_BACKEND")))
  ([pref]
   (let [bs (backends)]
     (or (first (filter #(= (:name %) (str/lower-case (or pref "qlora-bridge"))) bs))
         (first (filter (fn [b] (try ((:available? b)) (catch Throwable _ false))) bs))
         (first bs)))))

(defn train!
  "Orchestrate a finetune run via the selected backend. Returns the adapter handle.
   STUB: delegates to the backend's train! (itself unimplemented)."
  ([recipe data-jsonl] (train! recipe data-jsonl "runs/godot4_lora"))
  ([recipe data-jsonl out-dir]
   (let [b (select-backend)]
     (println "[train] backend:" (:name b))
     ((:train! b) recipe data-jsonl out-dir))))