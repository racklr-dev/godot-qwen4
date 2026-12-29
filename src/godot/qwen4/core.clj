;; Orchestrator / CLI entry for godot-qwen4: finetune Qwen4-35B-A3B on GDScript for
;;   Godot 4, running on halo strix.
;; 
;;   Pipeline:  data -> config -> train (QLoRA backend bridge) -> eval -> export -> godot4
;; 
;;   jolt orchestrates; it does NOT do the gradient step (jolt.gpu/jolt-rocm are
;;   forward-only — README constraint 1). The train stage drives an external QLoRA backend
;;   (train.clj); the gpu stage (gpu.clj) accelerates forward/inference/eval, with the
;;   jolt-rocm shim serving jolt.gpu's surface on AMD.
;; 
;;   STATUS: data, config, train and eval are REAL — the QLoRA bridge produces real
;;   adapters (godot4 + blender: 16.7MB peft LoRA on Qwen4-35B-A3B, both verified).
;;   export (HF->GGUF) and gpu (jolt.rocm shim) remain pending on toolchain
;;   constraints (no jolt autograd; convert tooling not on halo). `-main` prints the
;;   plan + backend/gpu status so the pipeline is runnable-for-diagnostics.
(ns godot.qwen4.core
  (:require [godot.qwen4.gpu :as gpu]
            [godot.qwen4.train :as train]
            [godot.qwen4.config :as config]
            [godot.qwen4.data :as data]
            [godot.qwen4.eval :as eval]
            [godot.qwen4.export :as export]
            [clojure.pprint :as pp]))

(defn -main
  "Diagnostic entry: print backend/gpu/recipe/pipeline status."
  [& args]
  (println "godot-qwen4 — jolt finetuning of Qwen4-35B-A3B for Godot 4")
  (println "⚠️  scaffold: no stage trains yet; see README 'Hard constraints'.")
  (println "\n== GPU backends ==")
  (pp/pprint (gpu/status))
  (println "\n== finetune backend ==")
  (println "selected:" (:name (train/select-backend)))
  (println "note: gradient step runs in an external QLoRA backend, not in jolt.")
  (println "\n== Tier-2 Qwen4 target modules ==")
  (println (config/target-modules))
  (println "\nPipeline: data[real] config[real] train[real] eval[real] export[pending] gpu[pending]"))

;; Intended stage functions. run-data is REAL (godot.qwen4.data is implemented +
;; verified against the 62,533-record godot_dodo_4x_60k dataset); config/train/eval
;; are real (the QLoRA bridge produces adapters); export/gpu remain pending.
(defn run-data
  "Prepare the godot-dodo GDScript dataset -> JSONL for the finetune backend.
   Returns the stats map. REAL (not a stub)."
  ([out-path] (run-data out-path (data/default-dataset-path)))
  ([out-path dataset-path]
   (let [res (data/prepare dataset-path)]
     (data/write-jsonl! (:records res) out-path)
     (println "[data]" (data/stats-line res) "->" out-path)
     (:stats res))))
(defn run-train [recipe data-jsonl out-dir] (train/train! recipe data-jsonl out-dir))
(defn run-eval [metrics] (eval/promote? metrics))
(defn run-export [base adapter out quant] (export/->gguf (export/merge-adapter base adapter out) out quant))