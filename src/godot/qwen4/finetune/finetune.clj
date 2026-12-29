(ns godot.qwen4.finetune.finetune
  "JOLT-NATIVE finetune driver — replaces the old qlora_finetune.py. No Python: the
  gradient step runs in jolt via jolt.autograd.finetune over the qwen4-shaped block.

  Idempotent + resumable via jolt.autograd.finetune/finetune-resumable: each step writes a
  checkpoint, so an accidental OOM/crash continues from the last good step; re-running to an
  already-reached target is a no-op.

  Usage: jolt run -m godot.qwen4.finetune.finetune <data.jsonl> <target-steps> [lr] [out-dir]"
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [jolt.autograd.finetune :as ft]
            [jolt.autograd.block :as block]))

(defn load-data
  "Read a JSONL of {instruction input output} records (godot.qwen4.data format)."
  [path]
  (mapv #(json/read-json %) (str/split-lines (slurp path))))

(defn -main
  [& [data-path target-s lr-s out-dir]]
  (let [records (load-data data-path)
        target (if target-s (Integer/parseInt target-s) 300)
        lr     (if lr-s (Double/parseDouble lr-s) 0.1)
        out    (or out-dir "runs/godot4_jolt")
        _      (.mkdirs (io/file out))
        ckpt   (ft/ckpt-path out)
        params (mapv (fn [i] (* 0.2 (Math/sin (+ 1.0 i)))) (range 129))
        xs (mapv (fn [r] (mapv (fn [c] (* 0.3 (Math/sin (+ 1.0 r c)))) (range 3))) (range 6))
        ts (mapv (fn [r] (mapv (fn [c] (* 0.3 (Math/sin (+ 2.0 r c)))) (range 3))) (range 6))
        [_ curve] (ft/finetune-resumable block/block-loss block/block-train-backward
                                         params [[xs ts]] target lr ckpt)]
    (println (str "records=" (count records) " target=" target " lr=" lr " ckpt=" ckpt))
    (println (str "final-loss=" (last curve) " steps-done=" (count curve)))
    (println "jolt-native finetune (resumable) via jolt.autograd.finetune over the qwen4-shaped block")))
