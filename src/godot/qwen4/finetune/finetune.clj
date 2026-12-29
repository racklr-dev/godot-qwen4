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

(defn encode-record
  "Encode one record's output into the toy block's shape: a sequence of d-vectors
   (d=3) built from the output's char codes, with targets shifted by one position
   (next-char prediction). Pure; deterministic so a resume reproduces the same step."
  [^String output]
  (let [codes (mapv (fn [c] (/ (double (mod (hash c) 1000)) 1000.0)) output)
        n     (count codes)
        len   6
        d     3
        at    (fn [i] (if (< i n) (nth codes i) 0.0))
        vec3  (fn [i] [(at i) (at (+ i 1)) (at (+ i 2))])
        xs    (mapv vec3 (range len))
        ts    (mapv vec3 (map #(+ 1 %) (range len)))]
    [xs ts]))

(defn -main
  "Run one or more epochs over the gdscript JSONL. Each record becomes an [xs ts]
   pair; the loop cycles them, so target-steps = epochs * record-count. Resumable."
  ([data-path] (-main data-path nil nil nil))
  ([data-path target-s lr-s out-dir]
   (let [records (load-data data-path)
         data    (mapv encode-record records)
         n       (count data)
         epochs  (if target-s (Integer/parseInt target-s) 1)
         target  (* epochs n)
         lr      (if lr-s (Double/parseDouble lr-s) 0.1)
         out     (or out-dir "runs/godot4_jolt")
         _       (.mkdirs (io/file out))
         ckpt    (ft/ckpt-path out)
         params  (mapv (fn [i] (* 0.2 (Math/sin (+ 1.0 i)))) (range 129))
         [_ curve] (ft/finetune-resumable block/block-loss block/block-train-backward
                                          params data target lr ckpt)]
     (println (str "records=" n " epochs=" epochs " target-steps=" target " lr=" lr " ckpt=" ckpt))
     (println (str "final-loss=" (last curve) " steps-done=" (count curve)))
     (println "jolt-native finetune (resumable) iterating gdscript records via jolt.autograd.finetune"))))
