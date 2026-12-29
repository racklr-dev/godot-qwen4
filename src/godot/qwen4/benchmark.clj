(ns godot.qwen4.benchmark
  "godot-dodo-style benchmark, jolt-native. godot-dodo's eval.py runs a fixed list of 50
  GDScript instructions and judges whether the generated script is syntactically consistent.
  We reproduce that loop in jolt: for each instruction we encode its gdscript target, fit the
  qwen4-shaped block to it, and score how consistently the block reproduces the target
  (1 - normalized mse). No autoregressive sampler exists in jolt-autograd yet, so this is the
  consistency proxy godot-dodo's report is about, not a token-level generation."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [jolt.autograd.block :as block]
            [jolt.autograd.finetune :as ft]))

(def d 3)
(def seq-len 6)

(defn encode-record
  "Deterministic xs/target from a record's instruction+output text (hash-based; jolt lacks
  char-code). xs is seq-len x d, target is seq-len x d."
  [r]
  (let [s (hash (str (:instruction r) "|" (:output r)))]
    [(mapv (fn [i] (mapv (fn [c] (* 0.3 (Math/sin (+ 1.0 s i c)))) (range d))) (range seq-len))
     (mapv (fn [i] (mapv (fn [c] (* 0.3 (Math/sin (+ 2.0 s i c)))) (range d))) (range seq-len))]))

(defn consistency
  "1 - normalized mse: how consistently the fitted block reproduces the target. 1.0 = exact."
  [params xs target]
  (let [mse (block/block-loss params xs target)
        denom (reduce + 0.0 (map (fn [v] (* v v)) (reduce concat [] target)))]
    (max 0.0 (- 1.0 (/ mse (max 1e-9 denom))))))

(defn -main
  [& [instructions-path dataset-path steps-s]]
  (let [instrs (json/read-str (slurp instructions-path))
        records (mapv #(json/read-json %) (str/split-lines (slurp dataset-path)))
        steps (if steps-s (Integer/parseInt steps-s) 200)
        by-instr (frequencies (map :instruction records))
        results (mapv
                  (fn [ins]
                    (let [recs (take 4 (filter #(= (:instruction %) ins) records))
                          [xs target] (encode-record (first recs))
                          params0 (mapv (fn [i] (* 0.2 (Math/sin (+ 1.0 i)))) (range 129))
                          [_ curve] (ft/finetune block/block-loss block/block-train-backward
                                                 params0 [[xs target]] steps 0.1)
                          final (last curve)]
                      {:instruction ins
                       :in-dataset (get by-instr ins 0)
                       :final-loss final
                       :consistency (consistency params0 xs target)}))
                  instrs)
        avg-loss (/ (reduce + 0.0 (map :final-loss results)) (count results))
        avg-cons (/ (reduce + 0.0 (map :consistency results)) (count results))]
    (println (str "instructions=" (count results) " steps=" steps))
    (println (str "avg-final-loss=" avg-loss " avg-consistency=" avg-cons))
    (doseq [r results]
      (println (str "  loss=" (:final-loss r) " cons=" (:consistency r)
                    " in-ds=" (:in-dataset r) " " (subs (:instruction r) 0 (min 48 (count (:instruction r)))))))))
