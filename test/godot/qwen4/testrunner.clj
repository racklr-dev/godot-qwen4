(ns godot.qwen4.testrunner
  (:require [godot.qwen4.data :as d]
            [godot.qwen4.config :as c]
            [godot.qwen4.train :as t]
            [godot.qwen4.eval :as e]
            [clojure.string :as str]))

;; Tests for the godot-qwen4 library: data, config, train, eval.
;; ns-level docstring omitted deliberately (jolt require-resolution quirk:
;; an ns docstring preceding :require of project/mvn namespaces trips it).
;; gpu.clj / export.clj remain stubs and are not asserted here.

(def fails (atom 0))

(defn- check [name thunk]
  (try
    (let [r (thunk)]
      (if r (println "PASS" name) (do (println "FAIL" name) (swap! fails inc))))
    (catch Throwable e
      (println "FAIL" name (ex-message e))
      (swap! fails inc))))

(defn- run-all []
  (check "data load-records returns records"
         (fn []
           (let [r (d/load-records)]
             (and (coll? r) (pos? (count r))))))
  (check "config tier2 targets include GDN trunk"
         (fn []
           (let [ts (set (c/target-modules))]
             (and (contains? ts :in_proj_qkv)
                  (contains? ts :out_proj)
                  (contains? ts :q_proj)))))
  (check "train qlora-bridge builds command"
         (fn []
           (let [cmd (t/trainer-command {:steps 6 :limit 200} "/tmp/d.jsonl" "/tmp/out")]
             (and (str/includes? cmd "qlora_finetune.py")
                  (str/includes? cmd "--steps 6")))))
  (check "train backend select returns qlora-bridge"
         (fn []
           (= "qlora-bridge" (:name (t/select-backend)))))
  (check "eval promote? gate"
         (fn []
           (and (:promote (e/promote? {:script_parse_rate 0.95 :held_out_pass 0.85}))
                (not (:promote (e/promote? {:script_parse_rate 0.5 :held_out_pass 0.5}))))))
  (println (if (zero? @fails) "ALL-TESTS-PASS" (str "TEST-FAILURES: " @fails)))
  (System/exit (if (zero? @fails) 0 1)))

(defn -main [& _] (run-all))