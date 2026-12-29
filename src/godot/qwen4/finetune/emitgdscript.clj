(ns godot.qwen4.finetune.emitgdscript
  "Emit the prepared gdscript JSONL from the godot-dodo 60k corpus."
  (:require [godot.qwen4.data :as data]))

(defn -main [& [out-path]]
  (let [out (or out-path "data/gdscript.jsonl")
        res (data/prepare)]
    (println (data/stats-line res))
    (data/write-jsonl! (:records res) out)
    (println (str "wrote " (count (:records res)) " records to " out))))
