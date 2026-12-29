(ns godot.qwen4.finetune.convert-blender
  "Convert the blender-bpy-scripts chat dataset to the finetune instruction/output
  format — jolt port of the old convert_blender.py.

  Source: naazimsnh02/blender-bpy-scripts train.jsonl — chat messages
    [system: blender bpy context, user: task, assistant: bpy script].
  Output: JSONL of {instruction, input, output} where
    instruction = system context + user task (the blender scripting prompt),
    output      = the assistant bpy script (code fences stripped).

  Data preparation (auxiliary); the finetune backend is jolt-native (finetune.clj).
  Usage: jolt run finetune/convert_blender.clj <in.jsonl> <out.jsonl> [limit]"
  (:require [clojure.data.json :as json]
            [clojure.string :as str]))

(defn strip-fences
  "Strip a leading ```lang and trailing ``` from a code string."
  [s]
  (let [t (str/trim s)
        m (re-find #"^```[a-zA-Z]*\n(.*)\n```$" t)]
    (if m (second m) t)))

(defn convert
  "One chat record -> {instruction input output} or nil if no assistant turn."
  [rec]
  (let [msgs (get rec :messages [])
        sys-c  (first (keep (fn [m] (when (= "system"    (m :role)) (m :content))) msgs))
        user-c (first (keep (fn [m] (when (= "user"      (m :role)) (m :content))) msgs))
        asst-c (first (keep (fn [m] (when (= "assistant" (m :role)) (m :content))) msgs))]
    (when asst-c
      (let [instr (if sys-c (str/trim (str sys-c "\n\n" user-c)) (str/trim user-c))]
        {:instruction instr :input "" :output (strip-fences asst-c)}))))

(defn -main
  [& [inp outp limit-s]]
  (let [limit (if limit-s (Integer/parseInt limit-s) 0)
        lines (str/split-lines (slurp inp))
        n     (atom 0)
        kept  (atom 0)]
    (spit outp "")
    (doseq [line lines]
      (let [t (str/trim line)]
        (when (seq t)
          (swap! n inc)
          (when-not (and (pos? limit) (>= @kept limit))
            (when-let [c (convert (json/read-json t))]
              (when (seq (:output c))
                (spit outp (str (json/json-str c) "\n") :append true)
                (swap! kept inc)))))))
    (println (str "converted " @kept "/" @n " records -> " outp))))
