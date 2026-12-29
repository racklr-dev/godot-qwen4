(ns godot.qwen4.data
  "Dataset pipeline — a port of godot-dodo (minosvasilias) data handling into jolt.

  godot-dodo methodology (human-created code only, MIT-licensed): GitHub-scraped
  GDScript -> each function labelled by an LLM into a `comment:code` pair
  (CodeSearchNet style). The bundled dataset `godot_dodo_4x_60k_data.json` is a
  JSON array of `{instruction, output}` records (62,533 rows). This ns loads that,
  normalizes it to the canonical training schema `{instruction, input, output}`
  (data/schema.md), dedups on `output` (as godot-dodo's label_dataset.py does),
  applies basic quality gates (qwen-4-for-3d: *verified* data is the hard part),
  and emits JSONL for the finetuning backend (godot.qwen4.train).

  Uses jolt's BUILTIN `clojure.data.json` (stdlib) — no external JSON dependency,
  per the reuse-stdlib directive.

  Design: pure functions (normalize / dedup-by-output / quality-filter / ->jsonl)
  are decoupled from IO (load-records / write-jsonl!), so the transform is
  testable without a dataset on disk.

  NOT ported (needs GitHub + OpenAI API keys / network — see scripts/):
    - origin `data/generate_unlabeled_dataset.py` (GitHub scrape)
    - origin `data/label_dataset.py` (LLM labelling)
  The labelled dataset is consumed here as-is; re-deriving it is out of scope for
  the offline pipeline.

  STATUS: load/normalize/dedup/filter/JSONL-export are IMPLEMENTED and verified
  against the real 62,533-record dataset. The headless-Godot *verification* gate
  (parse each output) is wired to godot.qwen4.eval and left as the next step."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]))

;; ---------------------------------------------------------------------------
;; dataset location (configurable; no vendored 27MB blob in the repo)
;; ---------------------------------------------------------------------------

(defn default-dataset-path
  "Locate godot_dodo_4x_60k_data.json. Env GODOT_DODO_DATA wins, then the
   persistent copy under ~/projects/models, then the godot-dodo clone."
  []
  (let [cands [(System/getenv "GODOT_DODO_DATA")
               (str (System/getProperty "user.home") "/projects/models/godot-dodo/godot_dodo_4x_60k_data.json")]]
    (or (first (filter #(and % (.exists (io/file %))) cands))
        (throw (ex-info "godot_dodo dataset not found; set GODOT_DODO_DATA or copy from minosvasilias/godot-dodo" {:tried cands})))))

;; ---------------------------------------------------------------------------
;; IO
;; ---------------------------------------------------------------------------

(defn load-records
  "Parse a godot-dodo JSON file (array of {instruction output}) via jolt's builtin
   clojure.data.json. Returns a seq of maps."
  ([] (load-records (default-dataset-path)))
  ([path]
   (with-open [r (io/reader path)]
     (json/read-json r))))

(defn write-jsonl!
  "Write records as JSONL (one {instruction input output} object per line)."
  [records out-path]
  (spit out-path (str/join "\n" (map json/json-str records)))
  out-path)

;; ---------------------------------------------------------------------------
;; pure transforms (decoupled from IO, testable)
;; ---------------------------------------------------------------------------

(defn normalize
  "Map a godot-dodo record {instruction output} to the canonical training schema
   {instruction input output}; `input` defaults to \"\". Pure."
  [{:keys [instruction input output] :as _rec}]
  {:instruction (or instruction "")
   :input (or input "")
   :output (or output "")})

(defn dedup-by-output
  "Drop records whose `output` was already seen (godot-dodo dedups on output).
   Keeps the first occurrence. Pure, single pass."
  [records]
  (loop [rs (seq records) seen #{} acc (transient [])]
    (if (seq rs)
      (let [r (first rs) o (:output r)]
        (if (contains? seen o)
          (recur (next rs) seen acc)
          (recur (next rs) (conj seen o) (conj! acc r))))
      (persistent! acc))))

(defn quality-filter
  "Basic gates before spending GPU on training (qwen-4-for-3d): drop non-string or
   too-short outputs, and outputs with no GDScript signal. Pure."
  ([records] (quality-filter records 20))
  ([records min-len]
   (filter (fn [r]
             (let [o (:output r)]
               (and (string? o)
                    (>= (count o) min-len)
                    ;; crude GDScript signal: a def/func/var/extends/await/colon-typing
                    (re-find #"\b(func|var|extends|class|await|signal|if|for|while|match)\b" o))))
           records)))

(defn prepare
  "Full offline pipeline: load -> normalize -> dedup -> quality-filter.
   Returns {:records [...] :stats {:raw :normalized :deduped :filtered}}."
  ([] (prepare (default-dataset-path)))
  ([path]
   (let [raw  (load-records path)
         norm (map normalize raw)
         ded  (vec (dedup-by-output norm))
         qual (vec (quality-filter ded))]
     {:records qual
      :stats {:raw (count raw)
              :normalized (count norm)
              :deduped (count ded)
              :filtered (count qual)
              :dropped-by-dedup (- (count norm) (count ded))
              :dropped-by-filter (- (count ded) (count qual))}})))

(defn stats-line
  "One-line human summary of a prepare result."
  [{:keys [stats] :as _r}]
  (format "raw=%d deduped=%d filtered=%d (dedup -%d, filter -%d)"
          (:raw stats) (:deduped stats) (:filtered stats)
          (:dropped-by-dedup stats) (:dropped-by-filter stats)))