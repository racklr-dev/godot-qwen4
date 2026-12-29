(ns godot.qwen4.eval
  "Evaluation with a *domain checker*, not an LLM judge (godot-dodo + jolt-finetune.md).
  For Godot: run a headless Godot 4 parse/validate check on generated scripts; jolt-finetune.md
  reports headless engine validation raised held-out pass 68->88 and script-parse 78->98.
  Wire the checker into the pipeline before promoting any adapter.

  STATUS: STUB (compile-safe, zero requires). The headless-Godot checker + promotion gate are
  TODO and need a Godot 4 binary + a served (finetuned) qwen4 endpoint. NOTE: a jolt
  require-resolution quirk on this build blocks even clojure.string in this ns while
  godot.qwen4.data loads the same requires fine — deferred until resolved. The finetune
  backend is godot.qwen4.train (QLoRA bridge); the adapter artifact is at
  ~/models/godot4-qwen4-adapter (halo) + ~/projects/models/godot4-qwen4-adapter (control VM).")

(defn godot-bin
  "Godot 4 binary path (JOLT_GODOT or ~/.local/bin/godot), or nil if absent."
  []
  (let [p (or (System/getenv "JOLT_GODOT")
              (str (System/getProperty "user.home") "/.local/bin/godot"))]
    (when (.exists (java.io.File. p)) p)))

(defn promote?
  "Promotion gate: promote when script-parse + held-out pass meet thresholds. PURE."
  ([metrics] (promote? metrics {:min-parse 0.90 :min-pass 0.80}))
  ([metrics {:keys [min-parse min-pass] :or {min-parse 0.90 min-pass 0.80}}]
   (let [pr (double (or (:script_parse_rate metrics) 0))
         hp (double (or (:held_out_pass metrics) 0))]
     {:promote (and (>= pr min-parse) (>= hp min-pass))
      :script_parse_rate pr :held_out_pass hp
      :min-parse min-parse :min-pass min-pass})))

(defn headless-parse
  "Run a headless Godot 4 parse/validate on a script. STUB: {:available (some? godot)}
   until wired to a Godot binary + the generated-script pipeline."
  [_script]
  {:ok nil :available (some? (godot-bin)) :output "stub: headless Godot checker not wired"})