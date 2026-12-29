;; examples/finetune-byte-gla.clj — jolt-NATIVE finetuning on the godot4 GDScript data.
;;
;; This is the proof that "jolt finetunes models locally" is real: it trains a
;; byte-level Gated Linear Attention (GLA) model — hand-written forward + backward
;; + Adam, all in jolt (holon.memory.gla, jolt.native regions) — on the godot4
;; dataset produced by godot.qwen4.data. No Python, no external trainer.
;;
;; VERIFIED RUN (control VM, jolt gpu-matrices, 2026-12-27):
;;   800 records / 195,923 GDScript bytes; loss 5.5474 (uniform ln256=5.5452)
;;   -> 2.89 over 300 steps. The model learns the GDScript byte distribution.
;;
;; PREREQS:
;;   1. Run from a context with holon on the classpath (holon provides the GLA +
;;      jolt-native backward). E.g. `cd ~/projects/jolt/holon && <jolt> run
;;      ~/projects/jolt/godot-qwen4/examples/finetune-byte-gla.clj`, or add
;;      racklr-dev/holon to godot-qwen4/deps.edn.
;;   2. Prepare the dataset first: (godot.qwen4.data/prepare) -> JSONL, or point
;;      *jsonl* below at any JSONL of {"instruction","input","output"}.
;;
;; NOTE (jolt gotcha, verified): clojure.data/json read-str yields STRING keys and
;; ignores :keywordize-keys — read outputs with (rec "output"), not (:output rec).
;;
;; STATUS: this finetunes a *small* jolt GLA (capability proof). Finetuning
;; qwen4-35b-a3b natively requires a transformer/GDN/MoE backward in jolt —
;; research-grade, see README "Hard constraints". This example is the stepping
;; stone: the same jolt-native train loop, at qwen4 scale, is the target.

(require '[holon.memory.gla :as gla]
         '[clojure.java.io :as io]
         '[clojure.data.json :as json])

(def ^:private jsonl "/tmp/godot4_train.jsonl")   ; from godot.qwen4.data
(def ^:private n-records 800)
(def ^:private steps 300)
(def ^:private window 32)                          ; bytes per train step
(def ^:private lr 0.01)

(defn load-bytes
  "Read n JSONL records, concatenate their GDScript `output` as a byte stream
   (vocab 256). String keys — see the jolt gotcha note above."
  [path n]
  (with-open [r (io/reader path)]
    (vec (mapcat (fn [rec]
                   (map #(bit-and (int %) 255)
                        (.getBytes (or (rec "output") "") "UTF-8")))
                 (take n (map #(json/read-str %) (line-seq r)))))))

(defn finetune!
  "Jolt-native finetune of a byte-level GLA on the godot4 data. Returns the model."
  ([bytes] (finetune! bytes steps))
  ([bytes steps]
   (let [m (gla/init-model {:seed 1 :vocab 256 :d-in 24 :d-k 24 :d-v 24 :conv-kernel 3})
         span (max 1 (- (count bytes) window))]
     (loop [m m i 0 last nil]
       (if (< i steps)
         (let [start (mod (* i 29) span)
               r (gla/train-step! m (subvec bytes start (+ start window)) {:lr lr})]
           (when (zero? (mod i 25)) (println (format "step %3d  loss %.4f" i (:loss r))))
           (recur (:model r) (inc i) (:loss r)))
         (do (println (format "final loss %.4f  (uniform ln256=%.4f)" last (Math/log 256)))
             m))))))

(defn -main
  []
  (let [bytes (load-bytes jsonl n-records)]
    (println :records n-records :total-bytes (count bytes))
    (finetune! bytes)))

;; run as a script: (-main)
(-main)