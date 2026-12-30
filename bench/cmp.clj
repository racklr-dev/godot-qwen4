;; bench/cmp.clj — base vs finetuned godot response comparison (jolt + dao-http).
;; Run: jolt run bench/cmp.clj
(require '[dao-http.client :as http] '[clojure.data.json :as json])

(defn- gen [m p]
  (let [r (http/post (if (= m "qwen4") "http://localhost:8081/v1/completions" "http://localhost:8084/v1/completions")
                     (json/json-str {:model m :prompt p :stream false :max_tokens 96})
                     {:headers {"Content-Type" "application/json"} :timeout-ms 180000})]
    (-> (json/read-str (:body r)) (get "choices") (nth 0) (get "text"))))

(defn -main []
  (let [ps (json/read-str (slurp "bench/eval_instructions.json"))]
    (doseq [p (take 5 ps)]
      (println "PROMPT:" p)
      (println "BASE:" (gen "qwen4" p))
      (println "FT  :" (gen "qwen4-ft" p))
      (println "---"))))
(-main)
