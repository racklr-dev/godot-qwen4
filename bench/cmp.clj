;; bench/cmp.clj — base vs finetuned godot response comparison.
;; Run: jolt run bench/cmp.clj  (or -m godot.bench.cmp if moved under src/)
(require '[json :as json])
(require '[clojure.string :as str])

(defn- post [url model prompt mt]
  (let [body (json/json-str {:model model :prompt prompt :stream false :max_tokens mt})
        u (java.net.URL. url)
        c (.openConnection u)]
    (.setRequestProperty c "Content-Type" "application/json")
    (.setDoOutput c true) (.setConnectTimeout c 90000) (.setReadTimeout c 120000)
    (doto (.getOutputStream c) (.write (.getBytes body "UTF-8")) (.close))
    (let [r (slurp (.getInputStream c))]
      (-> (json/read-str r) (get "choices") (nth 0) (get "text")))))

(defn- gen [m p] (post (if (= m "qwen4") "http://localhost:8081/v1/completions" "http://localhost:8084/v1/completions") m p 96))

(defn -main []
  (let [ps (json/read-str (slurp "bench/eval_instructions.json"))]
    (doseq [p (take 5 ps)]
      (println "PROMPT:" p)
      (println "BASE:" (gen "qwen4" p))
      (println "FT  :" (gen "qwen4-ft" p))
      (println "---"))))
