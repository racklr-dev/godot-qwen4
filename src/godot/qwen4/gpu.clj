(ns godot.qwen4.gpu
  "GPU access for godot-qwen4. **jolt.gpu is the API; jolt-rocm shims it on AMD.**

  jolt.gpu (stdlib on jolt main) is FORWARD-ONLY: buffers, matmul (jolt.gpu.matrix
  mm!/mv!/rk!), custom kernels (compile-kernel) over Vulkan/SPIR-V + Metal. No
  backward, no optimizer. jolt-rocm (racklr-dev/jolt-rocm) is a ROCm FFI
  (hipMalloc / hipBLAS sgemm / hiprtc kernels), also forward-only.

  On halo strix (AMD gfx1151) the ROCm shim below serves the jolt.gpu call surface via
  ROCm, so forward ops run natively on AMD; when jolt.gpu lands backward/training the
  shim follows (swap what we can).

    swaps now (forward):  buffer      -> jolt.rocm alloc!/copy-h2d!/copy-d2h!
                          mm! / mm    -> jolt.rocm gemm!  (hipBLAS sgemm)
                          mv! / rk!   -> hipBLAS gemv/ger/syrk (small jolt-rocm addns)
    gap:                  compile-kernel -> jolt.rocm kernel! (hiprtc) EXISTS, but
                          jolt.gpu lowers kernels to SPIR-V/MSL (jolt.gpu.spirv/msl),
                          not HIP. A HIP printer (ROCm analogue of spirv.clj) is the
                          real build task before custom kernels run on ROCm.
    unavailable:          backward / optimizer (jolt.gpu is forward-only). Finetuning
                          the gradient step lives in a QLoRA backend (see train.clj),
                          NOT here.

  STATUS: STUB. The interface + ROCm mapping are sketched against the real jolt.rocm
  API (alloc!/free!/copy-h2d!/copy-d2h!/gemm!/kernel!). Not yet validated on hardware.
  TODO: matrix layout (jolt.gpu row-major vs hipBLAS column-major — C=A·B row-major
  needs the C'=B'·A' transpose trick), fp32 parity vs CPU, host pinned buffers."
  (:require [clojure.string :as str]))

;; --- guarded optional deps: this ns loads on a GPU-less dev box too ---
(def ^:private gpu-ok
  (try (require '[jolt.gpu :as gpu] '[jolt.gpu.matrix :as gmat]) true (catch Throwable _ false)))
(def ^:private rocm-ok
  (try (require '[jolt.rocm :as rocm]) true (catch Throwable _ false)))

(defn gpu-available? [] gpu-ok)
(defn rocm-available? [] rocm-ok)

(defn- backend-up?
  "Call a backend's :available? thunk, swallowing errors — a missing ROCm/Vulkan lib
   should read as 'not available', not crash the diagnostic."
  [b] (try (boolean ((:available? b))) (catch Throwable _ false)))

;; A backend is a plain map of fns (stub-friendly; no protocol machinery):
;;   {:name str
;;    :available? (fn [] boolean)
;;    :upload!    (fn [^bytes host nbytes] -> dev-handle {:ptr :nbytes :shape})
;;    :download   (fn [dev-handle nbytes] -> ^bytes host)
;;    :matmul!    (fn [a b c] -> c)   ; dev-handles; c := a·b, fp32; a m×k, b k×n, c m×n}

(defn jolt-gpu-backend
  "Native jolt.gpu (Vulkan/RADV or Metal). Delegates to jolt.gpu / jolt.gpu.matrix."
  []
  {:name "jolt.gpu"
   :available? (fn [] gpu-ok)
   :upload! (fn [^bytes host nbytes]
             ;; TODO: (gpu/buffer :float ...) + (gpu/write! ...) -> opaque jolt.gpu buffer.
             (throw (ex-info "stub: wire upload! to jolt.gpu buffer/write!" {})))
   :download (fn [h nbytes]
             ;; TODO: (gpu/read h) / (gpu/->vec h).
             (throw (ex-info "stub: wire download to jolt.gpu read" {})))
   :matmul! (fn [a b c]
             ;; TODO: delegate to jolt.gpu.matrix/mm! when a/b/c are jolt.gpu buffers.
             (throw (ex-info "stub: delegate matmul! to jolt.gpu.matrix/mm!" {})))})

(defn rocm-shim-backend
  "ROCm shim over the jolt.gpu surface, for halo strix (AMD gfx1151). Maps each op to
   the real jolt-rocm primitive. Forward-only, like jolt.gpu."
  []
  {:name "jolt-rocm-shim"
   :available?
   (fn []
     (try (when rocm-ok
            ((requiring-resolve 'jolt.rocm/init!) "/opt/rocm/lib")
            true)
       (catch Throwable _ false)))
   :upload!
   (fn [^bytes host nbytes]
     ;; Intended ROCm mapping (STUB — not wired yet):
     ;;   hp    <- jolt.ffi/alloc + write the host bytes (pinned)
     ;;   dptr  <- (jolt.rocm/alloc! nbytes)
     ;;   (jolt.rocm/copy-h2d! dptr hp nbytes)
     ;;   => {:ptr dptr :nbytes nbytes :shape ...}
     (throw (ex-info "stub: rocm-shim upload! not wired (alloc! + copy-h2d!)" {})))
   :download
   (fn [{:keys [ptr]} nbytes]
     ;; jolt.rocm copy-d2h! -> host byte array. TODO host buffer.
     (throw (ex-info "stub: wire download via jolt.rocm copy-d2h!" {})))
   :matmul!
   (fn [a b c]
     ;; c := a·b via hipBLAS sgemm. jolt.rocm gemm! signature: (gemm! c a b m n k)
     ;; for a:m×k, b:k×n, c:m×n. CAVEAT: hipBLAS is column-major; if jolt.gpu buffers
     ;; are row-major, compute cᵀ = bᵀ·aᵥ instead (transpose trick). VERIFY on hardware.
     (throw (ex-info "stub: wire matmul! to jolt.rocm gemm! (hipBLAS sgemm)" {})))})

(defn backends
  "All known backends, in preference order for halo strix (AMD): ROCm shim first
   (native), then jolt.gpu Vulkan. On a non-AMD box Vulkan may win."
  []
  [(rocm-shim-backend) (jolt-gpu-backend)])

(defn select-backend
  "Pick a backend. JOLT_QWEN4_GPU=rocm|vulkan|auto (default auto: first available)."
  ([] (select-backend (System/getenv "JOLT_QWEN4_GPU")))
  ([pref]
   (let [bs (backends)]
     (case (str/lower-case (or pref "auto"))
       "rocm"   (first (filter #(= "jolt-rocm-shim" (:name %)) bs))
       "vulkan" (first (filter #(= "jolt.gpu" (:name %)) bs))
       ;; auto: prefer the ROCm shim (native on halo strix AMD), fall back to jolt.gpu Vulkan
       (first (filter backend-up? bs))))))

(defn status
  "Human-readable backend availability (for diagnostics / README claims)."
  []
  {:jolt.gpu gpu-ok
   :jolt-rocm rocm-ok
   :backends (mapv (fn [b] {:name (:name b) :available? (backend-up? b)}) (backends))})