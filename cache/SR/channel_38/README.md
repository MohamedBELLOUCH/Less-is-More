# Shared channel-38 SR models

Completed SR training in any experiment notebook publishes its committed channel-38 policy here after at least one accepted global update. This includes joint training, threshold-sequence experiments, real SR diagnostics, and SR calibration. Each file retains the weights, architecture, observation length, CCA actions, training timestamp, and source path. Reloading a training cache does not refresh its timestamp.

With `AP_PROP=0`, SR-enabled evaluation arms load the newest compatible policy from this folder. All APs on channel 38 infer frozen CCA thresholds; other channels and the RAPSOVA-only baseline use fixed CCA. Training metrics remain those of the current run: zero SR overhead and learning performance.

Evaluation records the selected filename and SHA-256 digest. If no compatible trained policy exists, it asks you to run SR training with `AP_PROP>0` in any experiment notebook first. Existing completed training caches can be imported with `spatial_reuse_dqn.model_cache.import_existing_sr_models()`; an empty shared cache triggers this import automatically.
