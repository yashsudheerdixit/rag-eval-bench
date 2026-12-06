# ML Model Registry, Shadow Testing, and Canary Rollouts

## Model Promotion Stages
Every trained model artifact promoted to serving progresses through four immutable stages in the Model Registry:
1. `Staging`: Artifact passes unit tests, schema signature validation, and SHA-256 checksum verification (`model.onnx.sha256`).
2. `Shadow`: Receives `10%` mirrored production traffic asynchronously without impacting client responses. Prediction latency and distribution parity are logged for `24 hours`.
3. `Canary`: Serves live user traffic at incremental weights (`5%` -> `25%` -> `100%`), holding each step for at least `30 minutes`.
4. `Production`: Full traffic ownership; previous Production version remains warm in standby for `72 hours` to enable instant rollback.

## Automated Canary Rollback Gates
The rollout controller evaluates Prometheus SLO gates every `60 seconds` during Canary promotion:
- **Latency Gate:** `p99_latency_ms <= 85ms` (and within `15%` of baseline Production model).
- **Error Rate Gate:** `error_rate < 0.005` (`0.5%` HTTP 5xx or inference exception rate).
- **Calibration Gate:** Mean predicted score drift must remain within `+/- 0.03` of the Shadow baseline.

Breaching any gate emits alert `MODEL_ROLLBACK_ERR_RATE` and immediately shifts `100%` of live traffic back to the standby Production model within `10 seconds`.

## Artifact Provenance and Reproducibility
Each registered model version stores its immutable Git commit SHA, training dataset snapshot ID, feature schema hash, and quantized/ONNX export flags. Unverified artifacts without a signed SHA-256 manifest are rejected by the serving admission webhook.
