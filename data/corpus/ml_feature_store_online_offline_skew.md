# Feature Store Architecture and Training-Serving Skew

## Online vs. Offline Feature Stores
Machine learning pipelines maintain dual storage tiers backed by a single declarative feature definition:
- **Offline Store (Apache Iceberg / Parquet):** Stores historical feature snapshots for training dataset generation using point-in-time `ASOF JOIN` queries so labels never leak future feature values.
- **Online Store (Redis Cluster):** Stores only the latest materialized feature vector per entity key (`user_id`, `merchant_id`) with sub-`5ms` p99 read latency and a default `24-hour` TTL for session-level aggregations.

## Common Causes of Training-Serving Skew
Training-serving skew occurs when the feature values seen at online inference diverge from those computed offline during model training:
1. **Timezone and Window Boundaries:** Batch SQL pipelines computing daily counts in `UTC` while online streaming jobs bucket events in local server timezones.
2. **Stale Online Aggregations:** Kafka consumer lag causing Redis sliding-window counts (e.g., `tx_count_1h`) to undercount recent bursts.
3. **Imputation and Floating-Point Divergence:** Training pipelines using `float64` median imputation in pandas while C++/ONNX online serving replaces missing values with `0.0` in `float32`.

## Automated Skew Detection and Parity Audits
A scheduled hourly parity job samples `1%` of online inference requests, logs the exact feature vector served, and replays the point-in-time offline transformation for the same timestamp. If feature mismatch exceeds `skew_rate > 0.01` (`1%` of sampled entities diverging by more than `1e-4`), the pipeline flags the feature view as `DEGRADED` and blocks automated model retraining.
