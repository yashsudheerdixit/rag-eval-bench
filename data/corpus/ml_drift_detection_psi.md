# Production Model Drift Detection and Retraining Triggers

## Population Stability Index (PSI)
We monitor covariate (feature) and prediction score drift every `6 hours` comparing the live inference sliding window (`24h`) against the training reference distribution using Population Stability Index (PSI) across 10 quantile bins:
- `PSI < 0.10`: Stable distribution; no action required.
- `0.10 <= PSI <= 0.25`: Moderate shift; emit a Slack warning to the ML platform channel and inspect top contributing features.
- `PSI > 0.25`: Significant distribution drift; automatically trigger the candidate retraining DAG and page the model owner if prediction entropy also spikes.

## Continuous and Embedding Drift Tests
For high-dimensional embeddings and continuous unbinned features where fixed quantile binning hides local shifts:
- Run a two-sample **Kolmogorov-Smirnov (KS) test** on top principal components, flagging drift when `p_value < 0.01` across at least 3 consecutive windows.
- Compute **Jensen-Shannon Divergence (JSD)** for categorical feature cardinality shifts and unseen token rates (`oov_rate > 0.05`).

## Mitigating Ground-Truth Label Delay
In fraud detection and credit risk models, ground-truth labels arrive `7 to 30 days` after prediction. Do not wait for delayed labels to detect silent degradation:
- Track **prediction confidence entropy** and positive prediction rate (`PPR`) hourly.
- Cross-reference upstream feature store `skew_rate` before attributing a PSI alert to genuine real-world concept drift, because broken upstream ingestion often masquerades as model drift.
