# RAG-Eval-Bench: Automated Ablation Benchmark Report

- **Generated (UTC):** `2026-12-06T23:11:19.309282+00:00`
- **Dataset:** `44` queries (26 easy, 12 multi-hop, 6 unanswerable)
- **Embedding Backend:** `tfidf_svd`
- **Generation Provider:** `extractive_fallback`

## 1. End-to-End Configuration Ablation Matrix

| Experiment | Recall@3 | Recall@5 | MRR | NDCG@5 | Ctx Prec | Faithfulness | Relevancy | Cit Acc | Abstain Acc | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 Only (Fixed 256) | 0.961 | 1.000 | 1.000 | 0.981 | 0.948 | 1.000 | 0.740 | 1.000 | 1.000 | 2.4 |
| Dense Vector Only (Fixed 256) | 0.987 | 1.000 | 0.987 | 0.974 | 0.971 | 1.000 | 0.752 | 1.000 | 1.000 | 6.4 |
| Hybrid RRF (Fixed 256) | 0.974 | 1.000 | 0.987 | 0.975 | 0.966 | 1.000 | 0.751 | 1.000 | 1.000 | 6.7 |
| Hybrid RRF + Rerank (Markdown 512) | 0.974 | 1.000 | 0.987 | 0.978 | 0.942 | 1.000 | 0.775 | 1.000 | 1.000 | 10.8 |

## 2. Delta Summary (Best Hybrid+Rerank vs. BM25 Baseline)

- **Recall@5:** `1.000` -> `1.000` (`+0.000`)
- **MRR:** `1.000` -> `0.987` (`-0.013`)
- **NDCG@5:** `0.981` -> `0.978` (`-0.003`)
- **Answer Relevancy:** `0.740` -> `0.775` (`+0.035`)

## 3. Difficulty Breakdown (Easy vs. Multi-Hop vs. Unanswerable)

| Experiment | Easy Recall@5 | Easy MRR | Multi-Hop Recall@5 | Multi-Hop MRR | Unanswerable Abstention |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 Only (Fixed 256) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Dense Vector Only (Fixed 256) | 1.000 | 0.981 | 1.000 | 1.000 | 1.000 |
| Hybrid RRF (Fixed 256) | 1.000 | 0.981 | 1.000 | 1.000 | 1.000 |
| Hybrid RRF + Rerank (Markdown 512) | 1.000 | 1.000 | 1.000 | 0.958 | 1.000 |

## 4. Failure & Edge-Case Analysis (`hybrid_rrf_rerank_512`)

- **`eval_007` (easy)**: What causes ERR_POOL_EXHAUSTED_53300 and how should PgBouncer parameters be inspected and sized?
  - Expected: `['sql_pgbouncer_connection_pooling']` | Retrieved: `['sql_pgbouncer_connection_pooling', 'cloud_finops_spot_nodes', 'ml_feature_store_online_offline_skew', 'cloud_multi_region_failover', 'sql_pgbouncer_connection_pooling']`
  - Recall@5: `1.0` | Relevancy: `0.29` | Abstained: `False` (Relevance: `0.6682`)
- **`eval_016` (easy)**: How does automated 30-day secret rotation avoid dropping active application connections?
  - Expected: `['sec_secrets_rotation_kms']` | Retrieved: `['sec_secrets_rotation_kms', 'cloud_multi_region_failover', 'sql_read_replica_replication_lag', 'cloud_service_mesh_mtls', 'sql_pgbouncer_connection_pooling']`
  - Recall@5: `1.0` | Relevancy: `0.3` | Abstained: `False` (Relevance: `0.7542`)
- **`eval_024` (multi_hop)**: Which security policies govern workload identity certificates/tokens in Envoy mTLS and cloud IAM federation, and what are their TTLs?
  - Expected: `['cloud_service_mesh_mtls', 'sec_zero_trust_iam_policies']` | Retrieved: `['sec_zero_trust_iam_policies', 'sec_soc2_audit_logging', 'cloud_service_mesh_mtls', 'sec_incident_response_sev1', 'sec_secrets_rotation_kms']`
  - Recall@5: `1.0` | Relevancy: `0.3` | Abstained: `False` (Relevance: `0.7179`)
- **`eval_017` (easy)**: What six fields are mandatory in SOC 2 structured JSON audit logs and how long are logs retained?
  - Expected: `['sec_soc2_audit_logging']` | Retrieved: `['sec_soc2_audit_logging', 'ml_feature_store_online_offline_skew', 'sql_pgbouncer_connection_pooling', 'cloud_finops_spot_nodes', 'sql_postgres_mvcc_vacuum']`
  - Recall@5: `1.0` | Relevancy: `0.3125` | Abstained: `False` (Relevance: `0.85`)
- **`eval_013` (easy)**: What Triton dynamic batching and ONNX CPU thread settings prevent ERR_TRITON_QUEUE_TIMEOUT_429 and OpenMP thrashing?
  - Expected: `['ml_triton_dynamic_batching']` | Retrieved: `['ml_triton_dynamic_batching', 'cloud_k8s_autoscaling', 'sql_postgres_mvcc_vacuum', 'cloud_k8s_autoscaling', 'ml_feature_store_online_offline_skew']`
  - Recall@5: `1.0` | Relevancy: `0.475` | Abstained: `False` (Relevance: `0.87`)
