# RAG-Eval-Bench: Automated Ablation Benchmark Report

- **Generated (UTC):** `2026-12-06T23:00:57.680087+00:00`
- **Dataset:** `34` queries (18 easy, 10 multi-hop, 6 unanswerable)
- **Embedding Backend:** `tfidf_svd`
- **Generation Provider:** `extractive_fallback`

## 1. End-to-End Configuration Ablation Matrix

| Experiment | Recall@3 | Recall@5 | MRR | NDCG@5 | Ctx Prec | Faithfulness | Relevancy | Cit Acc | Abstain Acc | p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 Only (Fixed 256) | 0.946 | 1.000 | 1.000 | 0.977 | 0.969 | 1.000 | 0.739 | 1.000 | 1.000 | 2.7 |
| Dense Vector Only (Fixed 256) | 0.982 | 1.000 | 1.000 | 0.981 | 0.975 | 1.000 | 0.754 | 1.000 | 1.000 | 6.5 |
| Hybrid RRF (Fixed 256) | 0.964 | 1.000 | 1.000 | 0.983 | 0.985 | 1.000 | 0.753 | 1.000 | 1.000 | 7.2 |
| Hybrid RRF + Rerank (Markdown 512) | 0.982 | 1.000 | 1.000 | 0.984 | 0.938 | 1.000 | 0.777 | 1.000 | 1.000 | 11.6 |

## 2. Delta Summary (Best Hybrid+Rerank vs. BM25 Baseline)

- **Recall@5:** `1.000` -> `1.000` (`+0.000`)
- **MRR:** `1.000` -> `1.000` (`+0.000`)
- **NDCG@5:** `0.977` -> `0.984` (`+0.007`)
- **Answer Relevancy:** `0.739` -> `0.777` (`+0.038`)

## 3. Difficulty Breakdown (Easy vs. Multi-Hop vs. Unanswerable)

| Experiment | Easy Recall@5 | Easy MRR | Multi-Hop Recall@5 | Multi-Hop MRR | Unanswerable Abstention |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 Only (Fixed 256) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Dense Vector Only (Fixed 256) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid RRF (Fixed 256) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid RRF + Rerank (Markdown 512) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## 4. Failure & Edge-Case Analysis (`hybrid_rrf_rerank_512`)

- **`eval_007` (easy)**: What causes ERR_POOL_EXHAUSTED_53300 and how should PgBouncer parameters be inspected and sized?
  - Expected: `['sql_pgbouncer_connection_pooling']` | Retrieved: `['sql_pgbouncer_connection_pooling', 'cloud_finops_spot_nodes', 'ml_feature_store_online_offline_skew', 'cloud_multi_region_failover', 'sql_postgres_mvcc_vacuum']`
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
  - Expected: `['ml_triton_dynamic_batching']` | Retrieved: `['ml_triton_dynamic_batching', 'cloud_k8s_autoscaling', 'sql_postgres_mvcc_vacuum', 'ml_feature_store_online_offline_skew', 'ml_model_registry_canary']`
  - Recall@5: `1.0` | Relevancy: `0.475` | Abstained: `False` (Relevance: `0.87`)
