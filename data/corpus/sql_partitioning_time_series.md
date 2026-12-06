# Time-Series Table Partitioning and Retention Archival

## Declarative Range Partitioning
Append-only event tables exceeding `100 GB` or `500 million` rows suffer from massive B-Tree index depth, slow `VACUUM` cycles, and expensive `DELETE`-based retention cleanups that create huge dead-tuple bloat.

Use PostgreSQL declarative partitioning by monthly or weekly boundaries:
```sql
CREATE TABLE telemetry_events (
    event_id UUID NOT NULL,
    tenant_id INT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    payload JSONB
) PARTITION BY RANGE (created_at);
```

## Partition Pruning and Query Requirements
Always include the partition key (`created_at`) in `WHERE` predicates so the planner activates `enable_partition_pruning = on` and scans only relevant child partitions instead of all historical tables. Never wrap the partition column in a non-immutable function like `DATE(created_at) = '2026-01-10'`; use half-open range predicates `created_at >= '2026-01-10' AND created_at < '2026-01-11'`.

## Automated Lifecycle Management (`pg_partman`)
- Configure `pg_partman` to pre-create `3` future monthly partitions ahead of schedule so midnight UTC rollovers never fail with `no partition of relation found for row`.
- Always maintain a `DEFAULT` partition solely as an emergency safety net, alerted on if non-empty.

## Lock-Free Retention Archival
Deleting old rows via `DELETE FROM telemetry_events WHERE created_at < now() - interval '180 days'` causes severe WAL spikes and MVCC bloat. Instead:
1. Run `ALTER TABLE telemetry_events DETACH PARTITION telemetry_events_2025_06 CONCURRENTLY;` (requires PostgreSQL 14+ and avoids blocking concurrent writes).
2. Export the detached table to ZSTD-compressed Parquet files in cold object storage.
3. Verify checksums and row counts before executing `DROP TABLE`.
