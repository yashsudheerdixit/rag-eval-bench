# PostgreSQL Indexing: B-Tree, GIN, BRIN, and Lock-Free Creation

## Choosing the Right Index Type
- **B-Tree (Default):** Optimal for equality (`=`), range queries (`<`, `>`, `BETWEEN`), `ORDER BY`, and prefix `LIKE 'abc%'`. Supports composite multi-column keys where the leftmost column determines selectivity.
- **GIN (Generalized Inverted Index):** Optimal for `JSONB` containment (`@>`), array overlap (`&&`), and full-text search (`tsvector`). For JSONB workloads that only use `@>` containment, specify `jsonb_path_ops` operator class, which reduces index size by `30%–50%` compared to default `jsonb_ops`.
- **BRIN (Block Range Index):** Tiny footprint (often `< 1%` of B-Tree size) storing min/max values per 128-page block. Effective only when physical row order correlates strongly with the indexed column (e.g., append-only `created_at` timestamps).

## GIN Write-Amplification and `fastupdate`
GIN indexes defer inserts into a pending list when `fastupdate = on` (default). Once the pending list reaches `gin_pending_list_limit` (`4MB` default), the next unlucky `INSERT` or `UPDATE` must flush the entire pending list synchronously, causing sudden `200ms–1500ms` p99 write latency spikes. For latency-sensitive write tables, either set `fastupdate = off` or schedule frequent `VACUUM` passes and lower `gin_pending_list_limit = 1024` (1MB).

## Partial and Covering Indexes
- **Partial Indexes:** Add a selective `WHERE` clause (e.g., `CREATE INDEX idx_jobs_pending ON jobs (scheduled_at) WHERE status = 'PENDING';`) to shrink index size and avoid indexing 99% completed rows.
- **Covering Indexes (`INCLUDE`):** `CREATE INDEX idx_users_email_inc ON users (email) INCLUDE (status, tier);` enables Index-Only Scans without touching the heap table, provided the visibility map is kept clean by `autovacuum`.

## Zero-Downtime Index Creation
Standard `CREATE INDEX` acquires a `SHARE` lock that blocks all `INSERT`, `UPDATE`, and `DELETE` operations until completion. In production migrations, ALWAYS run `CREATE INDEX CONCURRENTLY` outside an explicit `BEGIN/COMMIT` transaction block, and clean up any `INVALID` index (`indisvalid = false`) before retrying if a build fails.
