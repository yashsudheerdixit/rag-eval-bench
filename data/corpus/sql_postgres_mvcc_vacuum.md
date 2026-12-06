# PostgreSQL MVCC, Table Bloat, and Autovacuum Tuning

## How MVCC Creates Dead Tuples
PostgreSQL Multi-Version Concurrency Control (MVCC) never overwrites rows in place. Every `UPDATE` or `DELETE` marks the old tuple version with an `xmax` transaction ID and writes a new tuple version (`xmin`). Until background vacuuming reclaims space occupied by tuples invisible to all active snapshots, those dead tuples remain on heap pages, causing table and index bloat and degrading sequential and index scan latency.

## Tuning Autovacuum for High-Churn Tables
Default PostgreSQL autovacuum settings (`autovacuum_vacuum_scale_factor = 0.2`, `autovacuum_vacuum_cost_limit = 200`) are too conservative for multi-million-row OLTP tables, causing infrequent, massive vacuum runs.

For high-write tables (`orders`, `session_events`, `outbox`):
- Override per-table storage parameters: `ALTER TABLE orders SET (autovacuum_vacuum_scale_factor = 0.02, autovacuum_analyze_scale_factor = 0.01);`
- Increase global `autovacuum_vacuum_cost_limit = 1000` (and `autovacuum_vacuum_cost_delay = 2ms`) on NVMe SSD instances so vacuum keeps pace with dead tuple generation.
- Set `autovacuum_max_workers = 6` on databases with more than 50 active tables.

## Transaction ID (XID) Wraparound Protection
PostgreSQL uses 32-bit transaction IDs. If `age(relfrozenxid)` exceeds `200,000,000` (`autovacuum_freeze_max_age`), PostgreSQL launches aggressive anti-wraparound vacuums; reaching 2 billion forces database shutdown to prevent data corruption. Monitor `max(age(datfrozenxid))` and trigger a PagerDuty alert whenever `age(relfrozenxid) > 150,000,000`.

## Long-Running Transactions and Lock Safety
An `idle in transaction` session holding an open snapshot prevents `VACUUM` from reclaiming any dead tuples created after that snapshot started. Enforce `idle_in_transaction_session_timeout = '5min'`. Never run `VACUUM FULL` during peak traffic because it acquires an `ACCESS EXCLUSIVE` lock and rewrites the entire table; use `pg_repack` for online bloat removal.
