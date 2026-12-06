# Read Replica Routing and Replication Lag Mitigation

## Streaming Replication and Lag Mechanics
PostgreSQL read replicas receive Write-Ahead Log (WAL) records asynchronously over TCP from the primary writer. Under heavy batch writes, bulk `ALTER`/`VACUUM`, or cross-AZ network jitter, replica apply delay (`pg_last_xact_replay_timestamp()`) falls behind the primary.

## Replica Conflict Cancellations (`SQLSTATE 40001`)
Long-running analytical `SELECT` queries on a read replica can conflict with incoming `VACUUM` WAL records from the primary that remove tuples still visible to the replica query.
- `max_standby_streaming_delay = 30s` (default) gives replica queries a 30-second grace window before PostgreSQL cancels the conflicting query with `SQLSTATE 40001: canceling statement due to conflict with recovery`.
- Enabling `hot_standby_feedback = on` tells the primary not to vacuum tuples needed by replica queries, eliminating query cancellations—at the cost of causing **table bloat on the primary** if an analyst leaves a replica query open for hours.

## Causal Read-Your-Own-Writes (LSN Pinning)
If a user updates their profile on the primary and immediately reloads the page from a lagging replica, they see stale data ("read-your-own-write violation").
1. After a mutating request commits on the primary, record `pg_current_wal_lsn()` in a short-lived session cookie or Redis key (`user_min_lsn`).
2. When routing subsequent reads for that user within `5 seconds`, compare `pg_last_wal_replay_lsn() >= user_min_lsn`. If the replica has not yet replayed that LSN, route the read to the primary.

## Automated Circuit Breaking on Lag SLA
Health-check probes measure `EXTRACT(EPOCH FROM (now() - pg_last_xact_replay_timestamp())) * 1000` (or byte lag `pg_wal_lsn_diff`). Any replica exceeding the `250ms` lag SLA threshold is temporarily drained from the read-pool rotation until lag drops below `100ms` for 3 consecutive checks.
