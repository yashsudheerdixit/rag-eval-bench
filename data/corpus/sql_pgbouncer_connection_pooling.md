# PgBouncer Connection Pooling and Exhaustion Mitigation

## Why Direct Database Connections Fail at Scale
Each PostgreSQL backend process consumes roughly `5–10 MB` of RAM plus OS scheduling overhead and snapshot contention in `ProcArray`. Allowing microservices to open thousands of direct connections degrades throughput dramatically above `300–500` active backends.

## Pooling Modes: Transaction vs. Session
- **Transaction Pooling (`pool_mode = transaction`):** Recommended default for stateless web/API services. A server connection is assigned to a client only for the duration of one SQL transaction and returned to the pool immediately upon `COMMIT` or `ROLLBACK`.
- **Session Pooling (`pool_mode = session`):** Server connection remains bound until the client disconnects. Required only for legacy tools relying on session-scoped `LISTEN/NOTIFY`, `TEMP TABLE`, or advisory session locks.
- **Prepared Statement Gotcha:** Older PgBouncer versions reject protocol-level prepared statements in transaction mode unless clients disable them (`prepareThreshold=0` in JDBC, `statement_cache_size=0` in asyncpg) or PgBouncer >= 1.21 is configured with `max_prepared_statements = 100`.

## Production Pool Sizing Parameters
Standard `pgbouncer.ini` baselines for a 16-vCPU primary database:
- `max_client_conn = 2000` (accepts high microservice fan-out cleanly)
- `default_pool_size = 40` per `(database, user)` pair
- `reserve_pool_size = 10` with `reserve_pool_timeout = 3` (emergency burst buffer)
- `server_idle_timeout = 600` (10 minutes)
- `client_wait_timeout` / `query_wait_timeout = 15` seconds

## Diagnosing `ERR_POOL_EXHAUSTED_53300`
When application logs emit `ERR_POOL_EXHAUSTED_53300` (or PostgreSQL `SQLSTATE 53300: sorry, too many clients already`), check `SHOW POOLS;` in the PgBouncer admin console (`pgbouncer` virtual DB):
1. High `cl_waiting` with `sv_active == default_pool_size` indicates slow queries holding transactions open too long.
2. Verify no application container is bypassing PgBouncer port `6432` to connect directly to Postgres port `5432`.
3. Terminate stuck `idle in transaction` queries before temporarily raising `default_pool_size`.
