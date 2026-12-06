# Service Mesh mTLS and Traffic Resilience

## Zero-Trust East-West Encryption
All cluster-internal service-to-service traffic runs over Envoy sidecar proxies enforcing `PeerAuthentication` mode `STRICT`. Plaintext HTTP between pods is rejected at the sidecar listener.

Each workload receives an X.509 identity certificate encoding its SPIFFE URI:
`spiffe://prod.internal/ns/<namespace>/sa/<service_account>`

Workload certificates have a short `24-hour` TTL and rotate automatically every `12 hours` via the mesh control plane without dropping active TCP connections.

## Retry Policies and Retry Storms
Improper retries amplify outages into cascading retry storms. Sidecar `VirtualService` retry rules follow strict bounds:
- Only retry idempotent `GET` and `HEAD` requests (or `POST` explicitly carrying an `Idempotency-Key` header).
- Set `X-Envoy-Retry-On: 5xx,reset,connect-failure` with `attempts: 2` and `perTryTimeout: 1500ms`.
- Never enable retries across more than two consecutive service hops; enforce an aggregate request deadline via `x-request-deadline-ms`.

## Circuit Breaking and Outlier Detection
Configure Envoy `DestinationRule` connection pool and outlier thresholds per upstream service:
- `http1MaxPendingRequests: 64` and `maxRequestsPerConnection: 100` to fail fast with HTTP `503` rather than queuing unbounded memory.
- Outlier detection ejects unhealthy endpoints after `consecutive_5xx: 5` within a `10-second` interval for a `base_ejection_time: 30s`, capping `max_ejection_percent: 50%` so a bad deployment cannot eject the entire fleet simultaneously.
