# API Rate Limiting and Edge WAF Policy (SEC-POL-040)

## Token Bucket Rate Limiting Tiers
Under Security Policy `SEC-POL-040`, edge API gateways enforce distributed Redis-backed Token Bucket rate limits before traffic reaches application pods:
- **Authenticated API Keys (Standard Tier):** `100 requests/second` sustained rate with a burst capacity of `200 requests`.
- **Unauthenticated Public IP Endpoints (`/login`, `/signup`, `/reset-password`):** `20 requests/second` per source IP with stricter per-account brute-force lockout after `10` failed attempts in `5 minutes`.

When a client exceeds its bucket, the gateway MUST return HTTP `429 Too Many Requests` along with standard headers:
- `Retry-After`: integer seconds until the next token refill
- `X-RateLimit-Limit` and `X-RateLimit-Remaining`

## Edge Web Application Firewall (WAF)
All public ingress traffic passes through the Edge WAF configured with **OWASP Core Rule Set (CRS) v4** in active `BLOCK` mode for SQL injection (`SQLi`), cross-site scripting (`XSS`), path traversal, and SSRF metadata-endpoint payloads (`169.254.169.254`).

## Bot Challenges and Signed Webhook Exemptions
Suspicious automated user-agents triggering anomaly score `>= 5` receive a managed JavaScript challenge rather than immediate IP bans to reduce false positives behind corporate NATs. However, partner webhook endpoints (`/webhooks/stripe`, `/webhooks/github`) that verify cryptographic `HMAC-SHA256` signatures in the `X-Signature-256` header are explicitly exempted from browser JS bot challenges so server-to-server deliveries never fail.
