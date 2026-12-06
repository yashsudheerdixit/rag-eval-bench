# SOC 2 Immutable Audit Logging and SIEM Ingestion (SEC-POL-031)

## Tamper-Evident Log Retention
Policy `SEC-POL-031` mandates immutable audit logging for all authentication events, IAM role assumptions, database schema modifications, secret reads, and privileged admin actions:
- Audit logs ship asynchronously to a centralized, isolated security account bucket protected by **S3 Object Lock (WORM Compliance Mode)** so neither root users nor compromised application hosts can alter or delete historical logs.
- Retention: `365 days` in hot searchable SIEM storage, followed by `6 years` in immutable cold archive (`7 years` total retention).

## Mandatory Structured JSON Schema
Every audit event must emit valid JSON containing six non-null core fields:
- `actor_id` (verified user email or SPIFFE workload URI)
- `trace_id` (W3C Trace Context correlation ID)
- `source_ip` (client IP preserved via trusted proxy protocol)
- `action` (canonical verb, e.g., `kms:Decrypt`, `iam:AssumeRole`)
- `resource_arn` (fully qualified target resource identifier)
- `outcome` (`ALLOW` or `DENY` with reason code)

## PII Redaction and SIEM Alert Latency
Raw passwords, bearer tokens, credit card PANs, and SSNs must never appear in logs. Required quasi-identifiers (such as `customer_email` in debug traces) must be pseudonymized using `HMAC-SHA256` with a quarterly rotating salt.

Log pipelines must deliver high-severity security events (`IAM policy mutation`, `break-glass elevation`, `repeated MFA failures`) to the SIEM correlation engine within an ingestion SLA of `< 60 seconds`.
