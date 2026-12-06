# Zero-Trust IAM and Least-Privilege Access Policy (SEC-POL-014)

## Scope and Core Mandate
Security Policy `SEC-POL-014` governs all human and workload identity access across production cloud accounts, Kubernetes clusters, and data warehouses. Ambient network trust is prohibited: every request must carry a cryptographically verified identity bound to least-privilege permissions.

## Workload Identity and Token Lifetimes
- Static long-lived IAM access keys (`AKIA...`) are strictly banned for workloads, CI/CD runners, and developer laptops.
- Workloads authenticate via short-lived **OIDC workload identity federation** tokens with a maximum lifetime (`TTL`) of `15 minutes`.
- CI pipelines (GitHub Actions) must exchange short-lived OIDC assertions scoped to specific repository + branch/environment claims.

## Prohibition of Wildcard Policies
Production IAM role policies MUST NOT contain wildcard actions (`"Action": "*"`) or wildcard resources (`"Resource": "*"`) except for read-only service-describe actions explicitly allowlisted by Security Architecture. Automated OPA/Conftest policy checks fail any Terraform plan introducing wildcard write or admin permissions.

## Access Certification and Break-Glass Elevation
1. **Quarterly Access Reviews:** Managers and service owners must certify all production role memberships every `90 days`; uncertified memberships are automatically revoked after a `7-day` grace period.
2. **Break-Glass Emergency Access:** No engineer holds standing production admin privileges. Emergency elevation requires a valid PagerDuty incident ID, **dual-party peer approval**, hardware **FIDO2/WebAuthn** step-up verification, and auto-expires after `2 hours` with full session recording.
