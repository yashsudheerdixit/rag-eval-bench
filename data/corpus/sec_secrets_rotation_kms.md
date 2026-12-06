# Secrets Management, KMS Encryption, and Key Rotation (SEC-POL-022)

## Envelope Encryption and KMS Standards
Per policy `SEC-POL-022`, all sensitive customer data at rest uses envelope encryption backed by hardware-backed Customer Managed Keys (CMKs) in Cloud KMS:
- Data Encryption Keys (DEKs) encrypt payloads using `AES-256-GCM` with unique 96-bit nonces.
- Key Encryption Keys (KEKs / CMKs) rotate automatically every `365 days` while retaining previous key versions for decrypting historical ciphertext.
- Destroying a KMS CMK requires a mandatory `30-day` safety window (`KMS_KEY_PENDING_DELETION`) and dual-custody sign-off from Security Engineering.

## Automated 30-Day Secret Rotation
Database credentials, webhook signing secrets, and third-party API tokens stored in Secrets Manager rotate automatically every `30 days` using a zero-downtime dual-version lifecycle:
1. Rotation Lambda generates a new credential version labeled `AWSPENDING` and verifies connectivity.
2. Once verified, it promotes the new secret to `AWSCURRENT` while keeping the prior secret valid under `AWSPREVIOUS` for a `48-hour` overlap window so active application pods reload gracefully without failed authentication.
3. After `48 hours`, `AWSPREVIOUS` is revoked.

## Secret Hygiene and Pre-Commit Controls
Plaintext secrets MUST NEVER be committed to Git, baked into Docker image layers, or stored in unencrypted `.env` files on shared build agents. All repositories enforce pre-commit and CI scanning (`gitleaks`); any leaked token detected in commit history triggers immediate revocation within `15 minutes` regardless of whether the repo is private.
