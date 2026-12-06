# Multi-Region Failover Architecture

## Overview
Production Tier-1 services run across two primary cloud regions (`us-east-1` primary, `us-west-2` standby) using an active-passive control plane and active-active stateless edge routing. Database writes are anchored to a single writer region at any instant to avoid distributed write conflicts.

## Recovery Objectives and Health Checks
- **Recovery Point Objective (RPO):** `<= 15 seconds` via asynchronous cross-region WAL shipping and object storage replication.
- **Recovery Time Objective (RTO):** `<= 120 seconds` from confirmed regional control-plane failure to promoted standby traffic acceptance.
- Edge DNS health checks probe `/healthz/deep` every `10 seconds` from three independent continents. Failover triggers only after `3` consecutive failures (`30 seconds` sustained outage) to prevent flapping during transient packet loss.

## Split-Brain Prevention and Fencing
Promoting a standby region while the old primary still accepts writes causes catastrophic divergence. Before promoting `us-west-2`:
1. The orchestration controller increments the distributed lease token `FENCE_EPOCH_V2` stored in the global consensus quorum.
2. Storage volumes and connection proxies reject any write request carrying a stale epoch header.
3. Edge gateways inject `X-Region-Failover-Mode: promoted-standby` so downstream microservices bypass stale local caches and re-establish connection pools.

## Post-Failover Verification
After promotion completes, operators must verify replication lag on new read replicas, confirm TLS certificate validity on regional ingress endpoints, and execute a synthetic canary write before clearing the incident page.
