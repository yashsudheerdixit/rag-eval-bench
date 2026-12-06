# Cloud FinOps and Spot Instance Architecture

## Spot vs. On-Demand Capacity Split
Batch ETL workers, CI runners, and stateless inference workers run on Spot/Preemptible node pools to achieve `60%–75%` compute cost savings. However, every production deployment that uses Spot nodes MUST retain an On-Demand baseline floor of at least `25%` of minimum replica capacity so sudden cloud capacity reclamation never causes total service unavailability.

## Graceful Spot Interruption Handling
Cloud providers issue a `2-minute` (120-second) spot interruption notice via the instance metadata endpoint before terminating the VM.
1. The node termination daemon polls metadata every `5 seconds`.
2. Upon receiving a reclamation warning, it cordons the node (`kubectl cordon`), taints it against new scheduling, and sends `SIGTERM` to running pods.
3. Pods must finish in-flight requests or checkpoint batch state within `90 seconds` before `SIGKILL`.

## Cost Attribution and Idle Resource Reclamation
Per FinOps governance standard `FINOPS-TAG-009`, every cloud resource (compute, storage volume, load balancer, and managed database) must carry mandatory tags: `cost_center`, `environment`, `owner_team`, and `service_name`. Untagged resources in non-production accounts are flagged after `24 hours` and quarantined after `7 days`.

## GPU Scale-to-Zero Policy
Development and staging GPU inference pools must configure an idle timeout watcher that scales replica count to `0` after `15 minutes` of zero incoming requests (`rate(http_requests_total[15m]) == 0`), reducing off-hours GPU spend by over `70%`.
