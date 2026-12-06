# Kubernetes Workload Autoscaling and Node Provisioning

## Horizontal Pod Autoscaler (HPA v2)
Stateless microservices scale horizontally using Kubernetes `autoscaling/v2` based on CPU utilization (`targetAverageUtilization: 65%`) and custom Prometheus request-queue depth metrics.

To prevent rapid scale-down oscillation ("thrashing") during spiky traffic:
- Configure `behavior.scaleDown.stabilizationWindowSeconds: 300` (5-minute cooldown before removing pods).
- Limit scale-down velocity to `maxUnavailable: 10%` per minute.
- Scale-up uses `stabilizationWindowSeconds: 15` with a `100%` pod doubling allowance during flash spikes.

## Disruption Budgets and Placement
Every Tier-1 deployment MUST declare a `PodDisruptionBudget` (PDB) with `minAvailable: 2` (or `maxUnavailable: 1` for large fleets) so voluntary node drains never drop service capacity below safe redundancy. Use `topologySpreadConstraints` across `topology.kubernetes.io/zone` with `whenUnsatisfiable: DoNotSchedule` for critical workloads.

## Diagnosing CPU Throttling vs. OOMKills
- **CPU Throttling:** Caused by overly tight `resources.limits.cpu`. Symptoms include elevated tail latency (`p99`) while average CPU appears below `70%`. Remove hard CPU limits on latency-sensitive Go/Python APIs while keeping `requests.cpu` accurate for scheduler packing.
- **Memory OOMKill (Exit Code 137):** Triggered when container RSS + page cache exceeds `limits.memory`. Always set `requests.memory == limits.memory` (`Guaranteed` QoS class) for stateful JVM, Redis, and ML serving pods to prevent kernel cgroup eviction under node pressure.

## Karpenter Node Provisioning
Karpenter consolidates underutilized nodes after `30 seconds` of emptiness and enforces `ttlSecondsUntilExpired: 604800` (7 days) to cycle nodes onto patched base AMIs automatically.
