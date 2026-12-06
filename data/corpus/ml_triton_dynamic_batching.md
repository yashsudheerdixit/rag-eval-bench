# Inference Serving with Triton Dynamic Batching and ONNX Runtime

## Dynamic Batching Configuration
For transformer encoders and tabular GBDT/MLP models served via NVIDIA Triton Inference Server, dynamic batching groups concurrent individual requests into vectorized mini-batches to maximize throughput without sacrificing tail latency:
- Set `preferred_batch_size: [8, 16, 32]` matching tensor core / SIMD alignment.
- Cap queue wait time at `max_queue_delay_microseconds: 4000` (`4ms`). Once either a preferred batch size fills or `4ms` elapses, the batch dispatches immediately.
- Configure `instance_group: [{ count: 2, kind: KIND_CPU }]` (or `KIND_GPU` in GPU pools) so one instance executes inference while the second prepares the next batch.

## CPU Threading and Memory Pinning
When running ONNX Runtime on CPU nodes (such as Kubernetes `c6i.2xlarge` pods), unconstrained OpenMP thread pools cause severe context-switching contention across concurrent model instances:
- Pin `intra_op_num_threads: 4` and `inter_op_num_threads: 1` per instance.
- Set `OMP_WAIT_POLICY=PASSIVE` and disable CPU dynamic frequency scaling where possible.

## Queue Backpressure and Warmup
If upstream burst traffic saturates the scheduler queue beyond `max_queue_size: 256` or requests wait longer than `queue_timeout_ms: 50`, Triton rejects excess requests fast with `ERR_TRITON_QUEUE_TIMEOUT_429` (mapped to HTTP `429`) so upstream API gateways can shed load or route to a fallback heuristic.

Always include a `model_warmup` block with `10` synthetic payloads per batch size so lazy JIT/allocator initialization finishes **before** the Kubernetes `/v2/health/ready` readiness probe turns green.
