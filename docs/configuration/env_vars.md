# Environment Variables

vLLM uses the following environment variables to configure the system:

!!! warning
    Please note that `VLLM_PORT` and `VLLM_HOST_IP` set the port and ip for vLLM's **internal usage**. It is not the port and ip for the API server. If you use `--host $VLLM_HOST_IP` and `--port $VLLM_PORT` to start the API server, it will not work.

    Most vLLM-specific environment variables are prefixed with `VLLM_` (a handful of standard names — for example `CUDA_VISIBLE_DEVICES`, `MAX_JOBS`, `S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`/`S3_ENDPOINT_URL`, `DO_NOT_TRACK`, `NO_COLOR` — are also read directly when set). **Special care should be taken for Kubernetes users**: please do not name the service as `vllm`, otherwise environment variables set by Kubernetes might conflict with vLLM's environment variables, because [Kubernetes sets environment variables for each service with the capitalized service name as the prefix](https://kubernetes.io/docs/concepts/services-networking/service/#environment-variables).

```python
--8<-- "vllm/envs.py:env-vars-definition"
```

## DartMoQ kernel selection (Qwen3.5 fork)

This fork can use DartMoQ activation-side CUDA kernels without changing official
Qwen3.5 FP8 or GPTQ-Int4 checkpoint loading. vLLM still owns quantized expert
GEMMs, tensor parallelism, continuous batching, and KV/GDN state allocation.

- `VLLM_DARTMOQ_KERNELS`: `none` (default), `all`, or a comma-separated subset of
  `gdn_prefill`, `gated_norm`, and `rms_norm`. An explicit `dartmoq_kernels` key
  in `--additional-config` overrides the environment.
- `DARTMOQ_HOME`: absolute project root containing `turboquant_utils/`. Omit it
  when vLLM's source package is inside the DartMoQ checkout. The source must be
  available at the resolved path on every worker.

```bash
vllm serve "$MODEL" --tensor-parallel-size 2 --enable-prefix-caching \
  --additional-config '{"dartmoq_kernels":"gdn_prefill,gated_norm,rms_norm"}'
```

`gdn_prefill` replaces only the chunked GDN prefill kernel. It uses batch metadata
from vLLM and stores the recurrent state back in the native cache layout. It
does not implement FlashInfer's intra-prefill checkpoints or replace GDN decode.
`gated_norm` uses the project norm instead of the fused GDN decode+norm path.
`rms_norm` uses the project standalone `(1 + weight)` norm, including Q/K norm
outside the native fused norm+RoPE path; fused residual-add+norm stays native.
The project's norm kernel falls back to its PyTorch formula for unsupported
sizes or dtypes. `all` selects a comparable implementation, not a faster one.

From the DartMoQ root, use `sh run.vllm.official.sh none both bench` and
`sh run.vllm.official.sh all both bench` for the native and DartMoQ offline
throughput runs. Each reports requests/s and input, output, and total tokens/s
over the same timed run, excluding warmup. Set `NUM_PROMPTS` (default 64),
`BATCH_SIZE` (maximum concurrent sequences, default 8), `INPUT_LEN` (128),
`OUTPUT_LEN` (1024), or `NUM_WARMUPS` (defaults to `BATCH_SIZE`). For an
input-heavy workload use `INPUT_LEN=2048 OUTPUT_LEN=1`; for output-heavy use
`INPUT_LEN=16 OUTPUT_LEN=1024`. These are not isolated kernel timings.
The launcher defaults to FP8 with TP=2 and GPTQ-Int4 with TP=1;
override `FP8`/`INT4` for checkpoint directories and `FP8_TP`/`INT4_TP` and
`FP8_DEVICES`/`INT4_DEVICES` for the GPU layout. Use `all fp8 serve` or
`all int4 serve` to start one server with chunked prefill and prefix caching.
