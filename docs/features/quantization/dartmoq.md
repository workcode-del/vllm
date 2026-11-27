# DartMoQ Qwen3.5-MoE (experimental)

Use the **local checkpoint produced by DartMoQ's `save_quantized_model`**:
`meta.json`, `model.safetensors`, base HF config and tokenizer. Calibration,
bit allocation, rotation and packing are offline operations in DartMoQ; do not
pass `--quantization fp8` or `gptq` to relabel official weights. Install this
vLLM fork and the DartMoQ inference dependencies in the same Linux environment.
Put the trusted DartMoQ **source** directory (not the checkpoint) on each
worker's `PYTHONPATH`.

```bash
export PYTHONPATH="/path/to/DartMoQ-Qwen3.5${PYTHONPATH:+:$PYTHONPATH}"
export DARTMOQ_TRITON_SHIM=0
vllm serve /models/dartmoq-checkpoint --load-format dartmoq --enforce-eager \
  --hf-overrides '{"architectures":["Qwen3_5MoeForCausalLM"]}' \
  --tensor-parallel-size 2 --additional-config '{"dartmoq_moe_mode":"wxa16"}'
```

| Path | Routed experts | Other WxA16 linears |
|---|---|---|
| `dartmoq` | Packed 1/2/4/8-bit indices, original codebooks, norms and QR seeds. Uses the project's group-first MoE dispatch and fused dequant/GEMM. `dartmoq_moe_mode` selects `wxa16` (default), `wxa8` or `wxfp8` (FP8 activation math, SM89+). | Online packed GEMM for eligible attention and shared-expert projections, with native vLLM TP. |
| `dartmoq_dense` | Expands one expert at a time on CPU and feeds vLLM's native MoE loader. Same quantized values, larger GPU footprint. Use as the reference for `wxa16`. | Dequantized at load time for native vLLM GEMM. |

### Non-routed linear GEMM

`dartmoq_linear_mode` defaults to `auto` and follows the routed expert mode.
It also accepts `dense`, `wxa16`, `wxa8` and `wxfp8`. The loader uses
checkpoint indices directly for full attention Q/K/V/O, GDN QKV/Z/B/A/out,
and quantized shared-expert gate/up/down and scalar gate projections.
Q/K/V and GDN outputs use each logical projection's local head slice. Row
parallel projections use the local input groups and their original QR seeds.
When the activation mode, rotation and codebook match, Q/K/V, QKV/Z, B/A
or gate/up share a single rotation and packed GEMM per vLLM linear layer.

Online GEMM requires QR, complete byte-aligned rotation groups per rank, and
all components of a merged vLLM projection in packed format. Other packed
projections use the load-time dense path. WxA8 requires 8-bit uniform
codebooks; WxFP8 accepts either 8-bit codebook. Both activation quantizers
use group sizes 32, 64 or 128 here. Other eligible weights use packed WxA16.
The worker log reports the actual number of checkpoint projections per mode.

To isolate linear GEMM throughput while keeping experts and TP fixed:

```bash
DARTMOQ_LINEAR_MODE=dense bash run.vllm.dartmoq.sh "$CKPT" wxa8 2
DARTMOQ_LINEAR_MODE=auto  bash run.vllm.dartmoq.sh "$CKPT" wxa8 2
```

In packed mode each TP rank owns a contiguous range of routed experts, not a
replica of the expert bank. Rank-local slices retain the original down-projection
QR coordinates. The router sees all experts. The worker adds its sharded shared
expert result and sums across ranks once. Attention, KV/Mamba state, request
scheduling and batching stay in vLLM. Group-first tensors reside on GPU; the
original packed layout is backed by CPU checkpoint storage. Account for CPU
RAM, rotation caches and any dense fallback projections when sizing a run.

Scope: text generation only, all decoder MoE layers in WxA16 checkpoint format,
QR expert pools with group-aligned expert boundaries. Not multimodal, WxFP4,
online quantization, LoRA, EPLB or expert/sequence/pipeline parallelism.
Packed experts default to `dartmoq_dispatch=auto`: small batches
use a device-side plan and the project's static pooled kernels.
Each bit pool maps global top-k IDs to its local expert slices, so remote
experts are ignored and an expert split across bits contributes to each pool.
The route counts, row offsets, token IDs and weights are generated on the GPU.
Persistent buffers and rotation banks are built during weight loading.
This path accepts at most `min(max_num_seqs, 64 // top_k)` tokens per step;
larger batches use the existing host path. On each rank, slices of the same bit
width but different intermediate sizes use separate static subpools. A single
complete rotation group is supported; expert boundaries must still be group
aligned. The scheduler and the TP sum are unchanged.

Set `DARTMOQ_DISPATCH=host` or `auto` when invoking the benchmark script to
compare dispatchers on the **same packed weights**. When calling vLLM directly
use `--additional-config '{"dartmoq_dispatch":"host","dartmoq_moe_mode":"wxa8"}'`.
The standalone project's `DARTMOQ_STATIC_DISPATCH` does not control vLLM.
Padding and launching tiles for empty experts can outweigh the savings; measure
generation throughput with identical concurrency and lengths.
Run `dartmoq_dense` with the same TP,
dtype, input lengths and `--enforce-eager` for a like-for-like comparison.

### Decode CUDA graphs

Graph replay is opt-in. Compare the same packed kernels and device dispatcher:

```bash
DARTMOQ_DISPATCH=auto DARTMOQ_CUDAGRAPH=0 BATCH_SIZE=8 sh run.vllm.dartmoq.sh "$CKPT" wxa8 2
DARTMOQ_DISPATCH=auto DARTMOQ_CUDAGRAPH=1 BATCH_SIZE=8 sh run.vllm.dartmoq.sh "$CKPT" wxa8 2
```

The latter replaces `--enforce-eager` with
`--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'`
and `--cudagraph-metrics` at batch size 8. Use the same flags with `vllm serve`.
vLLM warms up, captures, pads, and replays the whole eligible decode step on
each TP worker, including the expert computations and native TP sum. No
torch.compile or nested per-layer graphs. Prefill, mixed batches and decode
beyond the largest graph remain uncaptured. The graph pool needs extra VRAM.

`GRAPH_MAX_TOKENS` defaults to 8 (clamped to `BATCH_SIZE`). Lower it if
`top_k * GRAPH_MAX_TOKENS > 64`. Graph mode requires an eligible device plan
in every layer on every rank and disallows concurrent microbatches; use eager
if the checkpoint needs host dispatch. With a compatible attention backend,
look for full graph capture at startup and a **FULL** runtime mode with nonzero
count in the CUDA graph stats during generation. Startup configuration alone
does not confirm replay.

From the DartMoQ checkout, benchmark aggregate throughput (including input
and output tokens/s) using `sh run.vllm.dartmoq.sh CHECKPOINT wxa16 2` and
`sh run.vllm.dartmoq.sh CHECKPOINT dense 2`. The dense reference must fit on
the selected devices. For a smaller correctness check, run the following in
the vLLM checkout after setting `PYTHONPATH` as above:

```bash
uv run --no-sync pytest -q tests/model_executor/model_loader/test_dartmoq_layout.py
```

The test constructs a small Qwen3.5 checkpoint locally, quantizes expert pools
and a shared projection, and compares next-token log probabilities through two
real vLLM engines. The TP=2 case needs two CUDA devices. This is a correctness
check, not evidence of a throughput improvement on a production model.
