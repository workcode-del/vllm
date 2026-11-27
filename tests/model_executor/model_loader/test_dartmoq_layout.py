import pytest
import torch
from transformers import Qwen3_5MoeTextConfig

from vllm.model_executor.layers.dartmoq.wxa16 import slice_pool, validate_layer


@pytest.mark.parametrize("bits", [1, 2, 4, 8])
def test_second_rank_slices_packed_columns_and_rebases_qr_seed(bits):
    group = 8
    total = 4 * group
    width = total * bits // 8
    indices = torch.arange(2 * width, dtype=torch.uint8).reshape(2, width)
    norms = torch.arange(8).reshape(2, 4)
    down = dict(indices_packed=indices, norms=norms, shape=(2, total),
                group_size=group, bit_width=bits, seed=1000)
    rows = torch.arange(total * 2).reshape(-1, 1)
    gate = dict(indices_packed=rows, norms=rows, shape=(2 * total, 2), seed=40)
    local_gate, local_down = slice_pool({"gate_up": gate, "down": down}, 16, 32)
    assert local_gate["seed"] == 40
    assert local_down["seed"] == 1016
    assert down["seed"] == 1000
    assert torch.equal(local_gate["indices_packed"], rows[32:])
    assert torch.equal(local_down["indices_packed"], indices[:, width // 2 :])
    assert torch.equal(local_down["norms"], norms[:, 2:])


def test_bit_width_buckets_keep_non_contiguous_expert_slices():
    from vllm.model_executor.layers.dartmoq.bit_dispatch import pools_by_width

    assert pools_by_width({"2": [0, 128, 128, 512, 640], "4": [0, 0, 256]}) == [
        ("2", [(0, 0, 128), (3, 512, 640)]),
        ("2", [(2, 128, 512)]),
        ("4", [(1, 0, 256)]),
    ]


def test_reject_cut_through_rotation_group():
    config = Qwen3_5MoeTextConfig(hidden_size=128, num_experts=2,
                                  moe_intermediate_size=128, num_experts_per_tok=1)
    spec = dict(bit_width=4, group_size=64, seed=7, rotation="qr")
    meta = dict(type="wxa16_moe", top_k=1, num_experts=2, hidden_size=128,
                intermediate_size=128, expert_offsets={"4": [0, 128, 256]},
                bits={"4": {"gate_up": dict(spec, shape=[512, 128]),
                            "down": dict(spec, shape=[128, 256])}})
    validate_layer(meta, config)
    meta["expert_offsets"]["4"][1] += 1
    with pytest.raises(ValueError, match="alignment"):
        validate_layer(meta, config)


@pytest.mark.parametrize("tp_size", [1, pytest.param(2, marks=pytest.mark.distributed)])
def test_packed_and_native_generation(
    tmp_path, vllm_runner, monkeypatch, tp_size, enable_pickle
):
    import json

    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeForCausalLM

    from vllm import SamplingParams
    from vllm.platforms import current_platform

    if not current_platform.is_cuda() or torch.cuda.device_count() < tp_size:
        pytest.skip(f"This test requires {tp_size} NVIDIA CUDA device(s)")
    monkeypatch.setenv("DARTMOQ_TRITON_SHIM", "0")
    from turboquant_utils.quantize import turboquant_quantize_packed_full

    config = Qwen3_5MoeTextConfig(
        vocab_size=256, hidden_size=256, num_attention_heads=4,
        num_key_value_heads=2, head_dim=64, num_hidden_layers=1,
        moe_intermediate_size=512, shared_expert_intermediate_size=256,
        num_experts=4, num_experts_per_tok=2, layer_types=["full_attention"],
        linear_key_head_dim=64, linear_value_head_dim=64,
        linear_num_key_heads=4, linear_num_value_heads=4,
        tie_word_embeddings=False, architectures=["Qwen3_5MoeForCausalLM"],
    )
    config.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        state = Qwen3_5MoeForCausalLM(config).to(torch.bfloat16).state_dict()
    path = "model.layers.0.mlp"
    gate_up = state.pop(f"{path}.experts.gate_up_proj")
    down = state.pop(f"{path}.experts.down_proj")
    info = dict(type="wxa16_moe", num_experts=4, top_k=2, hidden_size=256,
                intermediate_size=512, bits={}, expert_offsets={})
    for bit, slices in (
        (2, [(0, 128), (0, 256), (0, 384), (0, 0)]),
        (4, [(128, 512), (256, 512), (384, 512), (0, 0)]),
        (8, [(0, 0), (0, 0), (0, 0), (0, 512)]),
    ):
        key = str(bit)
        offsets = [0]
        fused, columns = [], []
        for expert, (start, end) in enumerate(slices):
            offsets.append(offsets[-1] + end - start)
            if start != end:
                gate, up = gate_up[expert].chunk(2, dim=0)
                fused.extend((gate[start:end], up[start:end]))
                columns.append(down[expert, :, start:end])
        info["expert_offsets"][key] = offsets
        info["bits"][key] = {}
        for name, matrix in (
            ("gate_up", torch.cat(fused)),
            ("down", torch.cat(columns, dim=1)),
        ):
            pack = turboquant_quantize_packed_full(matrix, bit_width=bit,
                                                  group_size=128, seed=42 + bit)
            info["bits"][key][name] = {
                field: value for field, value in pack.items()
                if not isinstance(value, torch.Tensor)
            }
            for field in ("indices_packed", "codebook", "norms"):
                state[f"{path}.bit_weights.{key}.{name}_{field}"] = pack[field]
            state[f"qmeta/{path}/bits/{key}/{name}/seed"] = torch.tensor(pack["seed"])
    modules = {}
    for name, bit in (("mlp.shared_expert.down_proj", 8), ("self_attn.q_proj", 4),
                      ("self_attn.k_proj", 4), ("self_attn.v_proj", 4)):
        source_path = f"model.layers.0.{name}"
        matrix = state.pop(f"{source_path}.weight")
        pack = turboquant_quantize_packed_full(matrix, bit_width=bit, group_size=128, seed=7)
        linear = dict(type="wxa16_linear", out_features=matrix.shape[0],
                      in_features=matrix.shape[1], has_bias=False, seed=7,
                      group_size=128, bit_width=bit, rotation="qr",
                      orig_dtype="torch.bfloat16")
        for field in ("indices_packed", "norms", "codebook"):
            source = "packed_indices" if field == "indices_packed" else field
            state[f"{source_path}.{source}"] = pack[field]
            linear[f"{field}_shape"] = list(pack[field].shape)
        state[f"qmeta/{source_path}/seed"] = torch.tensor(7)
        modules[source_path] = linear
    metadata = {"layers": {path: info}, "modules": modules}
    (tmp_path / "meta.json").write_text(json.dumps(metadata))
    save_file(state, tmp_path / "model.safetensors")
    prompts = [{"prompt_token_ids": [11, 31, 51]}, {"prompt_token_ids": [71, 91]}]
    sampling = SamplingParams(temperature=0, max_tokens=3, logprobs=-1,
                              ignore_eos=True, detokenize=False)
    scores = []
    for load_format, extra, graph in (
        ("dartmoq_dense", {}, False),
        ("dartmoq", {"dartmoq_dispatch": "auto"}, False),
        ("dartmoq", {"dartmoq_moe_mode": "wxa8", "dartmoq_dispatch": "host"}, False),
        ("dartmoq", {"dartmoq_moe_mode": "wxa8", "dartmoq_dispatch": "auto"}, False),
        ("dartmoq", {"dartmoq_moe_mode": "wxa8", "dartmoq_dispatch": "auto"}, True),
        ("dartmoq", {"dartmoq_linear_mode": "dense"}, False),
    ):
        compilation = {
            "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2],
        } if graph else None
        with vllm_runner(str(tmp_path), load_format=load_format, dtype="bfloat16",
                         skip_tokenizer_init=True, enforce_eager=not graph,
                         compilation_config=compilation, max_num_seqs=2,
                         tensor_parallel_size=tp_size,
                         additional_config=extra,
                         max_model_len=64, max_logprobs=256) as runner:
            expect_packed = (
                load_format == "dartmoq" and extra.get("dartmoq_linear_mode") != "dense"
            )
            actual = runner.llm.collective_rpc(_worker_packed_linears)
            assert [tuple(pair) for pair in actual] == [(expect_packed, expect_packed)] * tp_size
            outputs = runner.llm.generate(prompts, sampling)
            if graph:
                assert all(runner.llm.collective_rpc(_worker_has_captured_graphs))
            assert all(len(result.outputs[0].token_ids) == 3 for result in outputs)
            scores.append(torch.tensor([
                [[step[token].logprob for token in range(256)]
                 for step in result.outputs[0].logprobs]
                for result in outputs
            ]))
    torch.testing.assert_close(scores[0][:, 0], scores[1][:, 0], atol=0.02, rtol=0)
    torch.testing.assert_close(scores[2][:, 0], scores[3][:, 0], atol=0.02, rtol=0)
    torch.testing.assert_close(scores[3], scores[4], atol=0.02, rtol=0)
    torch.testing.assert_close(scores[1][:, 0], scores[5][:, 0], atol=0.02, rtol=0)


def _worker_has_captured_graphs(worker):
    from vllm.compilation.counter import compilation_counter

    return compilation_counter.num_cudagraph_captured > 0


def _worker_packed_linears(worker):
    from vllm.model_executor.layers.dartmoq.linear import PackedLinearMethod

    layer = worker.get_model().model.layers[0]
    flags = []
    for proj in (layer.mlp.shared_expert.down_proj, layer.self_attn.qkv_proj):
        packed = isinstance(proj.quant_method, PackedLinearMethod)
        if packed:
            assert proj.dartmoq_single_gemm and not hasattr(proj, "weight")
        flags.append(packed)
    return tuple(flags)


@pytest.mark.parametrize(
    "target,parts,widths,replicas,expected",
    [
        ("self_attn.qkv_proj", [("q_proj", 128), ("k_proj", 32), ("v_proj", 32)],
         [32, 16, 16], 2, [((96, 32),), ((16, 16),), ((16, 16),)]),
        ("linear_attn.in_proj_qkvz", [("in_proj_qkv", 256), ("in_proj_z", 128)],
         [16, 16, 32, 32], 1, [((48, 16), (112, 16), (224, 32)), ((96, 32),)]),
    ],
)
def test_packed_merged_column_shards(target, parts, widths, replicas, expected):
    from types import SimpleNamespace

    from vllm.model_executor.layers.dartmoq.linear import (
        packed_linear_checkpoint,
        packed_linear_method,
    )

    base = "model.layers.0."
    layer = SimpleNamespace(prefix=base + target, tp_rank=3, tp_size=4,
                            input_size=128, output_partition_sizes=widths,
                            num_kv_head_replicas=replicas)
    parent = "model.language_model.layers.0." + target.split(".")[0]
    modules = {
        f"{parent}.{name}": dict(in_features=128, out_features=rows, bit_width=4,
                                 group_size=64, rotation="qr")
        for name, rows in parts
    }
    with packed_linear_checkpoint(modules, "wxa16", ""):
        assert [s.rows for s in packed_linear_method(layer).shards] == expected
    modules.popitem()
    with packed_linear_checkpoint(modules, "wxa16", ""):
        assert packed_linear_method(layer) is None


@pytest.mark.parametrize(
    "bits,requested,uniform,actual",
    [(1, "wxa16", False, "wxa16"), (4, "wxa8", False, "wxa16"),
     (8, "wxa8", False, "wxa16"), (8, "wxa8", True, "wxa8"),
     (8, "wxfp8", False, "wxfp8")],
)
def test_packed_projection_graph_and_rank_slice(bits, requested, uniform, actual):
    from vllm.platforms import current_platform

    if not current_platform.is_cuda() or (
        requested == "wxfp8" and not current_platform.has_device_capability(89)
    ):
        pytest.skip("Requires a compatible NVIDIA GPU")
    from turboquant_utils.quantize import turboquant_quantize_packed_full

    from vllm.model_executor.layers.dartmoq.linear import PackedProjection, ProjectionShard
    from vllm.model_executor.model_loader.dartmoq_loader import dequantize

    generator = torch.Generator().manual_seed(72)
    weight = torch.randn(64, 128, generator=generator) / 128**0.5
    pack = turboquant_quantize_packed_full(
        weight.half(), bit_width=bits, group_size=64, seed=13, uniform_codebook=uniform,
    )
    # Rank 1 owns the second QR group. Also exercise a non-contiguous row selection.
    part = PackedProjection(ProjectionShard("test", ((5, 16), (40, 8)), 64, 64),
                            requested).cuda()
    assert part.load_pack(pack) == actual
    dense = dequantize(pack).cuda().float()
    reference = torch.cat((dense[5:21, 64:], dense[40:48, 64:]))
    x = torch.randn(3, 64, generator=generator).cuda().half()
    part(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = part(x)
    for _ in range(2):
        x.copy_(torch.randn(x.shape, generator=generator))
        graph.replay()
        torch.testing.assert_close(output, part(x), rtol=0, atol=0)
        # Measure relative RMS error across outputs, including small dot products.
        expected = x.float() @ reference.T
        error = (output.float() - expected).norm() / expected.norm()
        assert error.item() < {"wxa16": .005, "wxa8": .025, "wxfp8": .1}[actual]


@pytest.mark.parametrize("capture", [False, True], ids=["eager", "replay"])
def test_device_bit_dispatch_reuses_buffers_without_stale_remote_routes(capture):
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        pytest.skip("DartMoQ bit dispatch requires NVIDIA CUDA")
    from vllm.model_executor.layers.dartmoq.bit_dispatch import _dispatch_pool

    lut = torch.tensor([-1, 0, -1, 1, 2], device="cuda", dtype=torch.int32)
    gate = torch.full((3, 4), 99, device="cuda", dtype=torch.int32)
    down = gate.clone()
    tokens = torch.empty(6, device="cuda", dtype=torch.long)
    slots = torch.empty_like(tokens)
    weights = torch.empty_like(tokens, dtype=torch.float16)
    mask = torch.empty_like(tokens, dtype=torch.bool)
    def launch(ids, src):
        _dispatch_pool[(1,)](
            ids, src, lut, gate, down, tokens, weights, slots, mask,
            ids.numel(), 2, 6, 3, 8, 4,
        )

    graphs = {}
    for iteration, routes in enumerate(([[3, 0], [4, 1], [3, 1]], [[2, 0]], [[1, 4]])):
        ids = torch.tensor(routes, device="cuda")
        src = torch.arange(1, ids.numel() + 1, device="cuda", dtype=torch.float16)
        src += iteration
        if capture:
            if ids.numel() not in graphs:
                static_ids, static_weights = ids.clone(), src.clone()
                launch(static_ids, static_weights)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    launch(static_ids, static_weights)
                graphs[ids.numel()] = (graph, static_ids, static_weights)
            graph, static_ids, static_weights = graphs[ids.numel()]
            static_ids.copy_(ids)
            static_weights.copy_(src)
            graph.replay()
        else:
            launch(ids, src)
        expected = []
        for slot, expert in enumerate((1, 3, 4)):
            first = len(expected)
            for token, pair in enumerate(routes):
                if expert in pair:
                    weight = 2 * token + pair.index(expert) + 1 + iteration
                    expected.append((token, slot, weight))
            info = [first, len(expected) - first, 99, 99]
            assert gate[slot].tolist() == down[slot].tolist() == info
        assert mask.tolist() == [True] * len(expected) + [False] * (6 - len(expected))
        actual = list(zip(tokens.tolist(), slots.tolist(), weights.tolist()))
        assert actual == expected + [(0, 0, 0)] * (6 - len(expected))
