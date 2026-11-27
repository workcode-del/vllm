# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DartMoQ kernel switch and adapters vs vLLM's native FLA kernels."""

import pytest
import torch
import torch.nn.functional as F

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.dartmoq import registry
from vllm.platforms import current_platform


def _cfg(value):
    return VllmConfig(additional_config={"dartmoq_kernels": value})


def test_switch_defaults_to_vllm_native(monkeypatch):
    monkeypatch.delenv(registry.ENV_KERNELS, raising=False)
    assert registry.enabled_dartmoq_kernels(VllmConfig()) == frozenset()
    assert not registry.dartmoq_kernel_enabled("gdn_prefill", _cfg("none"))


@pytest.mark.parametrize(
    "value, expected",
    [
        ("all", {"gdn_prefill", "gated_norm", "rms_norm"}),
        ("gdn_prefill", {"gdn_prefill"}),
        (" Gated_Norm , gdn_prefill ", {"gdn_prefill", "gated_norm"}),
        (["gated_norm"], {"gated_norm"}),
        ("", set()),
    ],
)
def test_switch_parsing(value, expected):
    assert registry.enabled_dartmoq_kernels(_cfg(value)) == expected


@pytest.mark.parametrize("value", ["gdn_prefil", "all,gdn_prefil"])
def test_switch_rejects_unknown_kernel(value):
    with pytest.raises(ValueError, match="Unknown DartMoQ kernel"):
        registry.enabled_dartmoq_kernels(_cfg(value))


def test_switch_env_fallback_and_config_priority(monkeypatch):
    monkeypatch.setenv(registry.ENV_KERNELS, "gated_norm")
    no_cfg = VllmConfig()
    assert registry.enabled_dartmoq_kernels(no_cfg) == {"gated_norm"}
    # an explicit config entry wins over the environment
    assert registry.enabled_dartmoq_kernels(_cfg("gdn_prefill")) == {"gdn_prefill"}
    assert not registry.enabled_dartmoq_kernels(_cfg("none"))


def test_env_selection_changes_compilation_hash(monkeypatch):
    config = VllmConfig()
    explicit = _cfg("none")
    monkeypatch.delenv(registry.ENV_KERNELS, raising=False)
    native_hash = config.compute_hash()
    explicit_hash = explicit.compute_hash()
    monkeypatch.setenv(registry.ENV_KERNELS, "rms_norm")
    assert config.compute_hash() != native_hash
    assert explicit.compute_hash() == explicit_hash


requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="DartMoQ kernels are CUDA/Triton only"
)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def _make_inputs(seq_lens, num_k_heads, num_v_heads, head_dim, device):
    num_tokens = sum(seq_lens)
    q = F.normalize(
        torch.randn(1, num_tokens, num_k_heads, head_dim, device=device), dim=-1
    ).bfloat16()
    k = F.normalize(
        torch.randn(1, num_tokens, num_k_heads, head_dim, device=device), dim=-1
    ).bfloat16()
    v = torch.randn(1, num_tokens, num_v_heads, head_dim, device=device).bfloat16()
    g = F.logsigmoid(torch.randn(1, num_tokens, num_v_heads, device=device))
    beta = torch.sigmoid(
        torch.randn(1, num_tokens, num_v_heads, device=device)
    ).bfloat16()
    bounds = (0, *torch.tensor(seq_lens).cumsum(0).tolist())
    return q, k, v, g, beta, bounds


@requires_cuda
@pytest.mark.parametrize("seq_lens", [[200], [64, 1, 130], [300, 50, 7]])
@pytest.mark.parametrize("num_k_heads, num_v_heads", [(2, 2), (2, 4)])
def test_gdn_prefill_matches_fla_varlen(seq_lens, num_k_heads, num_v_heads):
    from vllm.model_executor.layers.dartmoq.gdn_prefill import (
        dartmoq_chunk_gated_delta_rule,
    )
    from vllm.third_party.flash_linear_attention.ops import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
    )

    torch.manual_seed(0)
    device, head_dim = "cuda", 128
    q, k, v, g, beta, bounds = _make_inputs(
        seq_lens, num_k_heads, num_v_heads, head_dim, device
    )
    cu = torch.tensor(bounds, device=device, dtype=torch.int32)
    # vLLM state layout [N, H, V, K]
    state = 0.1 * torch.randn(
        len(seq_lens), num_v_heads, head_dim, head_dim, device=device
    )

    kwargs = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=state.clone(),
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=False,
    )
    ref_o, ref_state = fla_chunk_gated_delta_rule(**kwargs)
    kwargs["initial_state"] = state.clone()
    kwargs["cu_seqlens"] = bounds
    out_o, out_state = dartmoq_chunk_gated_delta_rule(**kwargs)

    assert out_o.shape == ref_o.shape
    assert out_state.shape == ref_state.shape
    assert _rel_err(out_o, ref_o) < 3e-2
    assert _rel_err(out_state, ref_state) < 3e-2


@requires_cuda
def test_gdn_prefill_state_carries_across_chunked_prefill():
    """Prefilling in two pieces with the carried state equals one pass.

    This pins the [N, H, V, K] <-> [B, H, K, V] state layout conversion.
    """
    from vllm.model_executor.layers.dartmoq.gdn_prefill import (
        dartmoq_chunk_gated_delta_rule,
    )

    torch.manual_seed(1)
    device, head_dim, h = "cuda", 128, 2
    total, split = 192, 64
    q, k, v, g, beta, _ = _make_inputs([total], h, h, head_dim, device)
    zero = torch.zeros(1, h, head_dim, head_dim, device=device)

    def run(sl, state):
        return dartmoq_chunk_gated_delta_rule(
            q=q[:, sl],
            k=k[:, sl],
            v=v[:, sl],
            g=g[:, sl],
            beta=beta[:, sl],
            initial_state=state,
            output_final_state=True,
            cu_seqlens=(0, sl.stop - sl.start),
        )

    full_o, full_state = run(slice(0, total), zero)
    o1, s1 = run(slice(0, split), zero)
    o2, s2 = run(slice(split, total), s1)

    assert _rel_err(torch.cat([o1, o2], dim=1), full_o) < 3e-2
    assert _rel_err(s2, full_state) < 3e-2


@requires_cuda
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_gated_norm_matches_native(weight_dtype):
    from vllm.model_executor.layers.layernorm import RMSNormGated

    torch.manual_seed(2)
    tokens, heads, head_dim = 37, 8, 128
    x = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    gate_width = heads * head_dim
    projection = torch.randn(
        tokens, gate_width * 3, device="cuda", dtype=torch.bfloat16
    )
    z = projection.split([2 * gate_width, gate_width], dim=-1)[1].view_as(x)
    assert not z.is_contiguous()
    weight = torch.randn(head_dim, device="cuda", dtype=weight_dtype)

    with set_current_vllm_config(_cfg("gated_norm")):
        norm = RMSNormGated(
            head_dim,
            eps=1e-6,
            group_size=None,
            norm_before_gate=True,
            activation="silu",
            device="cuda",
            dtype=weight_dtype,
        )
    norm.weight.data.copy_(weight)

    ref = norm.forward_native(x, z)
    out = torch.compile(norm, backend="eager", fullgraph=True)(x, z)

    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert _rel_err(out, ref) < 3e-2


@requires_cuda
def test_rms_norm_matches_native_on_strided_qk():
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    torch.manual_seed(3)
    head_dim = 256
    packed = torch.randn(11, 4 * head_dim, device="cuda", dtype=torch.bfloat16)
    query = packed[:, : 2 * head_dim].view(-1, 2, head_dim)
    with set_current_vllm_config(_cfg("rms_norm")):
        norm = GemmaRMSNorm(head_dim, use_dartmoq=True).to("cuda")
    norm.weight.data.normal_(std=0.1)

    ref = norm.forward_native(query)
    out = norm(query)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    assert _rel_err(out, ref) < 1e-2
