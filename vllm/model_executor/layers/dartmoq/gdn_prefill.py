# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DartMoQ ``fast_chunk_gated_delta_rule`` behind vLLM's GDN prefill interface.

The project kernel follows the HuggingFace convention (padded batch, state
``[B, H, K, V]``, equal q/k/v heads); vLLM's continuous batching hands over
one packed varlen sequence (``[1, T, H, D]`` + ``cu_seqlens``) with state
``[N, H, V, K]`` and fewer q/k heads than v heads under GQA. This adapter
bridges the two: it expands q/k heads, runs the project kernel once per
sequence with that sequence's initial state, and returns the final states
in vLLM's layout.
"""

from itertools import pairwise

import torch

from vllm.model_executor.layers.dartmoq.registry import load_project_module


def dartmoq_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: tuple[int, ...] | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    core_attn_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Adapt FLA-style inputs with host-side cumulative sequence boundaries.

    Args:
        q, k: ``[1, T, Hk, K]`` (or ``[B, T, Hk, K]`` without ``cu_seqlens``).
        v: ``[1, T, Hv, V]``; ``Hv`` must be a multiple of ``Hk``.
        g, beta: ``[1, T, Hv]``, ``g`` in log space.
        initial_state: ``[N, Hv, V, K]`` or None.
        output_final_state: Whether to return the recurrent state.
        cu_seqlens: Host-side cumulative sequence lengths for a packed batch.
        use_qk_l2norm_in_kernel: Whether to normalize Q/K inside the kernel.
        core_attn_out: Optional output buffer to update.
    Returns:
        ``(o [1, T, Hv, V], final_state [N, Hv, V, K] | None)``.
    """
    delta_rule = load_project_module("gdn_prefill")

    num_k_heads, num_v_heads = q.shape[2], v.shape[2]
    if num_v_heads != num_k_heads:
        assert num_v_heads % num_k_heads == 0, (num_v_heads, num_k_heads)
        rep = num_v_heads // num_k_heads
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    def run(qi, ki, vi, gi, bi, state):
        # [H, V, K] -> [H, K, V] contiguous, the layout the project kernel uses
        init = None if state is None else state.transpose(-1, -2).contiguous()
        o, final = delta_rule.fast_chunk_gated_delta_rule(
            qi,
            ki,
            vi,
            gi,
            bi,
            chunk_size=64,
            initial_state=init,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        return o, None if final is None else final.transpose(-1, -2)

    if cu_seqlens is None:
        out, final_state = run(q, k, v, g, beta, initial_state)
    else:
        assert q.shape[0] == 1, "varlen input must be packed into batch size 1"
        outs: list[torch.Tensor] = []
        finals: list[torch.Tensor] = []
        state_shape = (num_v_heads, v.shape[-1], k.shape[-1])
        for i, (start, end) in enumerate(pairwise(cu_seqlens)):
            state_i = None if initial_state is None else initial_state[i : i + 1]
            if end == start:
                if output_final_state:
                    finals.append(
                        state_i.float()
                        if state_i is not None
                        else v.new_zeros((1, *state_shape), dtype=torch.float32)
                    )
                continue
            o, final = run(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                g[:, start:end],
                beta[:, start:end],
                state_i,
            )
            outs.append(o)
            if final is not None:
                finals.append(final)
        out = torch.cat(outs, dim=1) if outs else v.new_empty(v.shape)
        final_state = None
        if output_final_state:
            final_state = (
                torch.cat(finals, dim=0)
                if finals
                else v.new_empty((0, *state_shape), dtype=torch.float32)
            )

    if core_attn_out is not None:
        core_attn_out.reshape(-1)[: out.numel()].copy_(out.reshape(-1))
    return out, final_state
