# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DartMoQ RMSNorm kernels as opaque vLLM custom ops.

Wrapping the project's Triton kernel in a registered custom op keeps it out of
torch.compile tracing and CUDA graph capture hazards, mirroring how vLLM wraps
its own ``fla_rms_norm_gated``. Semantics: ``rms_norm(x) * weight * silu(z)``
(norm before gate, no group norm); the project kernel rounds the normalized
value to the activation dtype before applying the weight, as the HF reference
does, so results can differ from vLLM's all-fp32 path by one low-precision ulp.
"""

import torch

from vllm.model_executor.layers.dartmoq.registry import load_project_module
from vllm.utils.torch_utils import direct_register_custom_op


def _dartmoq_rms_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_empty(x.shape)
    return load_project_module("gated_norm").rms_norm_gated(
        x.contiguous(), z.contiguous(), weight, eps
    )


def _dartmoq_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_empty(x.shape)
    return load_project_module("rms_norm").rms_norm(x.contiguous(), weight, eps)


def _dartmoq_rms_norm_fake(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return x.new_empty(x.shape)


def _dartmoq_rms_norm_gated_fake(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return x.new_empty(x.shape)


direct_register_custom_op(
    op_name="dartmoq_rms_norm_gated",
    op_func=_dartmoq_rms_norm_gated,
    fake_impl=_dartmoq_rms_norm_gated_fake,
)
direct_register_custom_op(
    op_name="dartmoq_rms_norm",
    op_func=_dartmoq_rms_norm,
    fake_impl=_dartmoq_rms_norm_fake,
)
