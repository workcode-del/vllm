# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapters that let vLLM run the DartMoQ project's own kernels."""

from vllm.model_executor.layers.dartmoq.registry import (
    KNOWN_KERNELS,
    dartmoq_kernel_enabled,
    enabled_dartmoq_kernels,
    load_project_module,
)

__all__ = [
    "KNOWN_KERNELS",
    "dartmoq_kernel_enabled",
    "enabled_dartmoq_kernels",
    "load_project_module",
]
