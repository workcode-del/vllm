# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local online GEMM for Qwen3.5 DartMoQ checkpoint projections."""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn

from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.platforms import current_platform

# Each tuple lists the HF tensors in vLLM output order, with their logical
# column partitions. HF stores GDN Q/K/V in one matrix *before* TP slicing.
_PROJECTIONS = {
    "self_attn.qkv_proj": (("q_proj", 1), ("k_proj", 1), ("v_proj", 1)),
    "self_attn.o_proj": (("o_proj", 1),),
    "linear_attn.in_proj_qkvz": (("in_proj_qkv", 3), ("in_proj_z", 1)),
    "linear_attn.in_proj_ba": (("in_proj_b", 1), ("in_proj_a", 1)),
    "linear_attn.out_proj": (("out_proj", 1),),
    "shared_expert.gate_up_proj": (("gate_proj", 1), ("up_proj", 1)),
    "shared_expert.down_proj": (("down_proj", 1),),
    "mlp.shared_expert_gate": (("shared_expert_gate", 1),),
}
_checkpoint = ContextVar("dartmoq_linear_checkpoint", default=None)


@contextmanager
def packed_linear_checkpoint(modules, mode, prefix):
    if mode not in ("dense", "wxa16", "wxa8", "wxfp8"):
        raise ValueError(f"Unknown dartmoq_linear_mode: {mode!r}")
    if mode == "wxfp8" and not current_platform.has_device_capability(89):
        raise ValueError("WxFP8 linear GEMM requires SM89 or higher")
    by_prefix = {}
    for path, info in modules.items():
        name = path.replace("model.language_model.", "model.", 1)
        name = f"{prefix}.{name}" if prefix else name
        if name in by_prefix:
            raise ValueError(f"Duplicate DartMoQ projection: {name}")
        by_prefix[name] = (path, info)
    token = _checkpoint.set((by_prefix, mode))
    try:
        yield
    finally:
        _checkpoint.reset(token)


@dataclass(frozen=True)
class ProjectionShard:
    path: str
    rows: tuple[tuple[int, int], ...]
    input_start: int
    input_width: int


def packed_linear_method(layer):
    checkpoint = _checkpoint.get()
    if checkpoint is None:
        return None
    modules, mode = checkpoint
    parent, _, target = layer.prefix.rpartition(".")
    layout = _PROJECTIONS.get(f"{parent.rsplit('.', 1)[-1]}.{target}")
    if mode == "dense" or layout is None:
        return None
    widths = layer.output_partition_sizes
    if sum(count for _, count in layout) != len(widths):
        return None
    is_row = isinstance(layer, RowParallelLinear)
    split_output = not isinstance(layer, (RowParallelLinear, ReplicatedLinear))
    k = layer.input_size_per_partition if is_row else layer.input_size
    start = layer.tp_rank * k if is_row else 0
    shards = []
    index = 0
    for source, count in layout:
        entry = modules.get(f"{parent}.{source}")
        if entry is None:
            return None
        path, info = entry
        bits, group = info["bit_width"], info["group_size"]
        if (
            info["rotation"] != "qr"
            or bits not in (1, 2, 4, 8)
            or group <= 0
            or group % (8 // bits)
            or k % group
        ):
            return None
        offset = 0
        rows = []
        replicas = layer.num_kv_head_replicas if source in ("k_proj", "v_proj") else 1
        row_rank = layer.tp_rank // replicas if split_output else 0
        partitions = layer.tp_size // replicas if split_output else 1
        for width in widths[index : index + count]:
            rows.append((offset + row_rank * width, width))
            offset += width * partitions
        if (info["out_features"], info["in_features"]) != (offset, layer.input_size):
            raise ValueError(f"DartMoQ checkpoint dimensions disagree with {path}")
        shards.append(ProjectionShard(path, tuple(rows), start, k))
        index += count
    return PackedLinearMethod(shards, mode)


class PackedLinearMethod(LinearMethodBase):
    def __init__(self, shards, mode):
        self.shards = shards
        self.mode = mode

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        # Allocate on the worker's construction device. No dense placeholder.
        layer.dartmoq_parts = nn.ModuleList(
            PackedProjection(shard, self.mode) for shard in self.shards
        )

    def apply(self, layer, x, bias=None):
        if layer.dartmoq_single_gemm:
            y = layer.dartmoq_parts[0](x)
        else:
            y = torch.cat([part(x) for part in layer.dartmoq_parts], dim=-1)
        return y if bias is None else y + bias

    @staticmethod
    def finish_loading(layer):
        # The exporter normally uses the same seed and codebook for Q/K/V or
        # gate/up. Preserve the native merged GEMM in that case. Different
        # codebooks/seeds still work as independent packed GEMMs.
        first, *rest = layer.dartmoq_parts
        layer.dartmoq_single_gemm = all(p.gemm_key == first.gemm_key for p in rest)
        if rest and layer.dartmoq_single_gemm:
            for name in ("indices", "norms"):
                values = [getattr(p, name) for p in layer.dartmoq_parts]
                setattr(first, name, torch.cat(values, dim=1).contiguous())
                for part in rest:
                    # Keep the device anchor for subsequent checkpoint reloads.
                    setattr(part, name, getattr(part, name).new_empty(0))


class PackedProjection(nn.Module):
    def __init__(self, shard, mode):
        super().__init__()
        self.shard = shard
        self.requested_mode = mode
        self.register_buffer("indices", torch.empty(0, dtype=torch.uint8))
        for name in ("norms", "codebook", "rotation"):
            self.register_buffer(name, None)

    def load_pack(self, pack):
        from turboquant_utils.rotation import generate_batch_rotation_matrices
        from turboquant_utils.triton_kernels import convert_to_group_first

        shard = self.shard
        rows, cols = pack["shape"]
        gs, bits = pack["group_size"], pack["bit_width"]
        idx, norms, cb = pack["indices_packed"], pack["norms"], pack["codebook"]
        if norms.ndim == 1:
            norms = norms.unsqueeze(1)
        if (idx.dtype != torch.uint8 or idx.shape != (rows, cols * bits // 8)
                or norms.shape != (rows, cols // gs) or cb.shape != (1 << bits,)):
            raise ValueError(f"Invalid packed matrix layout for {shard.path}")
        first_group = shard.input_start // gs
        groups = shard.input_width // gs
        group_bytes = gs * bits // 8

        def select(matrix, per_group):
            cols = matrix.narrow(1, first_group * per_group, groups * per_group)
            parts = [cols.narrow(0, start, size) for start, size in shard.rows]
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        idx, norms = convert_to_group_first(
            select(idx, group_bytes), select(norms, 1), gs, bits
        )
        device = self.indices.device
        self.indices = idx.to(device).contiguous()
        self.norms = (norms.half() / math.sqrt(gs)).to(device).contiguous()
        self.bits, self.group_size, self.groups = bits, gs, groups
        self.rotation = generate_batch_rotation_matrices(
            gs, pack["seed"] + shard.input_start, groups, stride=gs,
            device=device, dtype=torch.float16,
        )
        self.mode = "wxa16"
        self.codebook = cb.to(device=device, dtype=torch.float16)
        # The project's fused activation quantizer uses one square QR tile.
        if bits == 8 and gs in (32, 64, 128):
            if self.requested_mode == "wxa8":
                from quantization.wxa8.linear import (
                    is_uniform_codebook,
                    uniform_codebook_step,
                )

                if is_uniform_codebook(cb):
                    self.mode = "wxa8"
                    self.scale = uniform_codebook_step(cb)
                    self.codebook = torch.empty_like(self.codebook, dtype=torch.int8)
            elif self.requested_mode == "wxfp8":
                from turboquant_utils.triton_kernels_fp8 import build_fp8_codebook

                self.mode = "wxfp8"
                lut, self.scale = build_fp8_codebook(cb)
                self.codebook = lut.to(device)
        self.gemm_key = (
            self.mode, bits, gs, groups, pack["seed"] + shard.input_start,
            cb.dtype, cb.contiguous().view(torch.uint8).numpy().tobytes(),
        )
        return self.mode

    def forward(self, x):
        from turboquant_utils.triton_kernels import _triton_fused_matmul_grouped_gf

        gs, groups = self.group_size, self.groups
        src = x.reshape(-1, gs * groups).to(torch.float16).contiguous()
        if src.size(0) == 0:
            return x.new_empty((*x.shape[:-1], self.indices.size(1)))
        if self.mode == "wxa16":
            tiles = src.view(-1, groups, gs).transpose(0, 1)
            rotated = torch.bmm(tiles, self.rotation.transpose(1, 2))
            out = _triton_fused_matmul_grouped_gf(
                rotated.transpose(0, 1).reshape_as(src).contiguous(),
                self.indices, self.codebook, self.norms, gs, groups, self.bits,
            )
        else:
            if self.mode == "wxa8":
                from turboquant_utils.triton_kernels_a8 import (
                    rotate_quantize_fused as rotate,
                    wxa8_matmul_grouped_gf as gemm,
                )
                options = {"identity_cb": True}
            else:
                from turboquant_utils.triton_kernels_fp8 import (
                    rotate_quantize_fused_fp8 as rotate,
                    wxfp8_matmul_grouped_gf as gemm,
                )
                options = {}
            quantized, scale = rotate(src, self.rotation, gs, groups, self.scale)
            out = gemm(quantized, scale, self.indices, self.codebook, self.norms,
                       gs, groups, self.bits, **options)
        return out.reshape(*x.shape[:-1], self.indices.size(1)).to(x.dtype)
