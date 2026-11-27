"""Read DartMoQ bit pools without changing their codebooks or QR coordinates."""

import weakref

import torch
from torch import nn

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform


def validate_layer(meta, config):
    fields = ("num_experts", "hidden_size", "intermediate_size", "top_k")
    dimensions = tuple(meta[field] for field in fields)
    expected = (
        config.num_experts, config.hidden_size,
        config.moe_intermediate_size, config.num_experts_per_tok,
    )
    if meta["type"] != "wxa16_moe" or dimensions != expected:
        raise ValueError(f"DartMoQ MoE dimensions {dimensions} do not match {expected}")
    widths = [0] * meta["num_experts"]
    for key, projections in meta["bits"].items():
        offsets = meta["expert_offsets"][key]
        if len(offsets) != len(widths) + 1 or offsets != sorted(offsets) or offsets[0]:
            raise ValueError(f"Invalid DartMoQ expert offsets for {key} bits")
        for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
            widths[expert] += end - start
        hidden, total = meta["hidden_size"], offsets[-1]
        shapes = {"gate_up": [2 * total, hidden], "down": [hidden, total]}
        for name, shape in shapes.items():
            info = projections[name]
            bit, group = info["bit_width"], info["group_size"]
            if (
                bit not in (1, 2, 4, 8) or bit != int(key) or info["shape"] != shape
                or info["rotation"] != "qr" or not isinstance(info["seed"], int)
                or group <= 0 or group & (group - 1)
                or group % (8 // bit) or shape[1] % group
                or (name == "down" and any(offset % group for offset in offsets))
            ):
                raise ValueError(f"Unsupported {key}-bit {name} shape/QR/alignment")
    if any(width != meta["intermediate_size"] for width in widths):
        raise ValueError("DartMoQ bit pools do not cover each expert exactly")


def read_pool(reader, path, key, meta):
    pool = {}
    for name in ("gate_up", "down"):
        info = meta["bits"][key][name]
        rows, cols = info["shape"]
        groups = cols // info["group_size"]
        shapes = {"indices_packed": (rows, cols * int(key) // 8),
                  "norms": (rows, groups), "codebook": (1 << int(key),)}
        packed = dict(info)
        for field, shape in shapes.items():
            tensor = reader.get_tensor(f"{path}.bit_weights.{key}.{name}_{field}")
            if field == "norms" and tensor.ndim == 1:
                tensor = tensor.unsqueeze(1)
            dtype = torch.uint8 if field == "indices_packed" else torch.float16
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"Invalid {path} {key} {name} {field}: "
                    f"{tensor.shape}/{tensor.dtype}"
                )
            packed[field] = tensor
        pool[name] = packed
    return pool


def slice_pool(pool, start, end):
    gate, down = dict(pool["gate_up"]), dict(pool["down"])
    gate["shape"] = (2 * (end - start), gate["shape"][1])
    for field in ("indices_packed", "norms"):
        gate[field] = gate[field][2 * start : 2 * end]
    per_byte = 8 // down["bit_width"]
    group = down["group_size"]
    byte_slice = slice(start // per_byte, end // per_byte)
    down["indices_packed"] = down["indices_packed"][:, byte_slice]
    down["norms"] = down["norms"][:, start // group : end // group]
    down["shape"] = (down["shape"][0], end - start)
    down["seed"] += start
    return gate, down


class _Router(nn.Module):
    def __init__(self, gate, config):
        super().__init__()
        self.config = config
        self.gate_ref = weakref.ref(gate)

    @property
    def weight(self):
        return self.gate_ref().weight

    def forward(self, hidden):
        logits, _ = self.gate_ref()(hidden)
        scores = logits.float().softmax(-1)
        weights, indices = scores.topk(self.config.num_experts_per_tok)
        if getattr(self.config, "norm_topk_prob", True):
            weights = weights / weights.sum(-1, keepdim=True)
        return logits, weights.to(hidden.dtype), indices


class DartMoQRoutedExperts(nn.Module):
    def __init__(
        self, config, prefix, gate, tp_size, mode, dispatch, max_seqs, dtype,
        *, require_device_dispatch=False,
    ):
        super().__init__()
        if mode not in ("wxa16", "wxa8", "wxfp8"):
            raise ValueError(f"Unknown DartMoQ expert mode: {mode}")
        if mode == "wxfp8" and not current_platform.has_device_capability(89):
            raise ValueError("WxFP8 requires CUDA compute capability 8.9 or higher")
        self.mode = mode
        if dispatch not in ("auto", "host"):
            raise ValueError(f"Unknown dartmoq_dispatch {dispatch!r}; use auto or host")
        self.dispatch = dispatch
        self.require_device_dispatch = require_device_dispatch
        self.max_seqs = max_seqs
        self.act_dtype = dtype
        self.bit_dispatch = None
        self.layer_idx = extract_layer_index(prefix)
        self.router = _Router(gate, config)
        self.tp_size = tp_size
        self.block = None

    def load_pools(self, pools, meta):
        from quantization.wxa16.bit_partitioned_moe import (
            WxA16BitPartitionedGroupMoE,
            WxA16Weights,
        )

        count = meta["num_experts"]
        rank = get_tensor_model_parallel_rank()
        first, last = count * rank // self.tp_size, count * (rank + 1) // self.tp_size
        block = WxA16BitPartitionedGroupMoE(self.router, count, meta["hidden_size"],
                                            meta["intermediate_size"], meta["top_k"])
        device = self.router.weight.device
        for key, pool in pools.items():
            offsets = meta["expert_offsets"][key]
            start, end = offsets[first], offsets[last]
            if start == end:
                continue
            gate, down = slice_pool(pool, start, end)
            weights = WxA16Weights(int(key), meta["hidden_size"])
            weights.set_packed_data(gate, down)
            weights.to(device=device)
            weights._build_group_first(offload_original_to_cpu=False)
            for projection, original in (("gate_up", gate), ("down", down)):
                cached = getattr(weights, f"{projection}_packed")
                for field in ("indices_packed", "norms"):
                    setattr(weights, f"{projection}_{field}", original[field])
                    cached[field] = original[field]
            block.bit_weights[key] = weights
            local = [max(0, min(end, offset) - start) for offset in offsets]
            block._expert_offsets_cpu[key] = local
            block.expert_offsets[key] = torch.tensor(local, dtype=torch.long)
            block.inter_size_by_bit[int(key)] = end - start
            block.bit_list.append(int(key))
        block.enable_timing = False
        block.allow_project_static_dispatch = False
        block._gf_built = True
        if self.mode == "wxa8":
            from quantization.wxa8.bit_partitioned_moe import WxA8BitPartitionedGroupMoE

            block = WxA8BitPartitionedGroupMoE.from_wxa16(block)
        elif self.mode == "wxfp8":
            from quantization.wxfp8.bit_partitioned_moe import (
                WxFP8BitPartitionedGroupMoE,
            )

            block = WxFP8BitPartitionedGroupMoE.from_wxa16(block)
        if self.dispatch == "auto":
            from vllm.model_executor.layers.dartmoq.bit_dispatch import BitDispatch

            self.bit_dispatch = BitDispatch.build(
                block, self.max_seqs, device, self.act_dtype, self.layer_idx
            )
        if self.require_device_dispatch and self.bit_dispatch is None:
            raise ValueError(
                f"DartMoQ layer {self.layer_idx} TP rank {rank} has no static bit "
                "dispatch plan; cannot capture decode. Use --enforce-eager."
            )
        self.block = block

    def forward(self, hidden):
        if self.block is None:
            raise RuntimeError("DartMoQ routed weights have not been loaded")
        if self.bit_dispatch is not None and (
            0 < hidden.shape[0] * self.block.top_k <= self.bit_dispatch.capacity
        ):
            return self.bit_dispatch.forward(self.block, hidden)
        if self.require_device_dispatch and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DartMoQ host dispatch cannot run during CUDA capture")
        return self.block(hidden.unsqueeze(0)).squeeze(0)
