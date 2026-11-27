"""Load the local meta.json + model.safetensors emitted by DartMoQ."""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

from vllm.config import CompilationMode, CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.platforms import current_platform

logger = init_logger(__name__)


def dequantize(pack):
    from quantization.wxa16.linear import WxA16Linear

    rows, cols = pack["shape"]
    linear = WxA16Linear(
        cols, rows, pack["bit_width"], pack["group_size"], pack["indices_packed"],
        pack["codebook"], pack["norms"], pack["seed"], pack["rotation"],
        orig_dtype=getattr(torch, pack["orig_dtype"].removeprefix("torch.")),
    )
    return linear.dequantize()


def dense_experts(path, pools, meta):
    from vllm.model_executor.layers.dartmoq.wxa16 import slice_pool

    for expert in range(meta["num_experts"]):
        gates, ups, downs = [], [], []
        for key, pool in pools.items():
            start, end = meta["expert_offsets"][key][expert : expert + 2]
            if start != end:
                gate, down = slice_pool(pool, start, end)
                gate_weight, up_weight = dequantize(gate).chunk(2, dim=0)
                gates.append(gate_weight)
                ups.append(up_weight)
                downs.append(dequantize(down))
        prefix = f"{path}.experts.{expert}"
        yield f"{prefix}.gate_proj.weight", torch.cat(gates, dim=0)
        yield f"{prefix}.up_proj.weight", torch.cat(ups, dim=0)
        yield f"{prefix}.down_proj.weight", torch.cat(downs, dim=1)


class DartMoQLoader(DefaultModelLoader):
    def download_model(self, model_config):
        for name in ("meta.json", "model.safetensors"):
            if not (Path(model_config.model) / name).is_file():
                raise ValueError(f"Missing {name} in local DartMoQ checkpoint")

    def create_model(self, vllm_config, model_config, prefix=""):
        self.download_model(model_config)
        if model_config.architectures != ["Qwen3_5MoeForCausalLM"]:
            raise ValueError("Select Qwen3_5MoeForCausalLM with --hf-overrides")
        if model_config.quantization is not None:
            raise ValueError("DartMoQ expects WxA16, not an FP8/GPTQ config")
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1 or vllm_config.speculative_config:
            raise ValueError("DartMoQ does not support PP or speculative decoding")
        if self.load_config.load_format == "dartmoq" and (
            not current_platform.is_cuda()
            or model_config.dtype not in (torch.float16, torch.bfloat16)
            or parallel.enable_expert_parallel or parallel.enable_eplb
            or parallel.use_sequence_parallel_moe or parallel.data_parallel_size != 1
            or vllm_config.lora_config is not None
            or model_config.enable_sleep_mode
            or vllm_config.offload_config.uva.cpu_offload_gb
            or vllm_config.offload_config.prefetch.offload_group_size
            or vllm_config.aux_output_config.enable_return_routed_experts
        ):
            raise ValueError(
                "Packed DartMoQ requires CUDA FP16/BF16, TP only; "
                "no LoRA, sleep, offload or routed-expert tracing"
            )
        if self.load_config.load_format == "dartmoq" and not model_config.enforce_eager:
            compilation = vllm_config.compilation_config
            sizes = compilation.cudagraph_capture_sizes
            limit = min(
                vllm_config.scheduler_config.max_num_seqs,
                64 // model_config.hf_text_config.num_experts_per_tok,
            )
            if (
                compilation.mode != CompilationMode.NONE
                or compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
                or not sizes
                or min(sizes) < 1
                or max(sizes) > limit
                or vllm_config.additional_config.get("dartmoq_dispatch", "auto") != "auto"
                or parallel.use_ubatching
            ):
                raise ValueError(
                    "Packed DartMoQ graphs require FULL_DECODE_ONLY, compilation mode "
                    f"0, auto dispatch, no ubatching and capture sizes in [1, {limit}]. "
                    "Use --enforce-eager for host dispatch."
                )
            logger.info("DartMoQ requested vLLM decode graph sizes: %s", sizes)
        os.environ.setdefault("DARTMOQ_TRITON_SHIM", "0")
        if (
            os.environ["DARTMOQ_TRITON_SHIM"] != "0"
            or "turboquant_utils.triton_multigpu_shim" in sys.modules
        ):
            raise ValueError("Set DARTMOQ_TRITON_SHIM=0 for vLLM TP workers")
        if self.load_config.load_format == "dartmoq":
            from vllm.model_executor.layers.dartmoq.linear import packed_linear_checkpoint

            root = Path(model_config.model)
            modules = json.loads((root / "meta.json").read_text(encoding="utf-8"))["modules"]
            extra = vllm_config.additional_config
            mode = extra.get("dartmoq_linear_mode", "auto")
            if mode == "auto":
                mode = extra.get("dartmoq_moe_mode", "wxa16")
            with packed_linear_checkpoint(modules, mode, prefix):
                return super().create_model(vllm_config, model_config, prefix)
        return super().create_model(vllm_config, model_config, prefix)

    def get_all_weights(self, model_config, model):
        from vllm.model_executor.layers.dartmoq.wxa16 import (
            DartMoQRoutedExperts, read_pool, validate_layer,
        )

        self.counter_before_loading_weights = time.perf_counter()
        root = Path(model_config.model)
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        config = model_config.hf_text_config
        packed = self.load_config.load_format == "dartmoq"
        blocks = {block.layer_idx: block for block in model.modules()
                  if isinstance(block, DartMoQRoutedExperts)}
        layers = {}
        for path, info in meta["layers"].items():
            pattern = r"model\.(?:language_model\.)?layers\.(\d+)\.mlp"
            match = re.fullmatch(pattern, path)
            if not match or int(match[1]) in layers:
                raise ValueError(f"Unexpected or duplicate DartMoQ MoE layer: {path}")
            validate_layer(info, config)
            layers[int(match[1])] = (path, info)
        if layers.keys() != set(range(config.num_hidden_layers)) or (
            packed and layers.keys() != blocks.keys()
        ):
            raise ValueError("DartMoQ checkpoint and model have different MoE layers")
        from vllm.model_executor.layers.dartmoq.linear import (
            PackedLinearMethod,
            PackedProjection,
        )

        projections = {part.shard.path: part for part in model.modules()
                       if isinstance(part, PackedProjection)}
        counts = Counter()
        dense_paths = []
        logger.info("Loading %d DartMoQ expert layers (%s)",
                    len(layers), blocks[0].mode if packed else "vLLM dense")

        checkpoint = str(root / "model.safetensors")
        with safe_open(checkpoint, framework="pt", device="cpu") as reader:
            remaining = set(reader.keys())

            def check_seed(key, seed):
                if reader.get_tensor(key).item() != seed:
                    raise ValueError(f"DartMoQ meta.json seed does not match {key}")
                remaining.remove(key)

            for index, (path, info) in layers.items():
                pools = {}
                for key in info["bits"]:
                    pools[key] = read_pool(reader, path, key, info)
                    for name, pack in pools[key].items():
                        check_seed(f"qmeta/{path}/bits/{key}/{name}/seed", pack["seed"])
                        for field in ("indices_packed", "norms", "codebook"):
                            remaining.remove(f"{path}.bit_weights.{key}.{name}_{field}")
                if packed:
                    blocks[index].load_pools(pools, info)
                else:
                    yield from dense_experts(path, pools, info)

            for path, info in meta["modules"].items():
                if info["type"] != "wxa16_linear" or info["rotation"] not in (
                    "qr", "none", "hadamard"
                ):
                    raise ValueError(f"Unsupported DartMoQ linear: {path}")
                if f"{path}.weight" in remaining or (
                    bool(info["has_bias"]) != (f"{path}.bias" in remaining)
                ):
                    raise ValueError(f"Inconsistent packed linear weights for {path}")
                check_seed(f"qmeta/{path}/seed", info["seed"])
                pack = dict(info, shape=(info["out_features"], info["in_features"]))
                fields = {"indices_packed": "packed_indices", "norms": "norms",
                          "codebook": "codebook"}
                for field, source in fields.items():
                    name = f"{path}.{source}"
                    pack[field] = reader.get_tensor(name)
                    if list(pack[field].shape) != info[field + "_shape"]:
                        raise ValueError(f"DartMoQ metadata shape mismatch: {name}")
                    remaining.remove(name)
                if path in projections:
                    counts[projections.pop(path).load_pack(pack)] += 1
                else:
                    dense_paths.append(path)
                    yield f"{path}.weight", dequantize(pack)
            if projections:
                raise ValueError(f"Missing packed DartMoQ projections: {sorted(projections)}")
            for layer in model.modules():
                if isinstance(getattr(layer, "quant_method", None), PackedLinearMethod):
                    layer.quant_method.finish_loading(layer)
            logger.info(
                "DartMoQ non-routed linear GEMM: wxa16=%d wxa8=%d wxfp8=%d dense=%d",
                counts["wxa16"], counts["wxa8"], counts["wxfp8"], len(dense_paths),
            )
            if packed and dense_paths:
                logger.info("Dense non-routed projection types: %s",
                            sorted({p.split(".layers.")[-1].partition(".")[2]
                                    for p in dense_paths}))
            if (seed := meta.get("quant_args", {}).get("seed")) is not None:
                check_seed("qmeta/quant_args/seed", seed)
            for name in sorted(remaining):
                if not name.startswith(("model.visual.", "visual.")):
                    yield name, reader.get_tensor(name)
