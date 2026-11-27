# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Switch and loader for the DartMoQ project's own kernels.

vLLM keeps its native kernels by default. A DartMoQ kernel is used only when
it is listed in ``additional_config["dartmoq_kernels"]`` (or, as a fallback,
the ``VLLM_DARTMOQ_KERNELS`` environment variable), e.g.::

    vllm serve <model> --additional-config '{"dartmoq_kernels": "all"}'
    VLLM_DARTMOQ_KERNELS=gdn_prefill vllm serve <model>

The value is ``none`` (default), ``all``, or a comma separated subset of
``KNOWN_KERNELS``. The kernels themselves live in the DartMoQ project
(``turboquant_utils/``), outside this package, and are loaded by file path.
"""

import importlib.util
import sys
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType

from vllm import envs
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_KERNELS = "VLLM_DARTMOQ_KERNELS"
ENV_HOME = "DARTMOQ_HOME"

# kernel name -> project module that implements it
KNOWN_KERNELS: dict[str, str] = {
    "gdn_prefill": "delta_rule",
    "gated_norm": "norm_kernels",
    "rms_norm": "norm_kernels",
}

_modules: dict[str, ModuleType] = {}


def _parse_kernels(spec: str | Iterable[str] | None) -> frozenset[str]:
    if spec is None:
        return frozenset()
    if isinstance(spec, str):
        names = [s.strip().lower() for s in spec.split(",")]
    elif isinstance(spec, Iterable):
        names = [str(s).strip().lower() for s in spec]
    else:
        raise ValueError("DartMoQ kernels must be a string or a list of kernel names.")
    names = [n for n in names if n]
    if not names or names == ["none"]:
        return frozenset()
    if names == ["all"]:
        return frozenset(KNOWN_KERNELS)
    unknown = [n for n in names if n not in KNOWN_KERNELS]
    if unknown:
        raise ValueError(
            f"Unknown DartMoQ kernel(s) {unknown}; "
            f"valid values are 'none', 'all' or any of {sorted(KNOWN_KERNELS)}."
        )
    return frozenset(names)


def enabled_dartmoq_kernels(vllm_config: VllmConfig | None = None) -> frozenset[str]:
    config = vllm_config or get_current_vllm_config_or_none()
    additional = getattr(config, "additional_config", None)
    if isinstance(additional, dict) and "dartmoq_kernels" in additional:
        return _parse_kernels(additional["dartmoq_kernels"])
    return _parse_kernels(envs.VLLM_DARTMOQ_KERNELS)


def dartmoq_kernel_enabled(name: str, vllm_config: VllmConfig | None = None) -> bool:
    if name not in KNOWN_KERNELS:
        raise ValueError(f"Unknown DartMoQ kernel {name!r}")
    return name in enabled_dartmoq_kernels(vllm_config)


def _project_module_path(module_file: str) -> Path:
    home = envs.DARTMOQ_HOME
    candidates = (
        [Path(home).expanduser().resolve()] if home else Path(__file__).resolve().parents
    )
    for root in candidates:
        path = root / "turboquant_utils" / f"{module_file}.py"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot locate DartMoQ's turboquant_utils/{module_file}.py. "
        f"Set {ENV_HOME} to the project root on each vLLM worker."
    )


def load_project_module(kernel: str) -> ModuleType:
    """Import a DartMoQ kernel module by file path.

    Loading by path avoids executing ``turboquant_utils/__init__.py``, which
    pulls in the quantization pipeline. The modules only need torch/triton.
    """
    module_file = KNOWN_KERNELS[kernel]
    if module_file in _modules:
        return _modules[module_file]
    path = _project_module_path(module_file)
    mod_name = f"_dartmoq_project_{module_file}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # triton.jit reads kernel source through the module, so register first
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    _modules[module_file] = module
    logger.info_once("Loaded DartMoQ kernel module %s", path)
    return module
