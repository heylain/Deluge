"""What a run records about the machine it ran on.

Kaggle T4s and rented Vast.ai GPUs give different torch/CUDA/driver stacks and
different throughput, so a result is only comparable once it says where it came
from. This is logged in the `start` event and nothing here affects training.
"""

import subprocess
from typing import Any, Callable, Dict, List, Optional

import torch

_DRIVER_CMD = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]


def _run(cmd: List[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True,
                          timeout=10).stdout


def _driver(runner: Callable[[List[str]], str]) -> Optional[str]:
    """The NVIDIA driver version, or None if it cannot be read for any reason."""
    try:
        lines = runner(_DRIVER_CMD).strip().splitlines()
        return lines[0].strip() if lines else None
    except Exception:
        return None


def describe_env(device: str, micro_batch: int, data_parallel: bool,
                 runner: Callable[[List[str]], str] = _run) -> Dict[str, Any]:
    on_cuda = device.startswith("cuda")
    count = torch.cuda.device_count() if on_cuda else 0
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(count)],
        "gpu_count": count,
        "driver": _driver(runner) if on_cuda else None,
        "micro_batch": micro_batch,
        "data_parallel": data_parallel,
    }
