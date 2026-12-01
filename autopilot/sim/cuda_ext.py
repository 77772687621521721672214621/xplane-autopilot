"""JIT-компилятор и ctypes-обёртка для fused CUDA-ядра (без зависимости от Python.h и torch/extension.h)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import torch

_EXT = None
_TRIED = False


class _CudaDynamicsExt:
    def __init__(self, lib: ctypes.CDLL) -> None:
        self._fn = lib.rk4_step_cuda
        self._fn.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self._fn.restype = None

    def rk4_step_cuda(
        self,
        state: torch.Tensor,
        act: torch.Tensor,
        tau: torch.Tensor,
        wind_mean: torch.Tensor,
        wind_turb: torch.Tensor,
        gust_sigma: torch.Tensor,
        prm: torch.Tensor,
        action: torch.Tensor,
        wind_noise: torch.Tensor,
        diverged: torch.Tensor,
        dt: float,
        gust_tau_s: float,
        v_air_min: float,
        max_body_speed: float,
        max_body_rate: float,
    ) -> None:
        stream_ptr = torch.cuda.current_stream(state.device).cuda_stream
        self._fn(
            int(state.size(0)),
            state.data_ptr(),
            act.data_ptr(),
            tau.data_ptr(),
            wind_mean.data_ptr(),
            wind_turb.data_ptr(),
            gust_sigma.data_ptr(),
            prm.data_ptr(),
            action.data_ptr(),
            wind_noise.data_ptr(),
            diverged.data_ptr(),
            float(dt),
            float(gust_tau_s),
            float(v_air_min),
            float(max_body_speed),
            float(max_body_rate),
            stream_ptr,
        )


def get_cuda_dynamics_ext():
    """Компилирует `cuda_dynamics.cu` через nvcc в .so и загружает через ctypes."""
    global _EXT, _TRIED
    if _EXT is not None:
        return _EXT
    if _TRIED or not torch.cuda.is_available():
        return None
    _TRIED = True
    try:
        nvcc = shutil.which("nvcc")
        src = Path(__file__).with_name("cuda_dynamics.cu")
        if not nvcc or not src.exists():
            return None
        build_dir = Path.home() / ".cache" / "autopilot_cuda_ext"
        build_dir.mkdir(parents=True, exist_ok=True)
        # Архитектура в имени: иначе после переезда с P100 (sm_60) на другую
        # карту остаётся старый .so, и кажется, что ядро «не ускоряет».
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        so_path = build_dir / f"libautopilot_cuda_dynamics_{arch}.so"
        if not so_path.exists() or src.stat().st_mtime > so_path.stat().st_mtime:
            cmd = [
                nvcc, "-O3", f"-arch={arch}", "--use_fast_math", "--ptxas-options=-v",
                "--shared", "-Xcompiler", "-fPIC", str(src), "-o", str(so_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            if os.environ.get("AUTOPILOT_CUDA_VERBOSE") and res.stderr:
                print(res.stderr.strip(), flush=True)
        lib = ctypes.CDLL(str(so_path))
        _EXT = _CudaDynamicsExt(lib)
        return _EXT
    except Exception as exc:
        if os.environ.get("AUTOPILOT_CUDA_VERBOSE"):
            print(f"[cuda_ext] fallback to PyTorch: {exc}", flush=True)
        return None
