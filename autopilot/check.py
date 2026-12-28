"""
check.py
========
Проверка окружения перед запуском: `python -m autopilot check`

Последовательно проверяем: импорт PyTorch -> доступность CUDA -> модель GPU и compute capability
(включая sm_60 для Tesla P100) -> наличие ядер в сборке torch -> строгий float32 без compile/bfloat16 ->
простой тензорный расчёт и проход вперёд/назад небольшой нейросети на GPU.
Код возврата 0 означает полную готовность к обучению; без GPU вернёт 1.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable, List

PASCAL_HELP = (
    "Tesla P100 = Pascal (sm_60). PyTorch 2.14 is the last release with prebuilt Pascal wheels (CUDA 12.6 build):\n"
    "    pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126\n"
    "  (or run scripts/install_p100.sh).  Newer releases need a from-source build for Pascal."
)


def has_arch_kernel(arches: Iterable[str], arch: str, major: int, minor: int) -> bool:
    """Проверяем, собраны ли ядра для указанной архитектуры (учитываем суффиксы +PTX и compute_XX)."""
    comp = f"compute_{major}{minor}"
    for item in arches:
        if item == arch or item.startswith(arch + "+") or item == comp:
            return True
    return False


def configure_fp32_eager() -> None:
    """Жёстко фиксируем float32 и выключаем torch.compile, bfloat16 и TF32 (критично для Pascal sm_60)."""
    import torch

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    torch.set_default_dtype(torch.float32)
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        torch._dynamo.config.disable = True
    if torch.cuda.is_available():
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_autocast_enabled"):
        try:
            torch.set_autocast_enabled("cuda", False)
        except TypeError:
            torch.set_autocast_enabled(False)
    if hasattr(torch, "set_autocast_dtype"):
        torch.set_autocast_dtype("cuda", torch.float32)
    elif hasattr(torch, "set_autocast_gpu_dtype"):
        torch.set_autocast_gpu_dtype(torch.float32)


def _line(ok: bool, msg: str) -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {msg}")


def run_checks() -> int:
    print(f"python {sys.version.split()[0]}")
    try:
        import torch
    except ImportError:
        _line(False, "PyTorch is not installed")
        print("  Install it BEFORE the project requirements.\n  " + PASCAL_HELP)
        return 2
    print(f"torch {torch.__version__} (CUDA build {torch.version.cuda})")
    configure_fp32_eager()
    if not torch.cuda.is_available():
        _line(False, "torch.cuda.is_available() is False")
        print("  Possible causes: no NVIDIA driver (check `nvidia-smi`), CPU-only torch wheel, or a wheel built for\n"
              "  a newer CUDA than the driver supports.  " + PASCAL_HELP)
        return 1

    failures: List[str] = []
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(dev)
    major, minor = torch.cuda.get_device_capability(dev)
    arch = f"sm_{major}{minor}"
    total = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    _line(True, f"GPU 0: {name}, compute capability {major}.{minor}, {total:.1f} GiB")

    arches = list(torch.cuda.get_arch_list())
    has_kernels = has_arch_kernel(arches, arch, major, minor)
    has_sm60 = has_arch_kernel(arches, "sm_60", 6, 0)
    _line(has_kernels, f"this torch build ships kernels for {arch} (build has: {', '.join(arches)})")
    _line(has_sm60, "this torch build ships Pascal sm_60 kernels (Tesla P100)")
    if not has_kernels or (major, minor) < (6, 0):
        failures.append("arch")
        print("  " + PASCAL_HELP)

    compile_disabled = os.environ.get("TORCH_COMPILE_DISABLE") == "1" and (
        not hasattr(torch, "_dynamo") or getattr(getattr(torch._dynamo, "config", None), "disable", False)
    )
    autocast_off = True
    if hasattr(torch, "is_autocast_enabled"):
        try:
            autocast_off = not bool(torch.is_autocast_enabled("cuda"))
        except TypeError:
            autocast_off = not bool(torch.is_autocast_enabled())
    tf32_off = True
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        tf32_off = tf32_off and not bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False))
    if hasattr(torch.backends, "cudnn"):
        tf32_off = tf32_off and not bool(getattr(torch.backends.cudnn, "allow_tf32", False))
    fp32_only = torch.get_default_dtype() == torch.float32 and autocast_off and tf32_off
    _line(compile_disabled and fp32_only, "strict float32 precision (bfloat16/TF32/autocast off, torch.compile disabled)")
    if not (compile_disabled and fp32_only):
        failures.append("fp32_eager")

    try:
        x = torch.randn(1024, 1024, device=dev, dtype=torch.float32)
        v = float((x @ x).sum().item())
        torch.cuda.synchronize()
        _line(v == v and x.dtype == torch.float32, "CUDA float32 tensor operation (1024x1024 matmul)")
    except Exception as exc:  # noqa: BLE001
        _line(False, f"CUDA tensor operation failed: {type(exc).__name__}: {exc}")
        failures.append("tensor")

    try:
        net = torch.nn.Sequential(torch.nn.Linear(24, 64), torch.nn.Tanh(), torch.nn.Linear(64, 4)).to(
            device=dev, dtype=torch.float32
        )
        out = net(torch.randn(256, 24, device=dev, dtype=torch.float32))
        out.pow(2).mean().backward()
        torch.cuda.synchronize()
        finite = all(bool(torch.isfinite(p.grad).all()) and p.dtype == torch.float32 for p in net.parameters())
        _line(finite, "neural-network float32 forward + backward on the GPU (finite gradients)")
        if not finite:
            failures.append("nn")
    except Exception as exc:  # noqa: BLE001
        _line(False, f"neural-network forward/backward failed: {type(exc).__name__}: {exc}")
        failures.append("nn")

    print("RESULT: " + ("GPU ready for training." if not failures else "NOT ready: " + ", ".join(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(run_checks())
