"""Проверка наличия PyTorch (HAVE_TORCH — полный torch с autograd; HAVE_ARRAY — любой совместимый бэкенд)."""
try:
    import torch
    HAVE_ARRAY = True
    HAVE_TORCH = hasattr(torch, "nn") and hasattr(torch, "optim")
except ImportError:  # pragma: no cover
    torch = None
    HAVE_ARRAY = HAVE_TORCH = False
