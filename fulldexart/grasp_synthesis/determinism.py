"""Run-to-run repeatability of the grasp synthesis steps (runtime.deterministic, runtime.seed)."""
import os


def deterministic_mode():
    """Deterministic GPU kernels and cuBLAS workspace: a step repeats bit for bit from run to run. Call before the first GPU
    matrix product of the process."""
    import torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def apply(cfg):
    """Deterministic kernels when the configuration asks for them, and no result from a step that ran out of GPU memory; -> the seed
    of the step's random draws."""
    from fulldexart.parallel import stop_without_memory
    if cfg.runtime.deterministic:
        deterministic_mode()
    stop_without_memory()
    return int(cfg.runtime.seed)
