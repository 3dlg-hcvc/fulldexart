"""Readers of the motion datasets. Each module has NAME, index() -> manifest rows and load(row) -> motion of one take."""
from importlib import import_module

SOURCES = ("amass", "circle", "grab", "omomo", "parahome", "seed")
# datasets whose bodies are SMPL-X fits (sources.common.canonical_smplx); SEED is a SOMA skeleton
SMPLX_SOURCES = ("amass", "circle", "grab", "omomo", "parahome")


def get(name: str):
    return import_module(f"{__name__}.{name}")
