"""Paket protokol pemrosesan data dan evaluasi standar Tim 05."""
from __future__ import annotations

import importlib

__all__ = ["data"]


def __getattr__(name: str):
    if name == "data":
        return importlib.import_module(f"{__name__}.data")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
