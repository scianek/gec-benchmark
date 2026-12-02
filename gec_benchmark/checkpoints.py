"""Discovery of trained checkpoints under a runs directory."""

from __future__ import annotations

from pathlib import Path

#: Files a checkpoint can be loaded from, PyTorch or ONNX export.
WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.onnx",
    "model_int8.onnx",
)


def find_checkpoints(runs_dir: Path) -> list[Path]:
    checkpoints = []
    for path in sorted(runs_dir.iterdir()):
        if not path.is_dir():
            continue
        if any((path / name).is_file() for name in WEIGHT_FILES):
            checkpoints.append(path)
        else:
            print(f"skipping {path.name}: no model weights", flush=True)
    return checkpoints
