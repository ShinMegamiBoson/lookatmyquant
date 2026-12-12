"""Lazy access to the two containers used for Inkling packed tensors."""
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..format_metadata import embedded_lut_format


def packed_path(directory: Path, stem: str) -> Path:
    path = directory / f"{stem}.safetensors"
    return path if path.is_file() else directory / f"{stem}.npz"


class _PackedArrays(Mapping):
    def __init__(self, handle, safetensors):
        self.handle = handle
        self.safetensors = safetensors
        self.names = dict.fromkeys(handle.keys() if safetensors else handle.files)

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        return name in self.names

    def __getitem__(self, name):
        return self.handle.get_tensor(name) if self.safetensors else self.handle[name]

    def shape(self, name):
        if self.safetensors:
            return self.handle.get_slice(name).get_shape()
        # Inspect the NPY header without decompressing the expert slab.
        with self.handle.zip.open(f"{name}.npy") as f:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                return np.lib.format.read_array_header_1_0(f)[0]
            if version in ((2, 0), (3, 0)):
                return np.lib.format.read_array_header_2_0(f)[0]
            raise ValueError(f"{name} uses unknown NPY version {version}")


@contextmanager
def open_packed(path: Path):
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="numpy") as handle:
            yield _PackedArrays(handle, True)
    else:
        with np.load(path, allow_pickle=False) as handle:
            yield _PackedArrays(handle, False)


def load_arrays(directory: Path, stem: str):
    with open_packed(packed_path(directory, stem)) as arrays:
        return dict(arrays)


def layer_lut_overrides(directory: Path, stem: str, arrays):
    path = packed_path(directory, f"{stem}_luts")
    overrides = {}
    if path.is_file():
        with open_packed(path) as tables:
            overrides.update(tables)
    for key in arrays:
        fmt = embedded_lut_format(key)
        if fmt is not None:
            overrides[fmt] = arrays[key]
    return overrides
