# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Read weights files into ordinary host memory."""

from safetensors import safe_open

from . import weight_sums


class WeightsFile:
    """A safetensors file whose tensors are copies, never views of the mapped file.

    With IOMMU address translation, ttnn pins the host memory that it uploads. When four chips pin parts of
    one private file mapping in large pages at the same time, the process can stay in the kernel without an end.
    """

    def __init__(self, path):
        self.path = path
        self._file = safe_open(str(path), framework="pt", device="cpu")

    def keys(self):
        return self._file.keys()

    def get_slice(self, key):
        return self._file.get_slice(key)

    def get_tensor(self, key):
        return weight_sums.tensor(self.path, key, lambda: self._file.get_tensor(key).clone())


def check_not_mapped(tensor, name, maps="/proc/self/maps"):
    """Raise when a tensor is a view of a mapped file, so that an upload cannot get stuck on it."""
    start = tensor.data_ptr()
    try:
        with open(maps) as lines:
            rows = [line.split(maxsplit=5) for line in lines]
    except OSError:
        return
    for row in rows:
        low, high = (int(x, 16) for x in row[0].split("-"))
        if low <= start < high and row[4] != "0":
            raise RuntimeError(f"{name} is a view of the mapped file {row[-1].strip()}; copy it into ordinary memory before the upload")
