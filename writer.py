"""Write a safetensors file one tensor at a time.

Only the tensor being written is held in memory. The header is written last,
into space reserved for it, because the metadata depends on the data.
"""

import hashlib
import json
import os
import struct

import torch

from .tensors import as_buffer

SAFETENSORS_DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def write(path, entries, metadata, metadata_reserve):
    """Write ``entries``: a list of ``(name, dtype, shape, produce)``.

    ``produce()`` returns the tensor. ``metadata(data_sha256)`` is called after
    all tensors and must return at most ``metadata_reserve`` bytes of JSON.
    """
    # widest types first keeps every tensor aligned to its element size
    entries = sorted(entries, key=lambda e: (-torch.empty(0, dtype=e[1]).element_size(), e[0]))
    header, offset = {}, 0
    for name, dtype, shape, _ in entries:
        size = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()
        header[name] = {
            "dtype": SAFETENSORS_DTYPES[dtype],
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size

    reserve = len(json.dumps(header).encode()) + metadata_reserve + 4096
    reserve += -reserve % 8
    temporary = path + ".partial"
    digest = hashlib.sha256()
    try:
        with open(temporary, "wb") as file:
            file.seek(8 + reserve)
            for name, dtype, shape, produce in entries:
                tensor = produce()
                if tensor.dtype != dtype or tuple(tensor.shape) != tuple(shape):
                    raise RuntimeError(
                        f"{name}: expected {dtype} {tuple(shape)}, got {tensor.dtype} {tuple(tensor.shape)}"
                    )
                data = memoryview(as_buffer(tensor))
                digest.update(data)
                file.write(data)
            header = {"__metadata__": metadata(digest.hexdigest()), **header}
            encoded = json.dumps(header).encode()
            if len(encoded) > reserve:
                raise RuntimeError("safetensors header is larger than the space reserved for it")
            file.seek(0)
            file.write(struct.pack("<Q", reserve))
            file.write(encoded.ljust(reserve, b" "))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
