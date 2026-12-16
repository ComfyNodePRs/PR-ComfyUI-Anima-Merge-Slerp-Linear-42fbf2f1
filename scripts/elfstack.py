"""Make sure a Linux shared object does not ask for an executable stack.

glibc 2.41 and newer refuse to dlopen a library that needs one, and a library without a PT_GNU_STACK header
counts as needing one. BOLT's `-use-gnu-stack` (which keeps GNU strip from corrupting the result) turns that
header into a loadable segment, so it is put back here, after strip.
"""

import struct
import sys
from pathlib import Path

PT_NULL, PT_NOTE, PT_GNU_STACK = 0, 4, 0x6474E551
NT_GNU_PROPERTY_TYPE_0 = 5
PF_X, PF_RW = 1, 6
ENTRY = struct.Struct("<IIQQQQQQ")  # type, flags, offset, vaddr, paddr, filesz, memsz, align


def _entries(data):
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian 64-bit ELF file")
    (phoff,) = struct.unpack_from("<Q", data, 0x20)
    entry_size, count = struct.unpack_from("<HH", data, 0x36)
    if entry_size != ENTRY.size:
        raise ValueError(f"unexpected program header size {entry_size}")
    return [phoff + index * entry_size for index in range(count)]


def stack_flags(path):
    """The flags of PT_GNU_STACK, or None when the header is missing."""
    data = Path(path).read_bytes()
    for at in _entries(data):
        kind, flags, *_ = ENTRY.unpack_from(data, at)
        if kind == PT_GNU_STACK:
            return flags
    return None


def _spare_entry(data, entries):
    """An unused header, else a note segment that is not the GNU property (CET/BTI) note."""
    for at in entries:
        if ENTRY.unpack_from(data, at)[0] == PT_NULL:
            return at
    for at in entries:
        kind, _flags, offset, *_ = ENTRY.unpack_from(data, at)
        if kind == PT_NOTE and struct.unpack_from("<III", data, offset)[2] != NT_GNU_PROPERTY_TYPE_0:
            return at
    raise ValueError("no spare program header to hold PT_GNU_STACK")


def make_stack_non_executable(path):
    """Ensure PT_GNU_STACK exists with flags RW. Returns "ok", "cleared" or "added"."""
    path = Path(path)
    data = bytearray(path.read_bytes())
    entries = _entries(data)
    for at in entries:
        kind, flags, *rest = ENTRY.unpack_from(data, at)
        if kind != PT_GNU_STACK:
            continue
        if not flags & PF_X:
            return "ok"
        ENTRY.pack_into(data, at, kind, flags & ~PF_X, *rest)
        path.write_bytes(data)
        return "cleared"
    ENTRY.pack_into(data, _spare_entry(data, entries), PT_GNU_STACK, PF_RW, 0, 0, 0, 0, 0, 0x10)
    path.write_bytes(data)
    return "added"


if __name__ == "__main__":
    for name in sys.argv[1:]:
        print(f"{name}: {make_stack_non_executable(name)}")
