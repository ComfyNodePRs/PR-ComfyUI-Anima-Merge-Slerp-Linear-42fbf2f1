"""The committed Linux binaries must load on glibc 2.41 and newer, which refuse an executable stack."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import elfstack  # noqa: E402

LINUX_BINARIES = sorted((ROOT / "bin").glob("linux-*/*.so"))


def test_the_linux_binaries_are_there():
    assert len(LINUX_BINARIES) == 4


@pytest.mark.parametrize("binary", LINUX_BINARIES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_binary_does_not_need_an_executable_stack(binary):
    assert elfstack.stack_flags(binary) == elfstack.PF_RW


def _rewrite_stack_header(source, destination, kind, flags):
    data = bytearray(source.read_bytes())
    for at in elfstack._entries(data):
        if elfstack.ENTRY.unpack_from(data, at)[0] == elfstack.PT_GNU_STACK:
            _kind, _flags, *rest = elfstack.ENTRY.unpack_from(data, at)
            elfstack.ENTRY.pack_into(data, at, kind, flags, *rest)
    destination.write_bytes(data)


@pytest.mark.parametrize("damage", ["missing", "executable"])
def test_the_stack_header_is_repaired(tmp_path, damage):
    source = LINUX_BINARIES[0]
    broken = tmp_path / source.name
    if damage == "missing":
        # a loadable segment's header in its place, as BOLT's -use-gnu-stack leaves it
        _rewrite_stack_header(source, broken, elfstack.PT_NULL, 0)
        assert elfstack.stack_flags(broken) is None
        expected = "added"
    else:
        _rewrite_stack_header(source, broken, elfstack.PT_GNU_STACK, elfstack.PF_RW | elfstack.PF_X)
        assert elfstack.stack_flags(broken) & elfstack.PF_X
        expected = "cleared"
    assert elfstack.make_stack_non_executable(broken) == expected
    assert elfstack.stack_flags(broken) == elfstack.PF_RW
    assert elfstack.make_stack_non_executable(broken) == "ok"
    assert broken.stat().st_size == source.stat().st_size
