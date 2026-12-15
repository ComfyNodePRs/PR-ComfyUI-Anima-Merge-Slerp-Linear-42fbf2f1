"""Merge history that survives repeated merging.

Every model file and every operation is one record with an id derived from its
content. A saved file carries all records leading to it, so merging two files
that carry history unites their records, and shared ancestors appear once.
"""

import datetime
import hashlib
import json
import logging
import os
import struct
import uuid

from .native import VERSION

FORMAT = 1
TOOL = f"comfyui-anima-merge-slerp-linear {VERSION}"
RECORD_KEY = "anima_merge.record"
HISTORY_KEY = "anima_merge.history"
DATA_HASH_KEY = "anima_merge.data_sha256"
MAX_HEADER = 100 * 1024 * 1024

_hashes = {}


class Source:
    """A model that entered a merge from outside (normally a file)."""

    def __init__(self, path, label):
        self.path = path
        self.label = label
        self.stamp = _stamp(path)
        self.token = uuid.uuid4().hex[:16]
        self.differs = False  # the file does not hold the weights that were merged


class Merge:
    def __init__(self, mode, share, model1, model2):
        self.mode = mode
        self.share = dict(share)
        self.model1 = model1
        self.model2 = model2


class Modified:
    """Patches another node added after ``base`` (LoRA, block weights, ...)."""

    def __init__(self, base, tensors, digest):
        self.base = base
        self.tensors = tensors  # how many weights were changed
        self.digest = digest  # () -> hash of the patches, only needed when recording


def source_of(patcher):
    path = None
    init = getattr(patcher, "cached_patcher_init", None)
    if init and len(init) > 1 and init[1] and isinstance(init[1][0], str):
        path = init[1][0]
    return Source(path, type(patcher.model.diffusion_model).__name__)


def _stamp(path):
    try:
        status = os.stat(path)
    except (OSError, TypeError):
        return None
    return status.st_size, status.st_mtime_ns


def read_header(path):
    """``(header dict, offset of the tensor data)``, or ``(None, 0)`` if not safetensors."""
    try:
        with open(path, "rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            if not 2 <= length <= MAX_HEADER:
                return None, 0
            header = json.loads(file.read(length))
    except (OSError, ValueError, struct.error):
        return None, 0
    return (header, 8 + length) if isinstance(header, dict) else (None, 0)


def file_hashes(path, data_start):
    """SHA-256 of the whole file and of its tensor data, cached per file version."""
    key = (path, _stamp(path), data_start)
    if key not in _hashes:
        whole, data = hashlib.sha256(), hashlib.sha256()
        with open(path, "rb") as file:
            whole.update(file.read(data_start))
            while chunk := file.read(1 << 22):
                whole.update(chunk)
                data.update(chunk)
        _hashes[key] = whole.hexdigest(), data.hexdigest()
    return _hashes[key]


def _identifier(prefix, *content):
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return f"{prefix}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def add_record(records, identifier, record):
    """Insert or unite: the same id may arrive from several files."""
    known = records.setdefault(identifier, {})
    for key, value in record.items():
        if key == "files":
            names = known.setdefault("files", [])
            names.extend(name for name in value if name not in names)
        else:
            known.setdefault(key, value)
    return identifier


def _valid_record(record):
    """Whether a record read from a file has the shape the rest of this module expects."""
    if not isinstance(record, dict) or not isinstance(record.get("type"), str):
        return False
    files = record.get("files", [])
    if not isinstance(files, list) or not all(isinstance(name, str) for name in files):
        return False
    if not all(isinstance(record[key], str) for key in ("of", "model1", "model2") if key in record):
        return False
    share = record.get("share", {})
    return isinstance(share, dict) and all(isinstance(value, (int, float)) for value in share.values())


def _load_records(header):
    """``(head, records)`` of the history in a file, None if there is none or it is damaged."""
    try:
        record = json.loads(header["__metadata__"][RECORD_KEY])
        if record["format"] != FORMAT or record["head"] not in record["nodes"]:
            return None
        if not all(_valid_record(node) for node in record["nodes"].values()):
            logging.warning("[Anima Merge] a damaged merge history was ignored")
            return None
        return record["head"], dict(record["nodes"])
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return None


def _resolve_source(node, records):
    if not node.path or node.stamp is None:
        return add_record(records, f"u:{node.token}", {"type": "unknown", "model": node.label})
    name = os.path.basename(node.path)
    if node.differs:
        return add_record(records, f"u:{node.token}", {"type": "unknown", "model": node.label, "files": [name]})
    if _stamp(node.path) != node.stamp:
        logging.warning("[Anima Merge] %s changed after it was loaded; its history is not recorded", name)
        return add_record(records, f"u:{node.token}", {"type": "unknown", "model": node.label, "files": [name]})

    header, data_start = read_header(node.path)
    whole, data = file_hashes(node.path, data_start)
    inherited = _load_records(header) if header else None
    if inherited is None:
        return add_record(records, f"f:{whole[:16]}", {"type": "file", "sha256": whole, "files": [name]})

    head, nodes = inherited
    for identifier, record in nodes.items():
        add_record(records, identifier, record)
    stored = header["__metadata__"].get(DATA_HASH_KEY)
    if stored and stored != data:
        # the weights were rewritten by a tool that kept our metadata
        return add_record(
            records, _identifier("e", head, data), {"type": "edited", "of": head, "sha256": whole, "files": [name]}
        )
    add_record(records, head, {"files": [name]})
    return head


def resolve(node, records, seen=None):
    """Add ``node`` and its ancestors to ``records`` and return its id."""
    seen = {} if seen is None else seen
    if id(node) in seen:
        return seen[id(node)]
    if isinstance(node, Source):
        identifier = _resolve_source(node, records)
    elif isinstance(node, Modified):
        base = resolve(node.base, records, seen)
        identifier = add_record(
            records,
            _identifier("x", base, node.tensors, node.digest()),
            {"type": "modified", "of": base, "tensors": node.tensors},
        )
    else:
        first = resolve(node.model1, records, seen)
        second = resolve(node.model2, records, seen)
        identifier = add_record(
            records,
            _identifier("m", node.mode, first, second, node.share),
            {"type": "merge", "mode": node.mode, "model1": first, "model2": second, "share": node.share},
        )
    seen[id(node)] = identifier
    return identifier


def add_save(records, head, dtype, filename):
    return add_record(
        records,
        _identifier("s", head, dtype),
        {
            "type": "save",
            "of": head,
            "dtype": dtype,
            "tool": TOOL,
            "files": [filename],
            "date": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d"),
        },
    )


def _model_order(item):
    order = ("x_embedder", "t_embedder", "t_embedding_norm", "blocks", "final_layer", "llm_adapter")
    group, _, index = item[0].rstrip(".").partition(".")
    return (order.index(group) if group in order else len(order)), int(index) if index.isdigit() else 0, group


def describe_share(share):
    """``blocks 0-13 0.5, blocks 14-27 1, ...``: neighbouring blocks are grouped."""
    parts, run = [], None

    def flush():
        if run:
            first, last, value = run
            label = f"block {first}" if first == last else f"blocks {first}-{last}"
            parts.append(f"{label} {value:g}")

    # records read back from a file have their keys sorted as text
    for name, value in sorted(share.items(), key=_model_order):
        group = name.rstrip(".")
        if group.startswith("blocks."):
            index = int(group.split(".")[1])
            if run and run[2] == value and run[1] == index - 1:
                run = (run[0], index, value)
            else:
                flush()
                run = (index, index, value)
        else:
            flush()
            run = None
            parts.append(f"{group} {value:g}")
    flush()
    return ", ".join(parts)


def _parents(record):
    return [record[key] for key in ("of", "model1", "model2") if key in record]


def _ordered(records, head):
    """Ids reachable from ``head``, every parent before its children."""
    order, visited, stack = [], set(), [(head, False)]
    while stack:
        identifier, expanded = stack.pop()
        if expanded:
            order.append(identifier)
        elif identifier not in visited and identifier in records:
            visited.add(identifier)
            stack.append((identifier, True))
            stack.extend((parent, False) for parent in reversed(_parents(records[identifier])))
    return order


def _line(identifier, record):
    files = ", ".join(f'"{name}"' for name in record.get("files", []))
    kind = record.get("type")
    if kind == "file":
        return f"[{identifier}] model file {files}\n    sha256 {record.get('sha256')}"
    if kind == "merge":
        return (
            f"[{identifier}] {record.get('mode')} merge of model1 [{record.get('model1')}] "
            f"and model2 [{record.get('model2')}]\n    model1 share: {describe_share(record.get('share', {}))}"
        )
    if kind == "save":
        return (
            f"[{identifier}] saved as {record.get('dtype')} from [{record.get('of')}] "
            f"on {record.get('date')}\n    file: {files}"
        )
    if kind == "modified":
        return (
            f"[{identifier}] [{record.get('of')}] with {record.get('tensors')} tensors changed "
            "by other nodes (LoRA etc.)"
        )
    if kind == "edited":
        return (
            f"[{identifier}] {files}: weights of [{record.get('of')}] rewritten by another tool\n"
            f"    sha256 {record.get('sha256')}"
        )
    return f"[{identifier}] model of unknown origin ({record.get('model', '?')}) {files}".rstrip()


def metadata(records, head):
    """The two metadata entries describing how ``head`` was made."""
    order = _ordered(records, head)
    text = "\n".join(
        [
            "Anima merge history, oldest first.",
            '"model1 share" is the weight of model1: 1 keeps model1, 0 takes model2.',
            "",
        ]
        + [_line(identifier, records[identifier]) for identifier in order]
        + ["", f"This file: [{head}]"]
    )
    record = {"format": FORMAT, "head": head, "nodes": {identifier: records[identifier] for identifier in order}}
    return {HISTORY_KEY: text, RECORD_KEY: json.dumps(record, separators=(",", ":"), sort_keys=True)}
