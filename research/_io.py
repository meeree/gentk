"""Small shared I/O primitives for resumable research campaigns."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import torch


def atomic_json(path: Path, value: object) -> None:
    """Replace ``path`` with a stable, pretty-printed JSON document."""

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_torch_save(path: Path, value: object) -> None:
    """Serialize a Torch object and atomically replace ``path``."""

    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Copy a module state to independent CPU tensors."""

    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all at once."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_shard_spec(
    value: str,
    minimum_count: int,
    format_error: str,
    range_error: str,
) -> Tuple[int, int]:
    """Parse and validate a deterministic ``INDEX/COUNT`` shard."""

    try:
        index_text, count_text = value.split("/", 1)
        index, count = int(index_text), int(count_text)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(format_error) from error
    if count < minimum_count or index < 0 or index >= count:
        raise ValueError(range_error)
    return index, count
