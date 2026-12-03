"""Small raw-IDX reader shared by paper data campaigns."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import struct

import numpy as np
import torch

from .campaigns import ExternalRequirementError


def _path(root: Path, dataset: str, stem: str) -> Path:
    directories = (root / dataset / "raw", root / "raw", root)
    candidates = [
        candidate
        for directory in directories
        for candidate in (directory / stem, directory / (stem + ".gz"))
    ]
    found = next((candidate for candidate in candidates if candidate.is_file()), None)
    if found is None:
        raise ExternalRequirementError(
            "IDX file was not found under {}: {}[.gz]".format(root, stem)
        )
    return found


def _payload(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            return handle.read()
    return path.read_bytes()


def idx_dataset_fingerprint(root: Path, dataset: str) -> str:
    """Hash decompressed image/label payloads for both standard splits."""

    digest = hashlib.sha256()
    for stem in (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    ):
        payload = _payload(_path(Path(root).expanduser().resolve(), dataset, stem))
        digest.update(stem.encode("ascii"))
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def load_idx_split(
    root: Path,
    *,
    dataset: str,
    split: str,
    mean: float,
    std: float,
    normalize: bool = True,
):
    """Load a normalized image/label split without downloads or torchvision."""

    root = Path(root).expanduser().resolve()
    if split == "train":
        image_stem = "train-images-idx3-ubyte"
        label_stem = "train-labels-idx1-ubyte"
    elif split == "test":
        image_stem = "t10k-images-idx3-ubyte"
        label_stem = "t10k-labels-idx1-ubyte"
    else:
        raise ValueError("split must be 'train' or 'test'")

    image_path = _path(root, dataset, image_stem)
    image_payload = _payload(image_path)
    if len(image_payload) < 16:
        raise ExternalRequirementError("truncated IDX images: " + str(image_path))
    magic, examples, rows, columns = struct.unpack(">IIII", image_payload[:16])
    expected = 16 + examples * rows * columns
    if magic != 2051 or rows != 28 or columns != 28 or len(image_payload) != expected:
        raise ExternalRequirementError(
            "unexpected IDX image structure in {}: {}".format(
                image_path, (magic, examples, rows, columns, len(image_payload))
            )
        )
    array = np.frombuffer(image_payload, dtype=np.uint8, offset=16).copy()
    images = torch.from_numpy(array.reshape(examples, 1, rows, columns)).float() / 255
    if normalize:
        images = (images - mean) / std

    label_path = _path(root, dataset, label_stem)
    label_payload = _payload(label_path)
    if len(label_payload) < 8:
        raise ExternalRequirementError("truncated IDX labels: " + str(label_path))
    label_magic, label_examples = struct.unpack(">II", label_payload[:8])
    if label_magic != 2049 or len(label_payload) != 8 + label_examples:
        raise ExternalRequirementError(
            "unexpected IDX label structure in {}: {}".format(
                label_path, (label_magic, label_examples, len(label_payload))
            )
        )
    labels = torch.from_numpy(
        np.frombuffer(label_payload, dtype=np.uint8, offset=8).copy()
    ).long()
    if label_examples != examples:
        raise ExternalRequirementError(
            "IDX image/label counts disagree: {} versus {}".format(
                examples, label_examples
            )
        )
    return images, labels
