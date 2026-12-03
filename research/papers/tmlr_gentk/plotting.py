"""Small plotting boundary shared by the paper smoke experiments."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, Sequence, TypeVar


Item = TypeVar("Item")


def select_shard(items: Iterable[Item], shard: tuple[int, int]) -> Iterable[Item]:
    """Select a deterministic modulo shard without copying experiment logic."""

    index, count = shard
    if count < 1 or index < 0 or index >= count:
        raise ValueError("shard must satisfy 0 <= index < count")
    for item_index, item in enumerate(items):
        if item_index % count == index:
            yield item


def write_rows_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    """Write a non-empty homogeneous row sequence."""

    if not rows:
        raise ValueError("cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_rows_csv(path: Path) -> list[dict[str, str]]:
    """Read one shard CSV, rejecting empty or malformed results."""

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV has no header: {}".format(path))
        rows = list(reader)
    if not rows:
        raise ValueError("CSV has no result rows: {}".format(path))
    return rows


def merge_rows_csv(
    paths: Sequence[Path], *, expected_configurations: Sequence[Mapping[str, object]],
) -> list[dict[str, str]]:
    """Merge a complete shard set and reject missing/duplicate rows.

    The caller supplies the exact source-derived configuration grid. This
    catches a duplicated/mislabeled shard even when its measured values differ.
    """

    if not paths:
        raise ValueError("no shard CSVs were supplied")
    rows: list[dict[str, str]] = []
    header: tuple[str, ...] | None = None
    for path in paths:
        shard_rows = read_rows_csv(path)
        shard_header = tuple(shard_rows[0])
        if header is None:
            header = shard_header
        elif shard_header != header:
            raise ValueError("shard CSV headers differ: {}".format(path))
        rows.extend(shard_rows)
    expected_rows = len(expected_configurations)
    if len(rows) != expected_rows:
        raise ValueError(
            "expected {} complete-grid rows, found {}".format(expected_rows, len(rows))
        )
    if not expected_configurations:
        raise ValueError("expected configuration grid is empty")
    fields = tuple(expected_configurations[0])
    try:
        observed = {tuple(row[field] for field in fields) for row in rows}
    except KeyError as error:
        raise ValueError(
            "shard CSV is missing configuration field {}".format(error.args[0])
        ) from error
    expected = {
        tuple(str(configuration[field]) for field in fields)
        for configuration in expected_configurations
    }
    if len(observed) != len(rows):
        raise ValueError("shard CSVs contain duplicate configurations")
    if observed != expected:
        missing = len(expected - observed)
        unexpected = len(observed - expected)
        raise ValueError(
            "shard configuration grid mismatch ({} missing, {} unexpected)".format(
                missing, unexpected
            )
        )
    return rows


def save_series(
    path: Path,
    series: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> str:
    """Save one compact line plot and return its path."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
    for label, (x, y) in series.items():
        axis.plot(x, y, marker="o", label=label)
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if len(series) > 1:
        axis.legend(frameon=False)
    figure.savefig(path)
    plt.close(figure)
    return str(path)
