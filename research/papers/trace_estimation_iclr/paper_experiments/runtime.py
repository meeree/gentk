"""Small timing helper shared by paper experiments."""

from __future__ import annotations

import time

import torch


def backend_record(device: torch.device):
    """Return the numerical backend identity recorded by raw campaigns."""

    record = {
        "type": device.type,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if device.type == "cuda":
        record["device_name"] = torch.cuda.get_device_name(device)
        record["capability"] = list(torch.cuda.get_device_capability(device))
    return record


def index_range(total: int, start, stop, label: str):
    """Return a validated half-open index range for resumable paper shards."""

    start = 0 if start is None else int(start)
    stop = total if stop is None else int(stop)
    if start < 0 or stop > total or start >= stop:
        raise ValueError(
            "invalid {} slice [{}:{}] for {} values".format(label, start, stop, total)
        )
    return range(start, stop)


def timed(call, device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = call()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return float(value), time.perf_counter() - start
