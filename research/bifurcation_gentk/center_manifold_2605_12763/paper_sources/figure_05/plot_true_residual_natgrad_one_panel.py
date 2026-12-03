"""Minimal paper panel for the matched trajectory-residual GN comparison."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

from continue_autonomous_joint_to_500k import load_history  # noqa: E402


ROOT = Path("data/paired_motifs_autonomous_ic_2d_n64_T32_seed0")
BASELINE = ROOT / "long_2m/equal_joint_continued_from_500k"
OUTPUT = (
    ROOT
    / "low_rank_natgrad"
    / "orbit_jaggedness_diagnostics"
    / "true_residual_natgrad"
)
STEM = "paper_true_residual_natgrad_one_panel"


def read_log(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True)
    return {name: np.atleast_1d(data[name]) for name in data.dtype.names}


def main() -> None:
    histories = {
        "SGD": load_history(BASELINE),
        "rank 1": read_log(OUTPUT / "rank_1" / "training_log.csv"),
        "rank 3": read_log(OUTPUT / "rank_3" / "training_log.csv"),
    }
    common_end = int(min(history["step"][-1] for history in histories.values()))

    colors = {"SGD": "#252525", "rank 1": "#7651A1", "rank 3": "#218C74"}
    widths = {"SGD": 2.25, "rank 1": 1.9, "rank 3": 2.15}
    zorders = {"SGD": 3, "rank 1": 2, "rank 3": 4}

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 12.5,
            "axes.labelsize": 13,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11.5,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "lines.solid_capstyle": "round",
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 3.55))
    for label, history in histories.items():
        keep = (history["step"] >= 100) & (history["step"] <= common_end)
        ax.plot(
            history["step"][keep],
            history["loss"][keep],
            color=colors[label],
            lw=widths[label],
            label=label,
            zorder=zorders[label],
        )

    ax.set_yscale("log")
    ax.set_xlim(0, common_end)
    ax.set_xlabel("training update")
    ax.set_ylabel("total MSE")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda value, _: "0" if value == 0 else f"{value / 1000:g}k")
    )
    ax.grid(color="#D0D0D0", alpha=0.27, lw=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=3, handlelength=2.4)
    fig.tight_layout(pad=0.45)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{STEM}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT / f"{STEM}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "task": "autonomous fixed-point/orbit task",
        "seed": 0,
        "metric": "full trajectory-residual Gauss-Newton",
        "conditions": ["SGD", "rank 1", "rank 3"],
        "displayed_common_horizon": common_end,
        "source_logs": {
            "SGD": str(BASELINE),
            "rank 1": str(OUTPUT / "rank_1" / "training_log.csv"),
            "rank 3": str(OUTPUT / "rank_3" / "training_log.csv"),
        },
        "figure": {
            "pdf": str(OUTPUT / f"{STEM}.pdf"),
            "png": str(OUTPUT / f"{STEM}.png"),
        },
    }
    (OUTPUT / f"{STEM}_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
