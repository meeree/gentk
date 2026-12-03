import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
from plot_utils import add_show_arg, close_or_show, configure_matplotlib

configure_matplotlib(matplotlib)
import matplotlib.pyplot as plt
import numpy as np


RUN_DIR = Path(
    "examples/flexible_multitask_pytorch/runs/all_tasks_softplus_randortho_tfstyle_bs128_seed1"
)


def read_events(path):
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "lam": float(row["lam"]),
                    "name": row.get("name", "event"),
                    "detail": row.get("detail", ""),
                    "from_unstable": int(float(row.get("from_unstable", 0))),
                    "to_unstable": int(float(row.get("to_unstable", 0))),
                }
            )
    return rows


def cluster_events(events, tol=0.018):
    vals = sorted(ev["lam"] for ev in events if 0.0 <= ev["lam"] <= 1.0)
    clusters = []
    for x in vals:
        if not clusters or abs(x - clusters[-1][-1]) > tol:
            clusters.append([float(x)])
        else:
            clusters[-1].append(float(x))
    return [
        {
            "center": float(np.mean(xs)),
            "lo": float(min(xs)),
            "hi": float(max(xs)),
            "n": len(xs),
        }
        for xs in clusters
    ]


def plot_stability_branches(ax, lam, eig, branch, kind):
    colors = {"sink": "#2f855a", "marginal": "#d69e2e", "saddle": "#2b6cb0", "source": "#c53030"}
    linestyles = {"sink": "-", "marginal": ":", "saddle": "--", "source": "-."}
    labels = set()
    for b in np.unique(branch):
        idx = np.where(branch == b)[0]
        # Preserve continuation order; sorting by alpha destroys folds.
        if len(idx) < 2:
            continue
        start = 0
        for i in range(1, len(idx) + 1):
            if i == len(idx) or kind[idx[i]] != kind[idx[start]]:
                segment = idx[start:i]
                k = str(kind[segment[0]])
                label = k if k not in labels else None
                labels.add(k)
                ax.plot(
                    lam[segment],
                    eig[segment],
                    color=colors.get(k, "0.25"),
                    ls=linestyles.get(k, "-"),
                    lw=1.35,
                    alpha=0.36 if k != "marginal" else 0.48,
                    label=label,
                )
                start = i


def main():
    parser = argparse.ArgumentParser(description="MemoryPro bifurcation diagram over GeNTK amplification.")
    parser.add_argument(
        "--fp-npz",
        type=Path,
        default=RUN_DIR
        / "figures_fps_bifs"
        / "memory_context_backward_all_loopdetect"
        / "backward_branches.npz",
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=RUN_DIR
        / "figures_fps_bifs"
        / "memory_context_backward_all_loopdetect"
        / "backward_events.csv",
    )
    parser.add_argument(
        "--gentk-npz",
        type=Path,
        default=RUN_DIR
        / "figures_fps_bifs"
        / "memorypro_trajectory_theta_gain"
        / "memorypro_trajectory_theta_gain.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RUN_DIR / "figures_fps_bifs" / "memorypro_bifurcation_gentk_overlay",
    )
    parser.add_argument("--x-min", type=float, default=0.0)
    parser.add_argument("--x-max", type=float, default=1.0)
    add_show_arg(parser)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp = np.load(args.fp_npz, allow_pickle=True)
    keep = (fp["lam"].astype(float) >= 0.0) & (fp["lam"].astype(float) <= 1.0)
    lam = fp["lam"][keep].astype(float)
    branch = fp["fp_index"][keep].astype(int) if "fp_index" in fp.files else fp["branch"][keep].astype(int)
    kind = fp["kind"][keep].astype(str)
    eig = fp["max_abs_eig"][keep].astype(float)

    ntk = np.load(args.gentk_npz, allow_pickle=True)
    fixation_off = ntk["fixation_off"].astype(float)
    gentk = ntk["ntk_norm"].astype(float)
    peak_i = int(np.nanargmax(gentk))
    peak_alpha = float(fixation_off[peak_i])

    events = read_events(args.events_csv)
    event_clusters = cluster_events(events)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 15,
            "axes.titlesize": 17,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12,
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.8), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})
    ax = axes[0]
    for i, ev in enumerate(event_clusters):
        lo = ev["lo"] - 0.004
        hi = ev["hi"] + 0.004
        ax.axvspan(lo, hi, color="0.5", alpha=0.12, lw=0, label="fold events" if i == 0 else None)
        ax.axvline(ev["center"], color="0.25", lw=1.0, ls=":", alpha=0.70)
    plot_stability_branches(ax, lam, eig, branch, kind)
    ax.axhline(1.0, color="0.18", lw=1.15, ls="--", alpha=0.85, label="stability boundary")
    ax.axvline(peak_alpha, color="#c53030", lw=1.8, ls="--", alpha=0.9, label="GeNTK peak")
    ax.set_ylabel("max fixed-point |eigenvalue|")
    ax.set_title("MemoryPro memory-period continuation")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0.875, 1.035)
    ax.legend(frameon=False, loc="best", ncol=2)

    ax = axes[1]
    for ev in event_clusters:
        ax.axvspan(ev["lo"] - 0.004, ev["hi"] + 0.004, color="0.5", alpha=0.12, lw=0)
        ax.axvline(ev["center"], color="0.25", lw=1.0, ls=":", alpha=0.70)
    ax.plot(fixation_off, gentk, color="#c53030", lw=3.0)
    ax.fill_between(fixation_off, 0.0, gentk, color="#c53030", alpha=0.10)
    ax.axvline(peak_alpha, color="#c53030", lw=1.8, ls="--", alpha=0.9)
    ax.scatter([peak_alpha], [gentk[peak_i]], s=70, facecolor="white", edgecolor="#c53030", linewidth=2.0, zorder=3)
    ax.set_xlabel("fixation off interpolation")
    ax.set_ylabel(r"$\|\mathrm{GeNTK}\|_F$")
    ax.set_title("MemoryPro trajectory amplification")
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(args.x_min, args.x_max)
    fig.suptitle("MemoryPro bifurcations coincide with GeNTK amplification", fontsize=18, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"memorypro_bifurcation_gentk_overlay.{ext}", dpi=240, bbox_inches="tight")
    close_or_show(plt, fig)
    print(f"saved: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
