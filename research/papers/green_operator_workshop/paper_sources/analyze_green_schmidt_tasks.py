"""Matrix-free Schmidt analysis of the empirical Green operator across tasks.

The conceptual matrix has rows (task, input, target time, source time) and
columns (hidden state i, hidden state j).  Only operator products and the
requested low-rank factors are materialized.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

HERE = Path(__file__).resolve().parent


def find_repo_root(start=HERE):
    for path in (start, *start.parents):
        if (path / "src/gentk/op_common.py").is_file():
            return path
    raise FileNotFoundError("Could not find the GeNTK repository root")


ROOT = find_repo_root()
for path in (HERE, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from .plot_utils import add_show_arg, close_or_show, configure_matplotlib
except ImportError:  # pragma: no cover - direct paper-script execution.
    from plot_utils import add_show_arg, close_or_show, configure_matplotlib

configure_matplotlib(matplotlib)
import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from . import task
    from .paper_helpers import (
        DEFAULT_CHECKPOINT,
        hidden_trajectory_constraint,
        infer_run_dir,
        load_checkpoint,
        rollout_hidden,
    )
except ImportError:  # pragma: no cover - direct paper-script execution.
    import task
    from paper_helpers import (
        DEFAULT_CHECKPOINT,
        hidden_trajectory_constraint,
        infer_run_dir,
        load_checkpoint,
        rollout_hidden,
    )

from gentk.op_common import IdentityOperator, LinearOperator


# Exact display labels used in the published epoch-normalized panels.  This
# small mapping replaces an import from an unrelated continuation experiment.
RULE_PRETTY = {
    "fdgo": "ReactPro",
    "reactgo": "GoPro",
    "delaygo": "MemoryPro",
    "fdanti": "ReactAnti",
    "reactanti": "GoAnti",
    "delayanti": "MemoryAnti",
    "delaydm1": "MemoryDM1",
    "delaydm2": "MemoryDM2",
    "contextdelaydm1": "ContextMemoryDM1",
    "contextdelaydm2": "ContextMemoryDM2",
    "multidelaydm": "MultiMemoryDM",
    "dmsgo": "DMS",
    "dmsnogo": "DMSNoGo",
    "dmcgo": "DMC",
    "dmcnogo": "DMCNoGo",
}


class GreenSchmidtOperator(LinearOperator):
    """M: R^(N x N) -> R^(task x batch x target x source).

    Each Green operator acts on [batch, time, hidden].  A spatial matrix is
    contracted against its time-to-time blocks using state-basis probes in
    bounded chunks.  The adjoint performs the exact reverse contraction.
    """

    _vmap = False  # Avoid nesting a mode vmap around state-basis probe vmaps.

    def __init__(self, greens, n_hidden, batch_size, time_steps, basis_chunk=32, time_stride=1,
                 time_indices_by_task=None):
        self.greens = list(greens)
        self.n_hidden = int(n_hidden)
        self.batch_size = int(batch_size)
        self.full_time_steps = int(time_steps) if np.isscalar(time_steps) else max(map(int, time_steps))
        if time_indices_by_task is None:
            self.time_indices = tuple(range(0, self.full_time_steps, int(time_stride)))
            if self.time_indices[-1] != self.full_time_steps - 1:
                self.time_indices += (self.full_time_steps - 1,)
            self.time_indices_by_task = [self.time_indices] * len(self.greens)
        else:
            self.time_indices_by_task = [tuple(map(int, x)) for x in time_indices_by_task]
            self.time_indices = tuple(range(len(self.time_indices_by_task[0])))
        self.time_steps = len(self.time_indices)
        self.pairs = tuple(
            (target_pos, source_pos)
            for target_pos, target in enumerate(self.time_indices)
            for source_pos, source in enumerate(self.time_indices)
            if target > source
        )
        self.basis_chunk = int(basis_chunk)
        dev = self.greens[0].dev
        super().__init__(
            (self.n_hidden, self.n_hidden),
            (len(self.greens), self.batch_size, len(self.pairs)),
            dev=dev,
            dtype=self.greens[0].dtype,
        )

    @property
    def device(self):
        return torch.device(self.dev)

    def _matvec_one(self, green, spatial, task_index):
        n, b, t = self.n_hidden, self.batch_size, int(green.shape_in.as_tuple()[1])
        result = spatial.new_zeros((b, len(self.pairs)))
        spatial_t = spatial.T.contiguous()
        indices = self.time_indices_by_task[task_index]
        for source_pos, source in enumerate(indices):
            if source < 0:
                continue
            pair_positions = [p for p, (tp, s) in enumerate(self.pairs)
                              if s == source_pos and indices[tp] >= 0 and indices[tp] > source]
            target_positions = [tp for tp, sp in self.pairs
                                if sp == source_pos and indices[tp] >= 0 and indices[tp] > source]
            if not pair_positions:
                continue
            actual_targets = torch.as_tensor([indices[tp] for tp in target_positions], device=spatial.device)
            for p0 in range(0, n, self.basis_chunk):
                p1 = min(n, p0 + self.basis_chunk)
                probes = spatial.new_zeros((p1 - p0, b, t, n))
                probes[:, :, source, :] = spatial_t[p0:p1, None, :]
                image = green.batched_call(probes)
                idx = torch.arange(p0, p1, device=spatial.device)
                local = torch.arange(p1 - p0, device=spatial.device)
                values = image[local, :, :, idx].sum(dim=0)
                result[:, pair_positions] += values[:, actual_targets]
        return result

    def _matvec(self, spatial):
        return torch.stack([self._matvec_one(g, spatial, i) for i, g in enumerate(self.greens)])

    def _rmatvec_one(self, green, coeff, task_index):
        n, b, t = self.n_hidden, self.batch_size, int(green.shape_in.as_tuple()[1])
        result = coeff.new_zeros((n, n))
        indices = self.time_indices_by_task[task_index]
        for source_pos, source in enumerate(indices):
            if source < 0:
                continue
            pair_positions = [p for p, (tp, s) in enumerate(self.pairs)
                              if s == source_pos and indices[tp] >= 0 and indices[tp] > source]
            target_positions = [tp for tp, sp in self.pairs
                                if sp == source_pos and indices[tp] >= 0 and indices[tp] > source]
            if not pair_positions:
                continue
            actual_targets = torch.as_tensor(
                [indices[tp] for tp in target_positions], device=coeff.device
            )
            for p0 in range(0, n, self.basis_chunk):
                p1 = min(n, p0 + self.basis_chunk)
                probes = coeff.new_zeros((p1 - p0, b, t, n))
                idx = torch.arange(p0, p1, device=coeff.device)
                local = torch.arange(p1 - p0, device=coeff.device)
                selected = coeff[:, pair_positions]
                probes[local[:, None], :, actual_targets[None, :], idx[:, None]] = selected.T.unsqueeze(0).expand(p1 - p0, -1, -1)
                preimage = green.batched_adjoint_call(probes)
                # preimage[p,b,source,j] = sum_t coeff[b,t,source] P[t,source]_[j,p]
                result[:, p0:p1] += preimage[:, :, source, :].sum(dim=1).T
        return result

    def _rmatvec(self, coeff):
        result = coeff.new_zeros((self.n_hidden, self.n_hidden))
        for i, (green, task_coeff) in enumerate(zip(self.greens, coeff)):
            result += self._rmatvec_one(green, task_coeff, i)
        return result


@torch.no_grad()
def randomized_svd(op, rank, oversample=4, power_iters=1, seed=0):
    """Randomized SVD using only batched calls to M and M*."""
    width = min(op.shape_in.numel(), rank + oversample)
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed)
    omega = torch.randn(
        (width, op.n_hidden, op.n_hidden), generator=gen, device=op.device
    )
    y = op.batched_call(omega).reshape(width, -1).T
    q = torch.linalg.qr(y, mode="reduced").Q
    for _ in range(power_iters):
        z = op.batched_adjoint_call(q.T.reshape(width, *op.shape_out.as_tuple()))
        zq = torch.linalg.qr(z.reshape(width, -1).T, mode="reduced").Q
        y = op.batched_call(zq.T.reshape(width, op.n_hidden, op.n_hidden)).reshape(width, -1).T
        q = torch.linalg.qr(y, mode="reduced").Q
    mtq = op.batched_adjoint_call(q.T.reshape(width, *op.shape_out.as_tuple()))
    small = mtq.reshape(width, -1)
    uhat, singular_values, vh = torch.linalg.svd(small, full_matrices=False)
    left = q @ uhat
    return singular_values[:rank], left[:, :rank], vh[:rank].reshape(rank, op.n_hidden, op.n_hidden)


@torch.no_grad()
def estimate_total_energy(op, probes, seed):
    if probes <= 0:
        return float("nan")
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 991)
    vals = []
    for _ in range(probes):
        z = torch.empty((op.n_hidden, op.n_hidden), device=op.device)
        z.bernoulli_(0.5, generator=gen).mul_(2).sub_(1)
        vals.append(op(z).square().sum())
    return float(torch.stack(vals).mean().cpu())


@torch.no_grad()
def validate_adjoint(op, seed=0):
    gen = torch.Generator(device=op.device)
    gen.manual_seed(seed + 17)
    x = torch.randn((op.n_hidden, op.n_hidden), generator=gen, device=op.device)
    y = torch.randn(op.shape_out.as_tuple(), generator=gen, device=op.device)
    lhs = torch.sum(op(x) * y)
    rhs = torch.sum(x * op.adjoint_call(y))
    scale = torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1.0)
    return float(((lhs - rhs).abs() / scale).cpu())


def collect_greens(model, hp, rules, batch_size, device, seed):
    records = []
    for index, rule in enumerate(rules):
        local_hp = dict(hp)
        local_hp["rng"] = np.random.RandomState(seed + 1009 * index)
        trial = task.generate_trials(rule, local_hp, "test", noise_on=False, batch_size=batch_size)
        # The legacy "test" generator uses its own angular grid and may ignore
        # batch_size.  Take a deterministic prefix so analysis cost is explicit.
        x_np = trial.x[:, :batch_size].astype("float32")
        h_np, x = rollout_hidden(model, x_np, device)
        records.append((rule, x, torch.as_tensor(h_np, device=device)))
    time_steps = min(int(x.shape[0]) for _, x, _ in records)
    greens = []
    for rule, x, h in records:
        constraint, primals = hidden_trajectory_constraint(model, h[:time_steps], x[:time_steps])
        greens.append(constraint.greens(primals, solver="neumann"))
    return greens, time_steps


def collect_epoch_normalized_greens(model, hp, rules, batch_size, device, seed, points_per_epoch):
    phase_names = ("fix1", "stim1", "delay1", "stim2", "delay2", "go1")
    greens, horizons, indices_by_task, epochs_by_task = [], [], [], []
    for index, rule in enumerate(rules):
        local_hp = dict(hp)
        local_hp["rng"] = np.random.RandomState(seed + 1009 * index)
        trial = task.generate_trials(rule, local_hp, "test", noise_on=False, batch_size=batch_size)
        x_np = trial.x[:, :batch_size].astype("float32")
        h_np, x = rollout_hidden(model, x_np, device)
        h = torch.as_tensor(h_np, device=device)
        constraint, primals = hidden_trajectory_constraint(model, h, x)
        greens.append(constraint.greens(primals, solver="neumann"))
        horizon = int(x.shape[0]); horizons.append(horizon); epochs_by_task.append(dict(trial.epochs))
        slots = []
        for phase in phase_names:
            if phase not in trial.epochs:
                slots.extend([-1] * points_per_epoch)
                continue
            start, stop = trial.epochs[phase]
            start = 0 if start is None else int(start)
            stop = horizon if stop is None else min(int(stop), horizon)
            vals = np.rint(np.linspace(start, max(start, stop - 1), points_per_epoch)).astype(int)
            slots.extend(vals.tolist())
        indices_by_task.append(slots)
    phase_labels = [f"{phase}:{j+1}" for phase in phase_names for j in range(points_per_epoch)]
    return greens, horizons, indices_by_task, epochs_by_task, phase_labels


@torch.no_grad()
def effective_rank_convergence(greens, sample_counts, repeats, seed):
    """Use op_common's matrix-free effective-rank and Hutch++ estimators.

    ``green.effrank`` is exactly tr(G)^2/tr(G^2), G=P P*, as implemented
    via ``gram()``, ``IdentityOperator``, and ``op_alignment`` in op_common.
    ``fro_norm`` uses the existing matrix-free Hutch++ trace estimator.
    """
    sample_counts = np.asarray(sample_counts, dtype=int)
    n_tasks = len(greens)
    estimates = np.empty((repeats, n_tasks, len(sample_counts)), dtype=np.float64)
    fro_sq = np.empty_like(estimates)
    gram_sq = np.empty_like(estimates)
    for repeat in range(repeats):
        for task_index, green in enumerate(greens):
            for j, count in enumerate(sample_counts):
                local_seed = seed + 100003 * repeat + 1009 * task_index + 17 * int(count)
                torch.manual_seed(local_seed)
                np.random.seed(local_seed % (2**32 - 1))
                estimates[repeat, task_index, j] = float(green.effrank(nsamp=int(count)))
                fro = float(green.fro_norm(nsamp=int(count)))
                fro_sq[repeat, task_index, j] = fro * fro
                # Recover tr(G^2) from r_eff=tr(G)^2/tr(G^2).
                gram_sq[repeat, task_index, j] = (fro**4) / max(estimates[repeat, task_index, j], 1e-30)
    return estimates, fro_sq, gram_sq


def plot_effective_rank(out_dir, sample_counts, estimates, fro_sq, rules, state_dimension, show):
    pretty = [RULE_PRETTY.get(r, task.display_name(r)) for r in rules]
    mean = estimates.mean(axis=0); std = estimates.std(axis=0)
    colors = plt.cm.tab20(np.linspace(0, 1, len(rules)))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for i, (label, color) in enumerate(zip(pretty, colors)):
        axes[0].errorbar(sample_counts, mean[i], yerr=std[i], marker="o", ms=3.5,
                         lw=1.25, capsize=2, color=color, label=label)
        axes[1].errorbar(sample_counts, mean[i] / state_dimension,
                         yerr=std[i] / state_dimension, marker="o", ms=3.5,
                         lw=1.25, capsize=2, color=color)
    axes[0].set(ylabel=r"$r_{eff}(P)=\mathrm{tr}(G)^2/\mathrm{tr}(G^2)$",
                title="Matrix-free Green effective rank")
    axes[1].set(ylabel="effective-rank fraction", title="Effective rank / ambient state-time dimension")
    for ax in axes:
        ax.set_xscale("log", base=2); ax.set_xlabel("probe count"); ax.set_xticks(sample_counts, sample_counts)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7, ncol=3, loc="best")
    savefig(fig, out_dir, "green_effective_rank_vs_nsamp", show)

    final = mean[:, -1]; order = np.argsort(final)
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    ax.barh(np.arange(len(rules)), final[order], xerr=std[order, -1], color=colors[order], capsize=3)
    ax.set(yticks=np.arange(len(rules)), yticklabels=np.asarray(pretty)[order],
           xlabel=r"$r_{eff}(P)$", title=f"Green effective rank ({sample_counts[-1]} probes)")
    ax.grid(axis="x", alpha=.25)
    savefig(fig, out_dir, "green_effective_rank_by_task", show)

    fro = np.sqrt(np.maximum(fro_sq, 0)).mean(axis=0)
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for i, (label, color) in enumerate(zip(pretty, colors)):
        ax.plot(sample_counts, fro[i], "o-", ms=3.5, lw=1.25, color=color, label=label)
    ax.set_xscale("log", base=2); ax.set_xticks(sample_counts, sample_counts)
    ax.set(xlabel="probe count", ylabel=r"estimated $\|P\|_F$", title="Green Frobenius-norm estimator convergence")
    ax.grid(alpha=.25); ax.legend(fontsize=7, ncol=3)
    savefig(fig, out_dir, "green_frobenius_vs_nsamp", show)


def savefig(fig, out_dir, stem, show):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=230, bbox_inches="tight")
    close_or_show(plt, fig)


def plot_results(out_dir, sigma, total_energy, spatial, coeff, fingerprints, rules, checkpoint, show):
    pretty = [RULE_PRETTY.get(r, task.display_name(r)) for r in rules]
    rank, n = spatial.shape[0], spatial.shape[1]
    retained = sigma**2
    denom = total_energy if np.isfinite(total_energy) and total_energy > 0 else retained.sum()
    cumulative = np.cumsum(retained) / max(denom, 1e-30)
    fp_centered = fingerprints - fingerprints.mean(axis=0, keepdims=True)
    emb_u, emb_s, _ = np.linalg.svd(fp_centered, full_matrices=False)
    embedding = emb_u[:, :2] * emb_s[:2]
    similarity = fingerprints @ fingerprints.T
    norms = np.linalg.norm(fingerprints, axis=1)
    similarity /= np.maximum(norms[:, None] * norms[None, :], 1e-12)
    deployment_features = (coeff * sigma[None, None, None, None, :]).mean(axis=1).reshape(len(rules), -1)
    deployment_features -= deployment_features.mean(axis=0, keepdims=True)
    dep_u, dep_s, _ = np.linalg.svd(deployment_features, full_matrices=False)
    deployment_embedding = dep_u[:, :2] * dep_s[:2]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes[0, 0].semilogy(np.arange(1, rank + 1), sigma, "o-", lw=2)
    axes[0, 0].set(xlabel="Schmidt mode", ylabel=r"$\sigma_k$", title="Green Schmidt spectrum")
    axes[0, 0].grid(alpha=.25)
    axes[0, 1].plot(np.arange(1, rank + 1), cumulative, "o-", lw=2)
    axes[0, 1].set(xlabel="Retained modes", ylabel="Cumulative total energy", ylim=(0, 1.03))
    im = axes[1, 0].imshow(fingerprints, aspect="auto", cmap="magma")
    axes[1, 0].set(yticks=np.arange(len(rules)), yticklabels=pretty,
                   xticks=np.arange(rank), xticklabels=np.arange(1, rank + 1),
                   xlabel="Motif", title="Normalized motif energies")
    fig.colorbar(im, ax=axes[1, 0], fraction=.04)
    axes[1, 1].scatter(embedding[:, 0], embedding[:, 1], c=np.arange(len(rules)), cmap="tab20", s=55)
    for xy, label in zip(embedding, pretty):
        axes[1, 1].annotate(label, xy, xytext=(4, 3), textcoords="offset points", fontsize=8)
    axes[1, 1].set(title="Task embedding from motif energies", xlabel="PC 1", ylabel="PC 2")
    axes[1, 1].axhline(0, color=".8", lw=.8); axes[1, 1].axvline(0, color=".8", lw=.8)
    fig.suptitle(f"Empirical Green-operator motifs — {Path(checkpoint).name}")
    savefig(fig, out_dir, "green_schmidt_dashboard", show)

    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    ax.semilogy(np.arange(1, rank + 1), sigma, "o-", color="#315a9a", lw=2.4, label=r"$\sigma_k$")
    ax2 = ax.twinx(); ax2.plot(np.arange(1, rank + 1), cumulative, "s--", color="#b7472a", lw=2, label="cumulative")
    ax.set(xlabel="Schmidt mode", ylabel=r"$\sigma_k$"); ax2.set(ylabel="Cumulative total energy", ylim=(0, 1.03))
    ax.grid(alpha=.25); ax.set_title("Schmidt spectrum and explained energy")
    savefig(fig, out_dir, "green_schmidt_spectrum", show)

    cols = min(4, rank); rows = int(np.ceil(rank / cols))
    lim = np.max(np.abs(spatial))
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.2 * rows), constrained_layout=True)
    for k, ax in enumerate(np.asarray(axes).reshape(-1)):
        if k >= rank: ax.axis("off"); continue
        im = ax.imshow(spatial[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(fr"$S_{{{k+1}}}$, $\sigma={sigma[k]:.3g}$"); ax.set_xlabel("state j"); ax.set_ylabel("state i")
    fig.colorbar(im, ax=np.asarray(axes).reshape(-1).tolist(), shrink=.75, label="operator weight")
    savefig(fig, out_dir, "green_schmidt_spatial_modes", show)

    coeff_rms = np.sqrt(np.mean(coeff**2, axis=(0, 1)))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.25 * rows), constrained_layout=True)
    for k, ax in enumerate(np.asarray(axes).reshape(-1)):
        if k >= rank: ax.axis("off"); continue
        im = ax.imshow(coeff_rms[:, :, k], origin="lower", aspect="auto", cmap="viridis")
        ax.set_title(fr"RMS $C_{{{k+1}}}(t,s)$"); ax.set_xlabel("source s"); ax.set_ylabel("target t")
        fig.colorbar(im, ax=ax, fraction=.045)
    savefig(fig, out_dir, "green_schmidt_coefficient_timepairs", show)

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    im = ax.imshow(fingerprints, aspect="auto", cmap="magma", vmin=0)
    ax.set(yticks=np.arange(len(rules)), yticklabels=pretty, xticks=np.arange(rank),
           xticklabels=[f"S{k+1}" for k in range(rank)], xlabel="Spatial motif", title="Task motif-energy fingerprints")
    fig.colorbar(im, ax=ax, label="normalized energy")
    savefig(fig, out_dir, "green_schmidt_task_fingerprints", show)

    fig, ax = plt.subplots(figsize=(9, 8), constrained_layout=True)
    im = ax.imshow(similarity, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set(xticks=np.arange(len(rules)), xticklabels=pretty, yticks=np.arange(len(rules)), yticklabels=pretty,
           title="Cosine similarity of task motif fingerprints")
    ax.tick_params(axis="x", rotation=65, labelsize=8); fig.colorbar(im, ax=ax, label="cosine similarity")
    savefig(fig, out_dir, "green_schmidt_task_similarity", show)

    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(embedding[:, 0], embedding[:, 1], c=np.arange(len(rules)), cmap="tab20", s=80, edgecolor="white")
    for xy, label in zip(embedding, pretty): ax.annotate(label, xy, xytext=(5, 4), textcoords="offset points")
    ax.set(title="15-task Green-motif embedding", xlabel="Fingerprint PC 1", ylabel="Fingerprint PC 2")
    ax.grid(alpha=.2)
    savefig(fig, out_dir, "green_schmidt_task_embedding", show)

    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.scatter(deployment_embedding[:, 0], deployment_embedding[:, 1],
               c=np.arange(len(rules)), cmap="tab20", s=80, edgecolor="white")
    for xy, label in zip(deployment_embedding, pretty):
        ax.annotate(label, xy, xytext=(5, 4), textcoords="offset points")
    ax.set(title=r"Task embedding from signed $\sigma_k C_k(t,s)$ deployment",
           xlabel="deployment PC 1", ylabel="deployment PC 2")
    ax.grid(alpha=.2)
    savefig(fig, out_dir, "green_schmidt_task_deployment_embedding", show)

    fig, axes = plt.subplots(5, 3, figsize=(13, 15), sharex=True, sharey=True, constrained_layout=True)
    for ax, label, values in zip(axes.flat, pretty, fingerprints):
        ax.bar(np.arange(1, rank + 1), values, color=plt.cm.viridis(np.linspace(.15, .9, rank)))
        ax.set_title(label); ax.grid(axis="y", alpha=.2)
    for ax in axes[-1]: ax.set_xlabel("motif k")
    for ax in axes[:, 0]: ax.set_ylabel("energy fraction")
    savefig(fig, out_dir, "green_schmidt_per_task_profiles", show)
    return embedding, deployment_embedding, similarity, cumulative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rules", default="all")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--oversample", type=int, default=4)
    parser.add_argument("--power-iters", type=int, default=1)
    parser.add_argument("--basis-chunk", type=int, default=32)
    parser.add_argument("--time-stride", type=int, default=5,
                        help="Use every nth source/target time in the Schmidt rows; effective-rank uses full P.")
    parser.add_argument("--epoch-normalized", action="store_true",
                        help="Sample semantic epochs separately, retain response, and mask absent epochs.")
    parser.add_argument("--points-per-epoch", type=int, default=3)
    parser.add_argument("--skip-effective-rank", action="store_true")
    parser.add_argument("--energy-probes", type=int, default=4)
    parser.add_argument("--rank-nsamples", default="3,6,12,24")
    parser.add_argument("--rank-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=8021)
    parser.add_argument("--skip-adjoint-check", action="store_true")
    add_show_arg(parser)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    _, hp, model = load_checkpoint(args.checkpoint, device)
    rules = list(task.rules_dict[hp.get("ruleset", "all")]) if args.rules == "all" else [x.strip() for x in args.rules.split(",") if x.strip()]
    if args.out_dir is None:
        args.out_dir = infer_run_dir(args.checkpoint) / "figures_green_schmidt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint: {args.checkpoint}\ndevice: {device}\nrules: {', '.join(rules)}", flush=True)
    phase_labels = None; epochs_by_task = None
    if args.epoch_normalized:
        greens, horizons, indices_by_task, epochs_by_task, phase_labels = collect_epoch_normalized_greens(
            model, hp, rules, args.batch_size, device, args.seed, args.points_per_epoch
        )
        time_steps = max(horizons)
        op = GreenSchmidtOperator(greens, model.n_hidden, args.batch_size, horizons, args.basis_chunk,
                                  time_indices_by_task=indices_by_task)
    else:
        greens, time_steps = collect_greens(model, hp, rules, args.batch_size, device, args.seed)
        horizons = [time_steps] * len(rules); indices_by_task = None
        op = GreenSchmidtOperator(greens, model.n_hidden, args.batch_size, time_steps, args.basis_chunk, args.time_stride)
    print(f"strictly causal conceptual M: rows={np.prod(op.shape_out.as_tuple()):,}, columns={model.n_hidden**2:,}; "
          f"full T={time_steps}, sampled T={op.time_steps}, stride={args.time_stride}", flush=True)
    rank_nsample = [int(x) for x in args.rank_nsamples.split(",") if x.strip()]
    if args.skip_effective_rank:
        print("skipping effective-rank sweep; starting Schmidt decomposition", flush=True)
    else:
        print(f"estimating per-task Green effective rank at nsamp={rank_nsample} ({args.rank_repeats} repeats)", flush=True)
        rank_estimates, rank_fro_sq, rank_gram_sq = effective_rank_convergence(
            greens, rank_nsample, args.rank_repeats, args.seed
        )
        plot_effective_rank(
            args.out_dir, rank_nsample, rank_estimates, rank_fro_sq, rules,
            args.batch_size * time_steps * model.n_hidden, args.show,
        )
        np.savez_compressed(
            args.out_dir / "green_effective_rank_convergence.npz",
            rules=np.array(rules, dtype=object), sample_counts=np.asarray(rank_nsample),
            effective_rank=rank_estimates, frobenius_squared=rank_fro_sq,
            gram_frobenius_squared=rank_gram_sq,
            ambient_dimension=args.batch_size * time_steps * model.n_hidden,
        )
        for stem in ("green_effective_rank_vs_nsamp", "green_effective_rank_by_task", "green_frobenius_vs_nsamp"):
            for ext in ("png", "pdf"):
                src = args.out_dir / f"{stem}.{ext}"
                src.replace(args.out_dir / f"{stem}_p.{ext}")
        propagated = [g - IdentityOperator(g.shape_in, dev=g.dev) for g in greens]
        print("estimating effective rank of propagated influence P-I", flush=True)
        residual_rank, residual_fro_sq, residual_gram_sq = effective_rank_convergence(
            propagated, rank_nsample, args.rank_repeats, args.seed + 500000
        )
        plot_effective_rank(
            args.out_dir, rank_nsample, residual_rank, residual_fro_sq, rules,
            args.batch_size * time_steps * model.n_hidden, args.show,
        )
        for stem in ("green_effective_rank_vs_nsamp", "green_effective_rank_by_task", "green_frobenius_vs_nsamp"):
            for ext in ("png", "pdf"):
                src = args.out_dir / f"{stem}.{ext}"
                src.replace(args.out_dir / f"{stem}_p_minus_i.{ext}")
        np.savez_compressed(
            args.out_dir / "green_effective_rank_convergence_p_minus_i.npz",
            rules=np.array(rules, dtype=object), sample_counts=np.asarray(rank_nsample),
            effective_rank=residual_rank, frobenius_squared=residual_fro_sq,
            gram_frobenius_squared=residual_gram_sq,
            ambient_dimension=args.batch_size * time_steps * model.n_hidden,
        )
        print("effective-rank convergence plots saved; starting Schmidt decomposition", flush=True)
    adjoint_error = float("nan") if args.skip_adjoint_check else validate_adjoint(op, args.seed)
    print(f"adjoint relative error: {adjoint_error:.3e}", flush=True)
    if np.isfinite(adjoint_error) and adjoint_error > 2e-4:
        raise RuntimeError(f"Green Schmidt adjoint check failed: {adjoint_error:.3e}")
    sigma_t, left_t, spatial_t = randomized_svd(op, args.rank, args.oversample, args.power_iters, args.seed)
    total_energy = estimate_total_energy(op, args.energy_probes, args.seed)
    sigma = sigma_t.cpu().numpy(); spatial = spatial_t.cpu().numpy()
    packed = left_t.T.reshape(args.rank, *op.shape_out.as_tuple()).permute(1, 2, 3, 0).cpu().numpy()
    coeff = np.zeros((len(rules), args.batch_size, op.time_steps, op.time_steps, args.rank), dtype=packed.dtype)
    for pair_index, (target_pos, source_pos) in enumerate(op.pairs):
        coeff[:, :, target_pos, source_pos, :] = packed[:, :, pair_index, :]
    energies = (sigma[None, None, :] ** 2) * np.sum(coeff**2, axis=(2, 3))
    task_energy = energies.sum(axis=1)
    fingerprints = task_energy / np.maximum(task_energy.sum(axis=1, keepdims=True), 1e-30)
    embedding, deployment_embedding, similarity, cumulative = plot_results(
        args.out_dir, sigma, total_energy, spatial, coeff, fingerprints, rules, args.checkpoint, args.show
    )
    np.savez_compressed(
        args.out_dir / "green_schmidt_results.npz", checkpoint=str(args.checkpoint), rules=np.array(rules, dtype=object),
        rule_names=np.array([RULE_PRETTY.get(r, task.display_name(r)) for r in rules], dtype=object), singular_values=sigma,
        cumulative_explained_energy=cumulative, estimated_total_energy=total_energy, spatial_modes=spatial,
        coefficients=coeff, motif_energies=energies, fingerprints=fingerprints, embedding=embedding,
        deployment_embedding=deployment_embedding,
        fingerprint_cosine_similarity=similarity, adjoint_relative_error=adjoint_error, time_steps=time_steps,
        batch_size=args.batch_size, seed=args.seed, time_indices=np.asarray(op.time_indices),
        time_indices_by_task=np.asarray(op.time_indices_by_task), phase_labels=np.asarray(phase_labels or [], dtype=object),
        horizons=np.asarray(horizons), epochs=np.asarray(epochs_by_task or [], dtype=object),
    )
    metadata = vars(args).copy(); metadata.update(time_steps=time_steps, n_hidden=model.n_hidden, adjoint_relative_error=adjoint_error)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in metadata.items()}
    (args.out_dir / "green_schmidt_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"saved results and plots: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
