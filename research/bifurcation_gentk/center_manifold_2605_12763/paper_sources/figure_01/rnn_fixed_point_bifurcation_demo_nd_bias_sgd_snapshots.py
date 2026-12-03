import argparse
import json
import math
import os
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(x, **kwargs):
        return x


# ============================================================
# plotting defaults
# ============================================================


def set_mpl_defaults(fontsize: int = 13) -> None:
    import matplotlib as mpl
    plt.rc("font", size=fontsize)
    plt.rc("axes", titlesize=fontsize)
    plt.rc("axes", labelsize=fontsize)
    plt.rc("xtick", labelsize=fontsize - 1)
    plt.rc("ytick", labelsize=fontsize - 1)
    plt.rc("legend", fontsize=fontsize - 1)
    plt.rc("figure", titlesize=fontsize + 1)
    mpl.rcParams["mathtext.fontset"] = "cm"
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = "DejaVu Serif"
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42


# ============================================================
# nD RNN: h_{t+1} = W tanh(h_t) + b
# axes 0,1 are both the readin and readout axes.
# axes 2,...,n-1 are latent axes.
# ============================================================


def step_map(W: torch.Tensor, h: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
    y = torch.tanh(h) @ W.T
    if b is not None:
        y = y + b
    return y


def rollout(W: torch.Tensor, h0: torch.Tensor, T: int, b: Optional[torch.Tensor] = None) -> torch.Tensor:
    h = h0
    hs = []
    for _ in range(T):
        h = step_map(W, h, b=b)
        hs.append(h)
    return torch.stack(hs, dim=1)  # [B, T, n]


def map_np(W: np.ndarray, h: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    y = W @ np.tanh(h)
    if b is not None:
        y = y + b
    return y


def jacobian_at_fp(W_np: np.ndarray, h_fp: np.ndarray) -> np.ndarray:
    d = 1.0 - np.tanh(h_fp) ** 2
    return W_np @ np.diag(d)


def classify_fp(W_np: np.ndarray, h_fp: np.ndarray, tol: float = 5e-3) -> Dict:
    J = jacobian_at_fp(W_np, h_fp)
    eigvals = np.linalg.eigvals(J)
    radii = np.abs(eigvals)
    n_unstable = int(np.sum(radii > 1.0 + tol))
    n_marginal = int(np.sum(np.abs(radii - 1.0) <= tol))
    if n_unstable == 0 and n_marginal == 0:
        kind = "stable"
    elif n_unstable > 0 and n_marginal == 0:
        kind = "unstable"
    else:
        kind = "marginal"
    return {
        "kind": kind,
        "eigvals": eigvals,
        "spectral_radius": float(radii.max()),
        "n_unstable": n_unstable,
        "n_marginal": n_marginal,
    }


# ============================================================
# teacher construction: 2D teacher embedded in nD
# ============================================================


def make_teacher_four_stable_2d(a: float = 1.5, coupling: float = 0.08) -> np.ndarray:
    """
    2D teacher. For coupling=0, ±a e1 and ±a e2 are axis fixed points when
        a = g tanh(a)  =>  g = a / tanh(a).
    Small coupling breaks exact axis symmetry and typically induces saddles.
    """
    g = a / np.tanh(a)
    return np.array([[g, coupling], [coupling, g]], dtype=np.float64)


def make_teacher_four_stable_nd(
    n: int,
    a: float = 1.5,
    coupling: float = 0.08,
    latent_decay: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Embed the old 2D teacher in the first two coordinates.
    Latent coordinates are damped, so the teacher target mostly lives in axes 0,1.
    """
    assert n >= 2
    W = np.zeros((n, n), dtype=np.float64)
    W[:2, :2] = make_teacher_four_stable_2d(a=a, coupling=coupling)
    if n > 2:
        W[2:, 2:] = latent_decay * np.eye(n - 2)
    b = np.zeros(n, dtype=np.float64)
    return W, b


# ============================================================
# fixed point finder, now nD and bias-aware
# ============================================================


def deduplicate_points(points: List[np.ndarray], tol: float = 1e-3) -> List[np.ndarray]:
    uniq: List[np.ndarray] = []
    for p in points:
        if all(np.linalg.norm(p - q) >= tol for q in uniq):
            uniq.append(p)
    return uniq


def fixed_point_residual(W_np: np.ndarray, h: np.ndarray, b_np: Optional[np.ndarray] = None) -> float:
    return float(np.linalg.norm(map_np(W_np, h, b=b_np) - h))


def polish_fp_newton(
    W_np: np.ndarray,
    h0: np.ndarray,
    b_np: Optional[np.ndarray] = None,
    max_steps: int = 25,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, float, bool]:
    h = h0.astype(np.float64).copy()
    for _ in range(max_steps):
        r = map_np(W_np, h, b=b_np) - h
        nr = np.linalg.norm(r)
        if nr < tol:
            return h, float(nr), True
        J = jacobian_at_fp(W_np, h) - np.eye(len(h))
        try:
            delta = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return h, float(nr), False
        h = h + delta
        if np.linalg.norm(delta) < tol:
            r = map_np(W_np, h, b=b_np) - h
            nr = np.linalg.norm(r)
            return h, float(nr), nr < 1e-10
    r = map_np(W_np, h, b=b_np) - h
    nr = np.linalg.norm(r)
    return h, float(nr), nr < 1e-10


def make_fp_seeds(rng: np.random.Generator, n_seeds: int, n: int, box_radius: float) -> np.ndarray:
    seeds = rng.uniform(-box_radius, box_radius, size=(n_seeds, n)).astype(np.float64)
    # Bias seeds toward the readin/readout plane, because that is where the visible task lives.
    if n > 2:
        seeds[:, 2:] *= 0.15
    seeds[0] = 0.0
    if n_seeds > 4:
        seeds[1:5] = 0.0
        seeds[1, 0] = 1e-2
        seeds[2, 0] = -1e-2
        seeds[3, 1] = 1e-2
        seeds[4, 1] = -1e-2
    return seeds


def find_fixed_points_torch(
    W_np: np.ndarray,
    b_np: Optional[np.ndarray] = None,
    box_radius: float = 3.0,
    n_seeds: int = 512,
    refine_steps: int = 500,
    lr: float = 2e-2,
    residual_tol: float = 1e-8,
    dedup_tol: float = 5e-3,
    seed: int = 0,
) -> List[Dict]:
    """
    nD fixed-point finder.
    Stage 1: many-seed residual minimization.
    Stage 2: Newton polishing.
    Stage 3: strict residual filtering + dedup.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = W_np.shape[0]
    W = torch.tensor(W_np, dtype=torch.float64)
    b = torch.zeros(n, dtype=torch.float64) if b_np is None else torch.tensor(b_np, dtype=torch.float64)

    seeds = make_fp_seeds(rng, n_seeds=n_seeds, n=n, box_radius=box_radius)
    h = torch.tensor(seeds, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([h], lr=lr)

    for _ in range(refine_steps):
        opt.zero_grad()
        residual = step_map(W, h, b=b) - h
        loss = (residual ** 2).sum(dim=1).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        h_final = h.detach().cpu().numpy()
        residual = step_map(W, h.detach(), b=b).detach().cpu().numpy() - h_final
        residual_norm = np.linalg.norm(residual, axis=1)

    candidates = []
    for i in range(n_seeds):
        if residual_norm[i] < 1e-4:
            hp, rp, ok = polish_fp_newton(W_np, h_final[i], b_np=b_np)
            if ok and rp < residual_tol:
                candidates.append(hp)

    uniq = deduplicate_points(candidates, tol=dedup_tol)
    out: List[Dict] = []
    for p in uniq:
        rp = fixed_point_residual(W_np, p, b_np=b_np)
        if rp >= residual_tol:
            continue
        cls = classify_fp(W_np, p)
        out.append({"point": p, "residual": rp, **cls})
    return sorted(out, key=lambda d: (d["kind"], d["residual"], np.linalg.norm(d["point"])))


# ============================================================
# diagnostics
# ============================================================


def spectral_radius_np(W: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(W))))


def op_norm_np(W: np.ndarray) -> float:
    return float(np.linalg.svd(W, compute_uv=False)[0])


def top_masses_from_psd(A: np.ndarray) -> Tuple[float, float]:
    evals = np.linalg.eigvalsh(0.5 * (A + A.T))
    evals = np.maximum(evals, 0.0)
    s = evals.sum()
    if s <= 1e-12:
        return 0.0, 0.0
    evals = np.sort(evals)[::-1]
    return float(evals[0] / s), float(evals[:2].sum() / s)


def entropy_effective_rank(vals: np.ndarray, eps: float = 1e-12) -> float:
    vals = np.asarray(vals, dtype=float)
    vals = vals[vals > eps]
    if len(vals) == 0:
        return 0.0
    p = vals / vals.sum()
    H = -(p * np.log(p + eps)).sum()
    return float(np.exp(H))


def stable_rank(vals: np.ndarray, eps: float = 1e-12) -> float:
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return 0.0
    m = vals.max()
    if m < eps:
        return 0.0
    return float(vals.sum() / m)


def build_P_linearized(W_np: np.ndarray, T: int) -> np.ndarray:
    n = W_np.shape[0]
    P = np.zeros((T * n, T * n), dtype=np.float64)
    powers = [np.eye(n, dtype=np.float64)]
    for _ in range(1, T):
        powers.append(powers[-1] @ W_np)
    for t in range(T):
        for s in range(t + 1):
            P[t * n:(t + 1) * n, s * n:(s + 1) * n] = powers[t - s]
    return P


def compute_ntk_surrogate(W_np: np.ndarray, H_np: np.ndarray, T: int, include_bias_kernel: bool = True) -> Dict:
    """
    Same rough NTK diagnostic as before, now nD.
    Weight part: K_W approx (G_H \otimes I_n).
    Bias part: K_b approx (11^T \otimes I_n), since b hits every coordinate directly.
    """
    n = W_np.shape[0]
    P = build_P_linearized(W_np, T)
    Hmean = H_np.mean(axis=0)  # [T, n]
    G = Hmean @ Hmean.T
    if include_bias_kernel:
        G = G + np.ones((T, T), dtype=np.float64)
    K = np.kron(G, np.eye(n))
    Theta = P @ K @ P.T
    Theta = 0.5 * (Theta + Theta.T)

    sP = np.linalg.svd(P, compute_uv=False)
    evals = np.linalg.eigvalsh(Theta)
    evals = np.maximum(evals, 0.0)
    top1, top2 = top_masses_from_psd(Theta)
    return {
        "P_op": float(sP.max()),
        "P_erank": entropy_effective_rank(sP),
        "P_stable_rank": float((sP ** 2).sum() / (sP.max() ** 2 + 1e-12)),
        "Theta_op": float(evals.max()) if len(evals) else 0.0,
        "Theta_erank": entropy_effective_rank(evals),
        "Theta_stable_rank": stable_rank(evals),
        "top1": top1,
        "top2": top2,
    }


# ============================================================
# training experiment
# ============================================================


def make_contracting_student_init(n: int, scale: float = 0.65, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A = A / np.linalg.svd(A, compute_uv=False)[0]
    return scale * A


def make_h0_from_2d_inputs(x2: torch.Tensor, n: int, latent_noise: float = 0.0) -> torch.Tensor:
    """Put the 2D input into axes 0,1; remaining axes are latent state."""
    B = x2.shape[0]
    h0 = torch.zeros(B, n, dtype=x2.dtype, device=x2.device)
    h0[:, :2] = x2
    if n > 2 and latent_noise > 0:
        h0[:, 2:] = latent_noise * torch.randn(B, n - 2, dtype=x2.dtype, device=x2.device)
    return h0


def count_fp_types(fps: List[Dict]) -> Dict[str, int]:
    out = {"stable": 0, "unstable": 0, "marginal": 0}
    for fp in fps:
        out[fp["kind"]] += 1
    return out


def default_sparse_snapshots(steps: int) -> List[int]:
    """Sparse snapshots: enough to see formation without making training crawl."""
    candidates = [0, steps // 10, steps // 4, steps // 2, 3 * steps // 4, steps - 1]
    return sorted(set(int(s) for s in candidates if 0 <= s < steps))


def default_bifurcation_window_snapshots(
    steps: int,
    center: int = 5000,
    radius: int = 1400,
    stride: int = 100,
    extra: Optional[List[int]] = None,
) -> List[int]:
    """
    Dense snapshots around the expected bifurcation window, plus a few coarse
    before/after snapshots. The default seed tends to reorganize phase space
    around ~5k steps for lr=5e-3, so this is the useful mode for seeing FP birth.
    """
    stride = max(1, int(stride))
    lo = max(0, int(center - radius))
    hi = min(steps - 1, int(center + radius))

    zoom = list(range(lo, hi + 1, stride))
    coarse = [
        0,
        max(0, center - 3 * radius),
        max(0, center - 2 * radius),
        max(0, center - radius),
        min(steps - 1, center + radius),
        min(steps - 1, center + 2 * radius),
        min(steps - 1, center + 4 * radius),
        steps // 2,
        3 * steps // 4,
        steps - 1,
    ]
    if extra is not None:
        coarse.extend(extra)
    return sorted(set(int(s) for s in (coarse + zoom) if 0 <= s < steps))


def parse_snapshot_steps(s: Optional[str]) -> Optional[List[int]]:
    if s is None or s.strip() == "":
        return None
    return sorted(set(int(x.strip()) for x in s.split(",") if x.strip()))


def serialize_fps(fps: List[Dict]) -> List[Dict]:
    """Make fixed-point records JSON/torch-save friendly."""
    out = []
    for fp in fps:
        eig = np.asarray(fp["eigvals"])
        out.append({
            "kind": str(fp["kind"]),
            "point": np.asarray(fp["point"], dtype=np.float64),
            "residual": float(fp["residual"]),
            "spectral_radius": float(fp["spectral_radius"]),
            "n_unstable": int(fp["n_unstable"]),
            "n_marginal": int(fp["n_marginal"]),
            "eigvals_real": eig.real.astype(np.float64),
            "eigvals_imag": eig.imag.astype(np.float64),
        })
    return out


def write_snapshot_index_row(index_path: str, row: Dict) -> None:
    """Append one JSONL row with light metadata for quick later loading."""
    row_clean = {}
    for k, v in row.items():
        if isinstance(v, (np.floating, np.integer)):
            row_clean[k] = v.item()
        elif isinstance(v, float):
            row_clean[k] = float(v)
        elif isinstance(v, int):
            row_clean[k] = int(v)
        else:
            row_clean[k] = v
    with open(index_path, "a") as f:
        f.write(json.dumps(row_clean) + "\n")


def save_snapshot_checkpoint(
    snapshot_save_dir: str,
    step: int,
    W_np: np.ndarray,
    b_np: np.ndarray,
    fps: List[Dict],
    metrics: Dict,
) -> str:
    """
    Save the full model state at a phase-space snapshot.

    Each file is enough to reload the student map h -> W tanh(h) + b and its
    discovered fixed points. Static run context is saved separately once.
    """
    os.makedirs(snapshot_save_dir, exist_ok=True)
    counts = count_fp_types(fps)
    path = os.path.join(snapshot_save_dir, f"snapshot_step_{step:06d}.pt")
    payload = {
        "step": int(step),
        "W": torch.tensor(W_np, dtype=torch.float64),
        "b": torch.tensor(b_np, dtype=torch.float64),
        "fps": serialize_fps(fps),
        "counts": counts,
        "metrics": metrics,
    }
    torch.save(payload, path)

    index_row = {
        "step": int(step),
        "path": os.path.basename(path),
        "n_stable": counts["stable"],
        "n_unstable": counts["unstable"],
        "n_marginal": counts["marginal"],
        "loss": metrics.get("loss", float("nan")),
        "loss_readout": metrics.get("loss_readout", float("nan")),
        "rho": metrics.get("rho", float("nan")),
        "op_norm": metrics.get("op_norm", float("nan")),
        "bias_norm": metrics.get("bias_norm", float("nan")),
        "Theta_op": metrics.get("Theta_op", float("nan")),
        "Theta_erank": metrics.get("Theta_erank", float("nan")),
        "top1": metrics.get("top1", float("nan")),
        "top2": metrics.get("top2", float("nan")),
    }
    write_snapshot_index_row(os.path.join(snapshot_save_dir, "snapshot_index.jsonl"), index_row)
    return path


def run_experiment(
    n: int = 16,
    T: int = 25,
    batch_size: int = 256,
    steps: int = 1200,
    lr: float = 2e-3,
    seed: int = 0,
    teacher_a: float = 1.5,
    coupling: float = 0.08,
    latent_decay: float = 0.25,
    latent_h0_noise: float = 0.0,
    bias_lr_mult: float = 1.0,
    snapshot_steps: Optional[List[int]] = None,
    diag_every: int = 25,
    fp_count_every: int = 300,
    fp_count_n_seeds: int = 1024,
    fp_count_refine_steps: int = 600,
    snapshot_n_seeds: int = 1536,
    snapshot_refine_steps: int = 700,
    final_n_seeds: int = 2048,
    final_refine_steps: int = 900,
    use_tqdm: bool = True,
    snapshot_save_dir: Optional[str] = None,
) -> Dict:
    assert n >= 2
    torch.manual_seed(seed)
    np.random.seed(seed)

    W_teacher_np, b_teacher_np = make_teacher_four_stable_nd(n=n, a=teacher_a, coupling=coupling, latent_decay=latent_decay)
    W_teacher = torch.tensor(W_teacher_np, dtype=torch.float64)
    b_teacher = torch.tensor(b_teacher_np, dtype=torch.float64)

    W_init_np = make_contracting_student_init(n=n, scale=0.65, seed=seed + 17)
    b_init_np = np.zeros(n, dtype=np.float64)
    assert op_norm_np(W_init_np) < 1.0, "student init should be contracting"

    W = torch.tensor(W_init_np, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(b_init_np, dtype=torch.float64, requires_grad=True)

    x2 = torch.randn(batch_size, 2, dtype=torch.float64) * 0.8
    h0 = make_h0_from_2d_inputs(x2, n=n, latent_noise=latent_h0_noise)
    with torch.no_grad():
        H_teacher = rollout(W_teacher, h0, T, b=b_teacher)

    if snapshot_save_dir is not None:
        os.makedirs(snapshot_save_dir, exist_ok=True)
        index_path = os.path.join(snapshot_save_dir, "snapshot_index.jsonl")
        if os.path.exists(index_path):
            os.remove(index_path)
        torch.save({
            "n": int(n),
            "T": int(T),
            "batch_size": int(batch_size),
            "steps": int(steps),
            "lr": float(lr),
            "seed": int(seed),
            "teacher_a": float(teacher_a),
            "coupling": float(coupling),
            "latent_decay": float(latent_decay),
            "latent_h0_noise": float(latent_h0_noise),
            "optimizer": "SGD",
            "W_teacher": W_teacher.detach().cpu(),
            "b_teacher": b_teacher.detach().cpu(),
            "W_init": torch.tensor(W_init_np, dtype=torch.float64),
            "b_init": torch.tensor(b_init_np, dtype=torch.float64),
            "h0": h0.detach().cpu(),
            "H_teacher": H_teacher.detach().cpu(),
            "snapshot_steps": [int(s) for s in snapshot_steps] if snapshot_steps is not None else None,
        }, os.path.join(snapshot_save_dir, "run_context.pt"))

    # Vanilla SGD, not Adam. This matters if we want the run to reflect
    # gradient descent through the finite-width global-state NTK.
    opt = torch.optim.SGD([
        {"params": [W], "lr": lr},
        {"params": [b], "lr": lr * bias_lr_mult},
    ])

    if snapshot_steps is None:
        snapshot_steps = default_sparse_snapshots(steps)
    else:
        snapshot_steps = sorted(set(int(s) for s in snapshot_steps if 0 <= s < steps))

    diag_every = max(1, int(diag_every))
    fp_count_every = max(1, int(fp_count_every))
    last_diag = {"Theta_op": np.nan, "Theta_erank": np.nan, "Theta_stable_rank": np.nan, "top1": np.nan, "top2": np.nan}
    last_counts = {"stable": np.nan, "unstable": np.nan, "marginal": np.nan}

    hist = {
        "loss": [], "loss_readout": [], "loss_latent": [],
        "rho": [], "op_norm": [], "bias_norm": [],
        "Theta_op": [], "Theta_erank": [], "Theta_stable_rank": [], "top1": [], "top2": [],
        "n_stable": [], "n_unstable": [], "n_marginal": [],
        "snapshots": {},
    }

    iterator = tqdm(range(steps), desc="SGD training", disable=not use_tqdm)
    for step in iterator:
        opt.zero_grad()
        H = rollout(W, h0, T, b=b)

        # Main task: readout is first two coordinates only.
        loss_readout = torch.mean((H[:, :, :2] - H_teacher[:, :, :2]) ** 2)
        # Mild regularizer keeps latent axes from becoming an unobserved mess.
        loss_latent = torch.mean(H[:, :, 2:] ** 2) if n > 2 else torch.tensor(0.0, dtype=torch.float64)
        loss = loss_readout + 1e-3 * loss_latent
        loss.backward()
        opt.step()

        W_np = W.detach().cpu().numpy()
        b_np = b.detach().cpu().numpy()

        # Cheap diagnostics every step.
        hist["loss"].append(float(loss.item()))
        hist["loss_readout"].append(float(loss_readout.item()))
        hist["loss_latent"].append(float(loss_latent.item()))
        hist["rho"].append(spectral_radius_np(W_np))
        hist["op_norm"].append(op_norm_np(W_np))
        hist["bias_norm"].append(float(np.linalg.norm(b_np)))

        # Expensive NTK surrogate only periodically.
        if step % diag_every == 0 or step == steps - 1 or step in snapshot_steps:
            H_np = H.detach().cpu().numpy()
            last_diag = compute_ntk_surrogate(W_np, H_np, T, include_bias_kernel=True)
        hist["Theta_op"].append(last_diag["Theta_op"])
        hist["Theta_erank"].append(last_diag["Theta_erank"])
        hist["Theta_stable_rank"].append(last_diag["Theta_stable_rank"])
        hist["top1"].append(last_diag["top1"])
        hist["top2"].append(last_diag["top2"])

        # Fixed-point discovery is very expensive in nD.
        # If this is a snapshot step, do ONE precise snapshot search and reuse it
        # for the count. Otherwise, only run the count finder periodically.
        if step in snapshot_steps:
            fps = find_fixed_points_torch(
                W_np, b_np=b_np, seed=seed + step,
                n_seeds=snapshot_n_seeds, refine_steps=snapshot_refine_steps,
            )
            snap_metrics = {
                "loss": hist["loss"][-1],
                "loss_readout": hist["loss_readout"][-1],
                "loss_latent": hist["loss_latent"][-1],
                "rho": hist["rho"][-1],
                "op_norm": hist["op_norm"][-1],
                "bias_norm": hist["bias_norm"][-1],
                "Theta_op": last_diag["Theta_op"],
                "Theta_erank": last_diag["Theta_erank"],
                "Theta_stable_rank": last_diag["Theta_stable_rank"],
                "top1": last_diag["top1"],
                "top2": last_diag["top2"],
            }
            snapshot_path = None
            if snapshot_save_dir is not None:
                snapshot_path = save_snapshot_checkpoint(
                    snapshot_save_dir, step, W_np.copy(), b_np.copy(), fps, snap_metrics
                )
            hist["snapshots"][step] = {
                "W": W_np.copy(), "b": b_np.copy(), "fps": fps,
                "metrics": snap_metrics, "snapshot_path": snapshot_path,
            }
            last_counts = count_fp_types(fps)
        elif step % fp_count_every == 0 or step == steps - 1:
            fps_for_count = find_fixed_points_torch(
                W_np, b_np=b_np, seed=seed + 10000 + step,
                n_seeds=fp_count_n_seeds, refine_steps=fp_count_refine_steps,
            )
            last_counts = count_fp_types(fps_for_count)

        hist["n_stable"].append(last_counts["stable"])
        hist["n_unstable"].append(last_counts["unstable"])
        hist["n_marginal"].append(last_counts["marginal"])

        if use_tqdm and (step % max(1, steps // 200) == 0 or step == steps - 1):
            iterator.set_postfix({
                "loss": f"{hist['loss'][-1]:.3e}",
                "rho": f"{hist['rho'][-1]:.3f}",
                "||W||": f"{hist['op_norm'][-1]:.3f}",
                "||b||": f"{hist['bias_norm'][-1]:.3f}",
                "S/U": f"{last_counts['stable']}/{last_counts['unstable']}",
            })

    W_final_np = W.detach().cpu().numpy()
    b_final_np = b.detach().cpu().numpy()
    hist.update({
        "n": n,
        "teacher_W": W_teacher_np,
        "teacher_b": b_teacher_np,
        "student_W_init": W_init_np,
        "student_b_init": b_init_np,
        "student_W_final": W_final_np,
        "student_b_final": b_final_np,
        "teacher_fps": find_fixed_points_torch(W_teacher_np, b_np=b_teacher_np, seed=seed + 999, n_seeds=final_n_seeds, refine_steps=final_refine_steps),
        "student_fps_init": find_fixed_points_torch(W_init_np, b_np=b_init_np, seed=seed + 998, n_seeds=final_n_seeds, refine_steps=final_refine_steps),
        "student_fps_final": find_fixed_points_torch(W_final_np, b_np=b_final_np, seed=seed + 1000, n_seeds=final_n_seeds, refine_steps=final_refine_steps),
        "snapshot_steps": snapshot_steps,
        "teacher_a": teacher_a,
        "coupling": coupling,
        "T": T,
        "optimizer": "SGD",
        "lr": lr,
    })
    if snapshot_save_dir is not None:
        np.savez_compressed(
            os.path.join(snapshot_save_dir, "training_history.npz"),
            loss=np.asarray(hist["loss"]),
            loss_readout=np.asarray(hist["loss_readout"]),
            loss_latent=np.asarray(hist["loss_latent"]),
            rho=np.asarray(hist["rho"]),
            op_norm=np.asarray(hist["op_norm"]),
            bias_norm=np.asarray(hist["bias_norm"]),
            Theta_op=np.asarray(hist["Theta_op"]),
            Theta_erank=np.asarray(hist["Theta_erank"]),
            Theta_stable_rank=np.asarray(hist["Theta_stable_rank"]),
            top1=np.asarray(hist["top1"]),
            top2=np.asarray(hist["top2"]),
            n_stable=np.asarray(hist["n_stable"]),
            n_unstable=np.asarray(hist["n_unstable"]),
            n_marginal=np.asarray(hist["n_marginal"]),
            snapshot_steps=np.asarray(snapshot_steps, dtype=np.int64),
        )
        torch.save({
            "step": int(steps - 1),
            "W": torch.tensor(W_final_np, dtype=torch.float64),
            "b": torch.tensor(b_final_np, dtype=torch.float64),
            "teacher_fps": serialize_fps(hist["teacher_fps"]),
            "student_fps_init": serialize_fps(hist["student_fps_init"]),
            "student_fps_final": serialize_fps(hist["student_fps_final"]),
        }, os.path.join(snapshot_save_dir, "final_model_and_fps.pt"))
    return hist


# ============================================================
# plotting: show first two/readout axes, with latent axes set to zero for vector fields
# ============================================================


def vector_field_readout_plane(
    W_np: np.ndarray,
    b_np: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = W_np.shape[0]
    X, Y = np.meshgrid(xs, ys)
    U = np.zeros_like(X)
    V = np.zeros_like(Y)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            h = np.zeros(n, dtype=np.float64)
            h[0] = X[i, j]
            h[1] = Y[i, j]
            dh = map_np(W_np, h, b=b_np) - h
            U[i, j] = dh[0]
            V[i, j] = dh[1]
    return X, Y, U, V


def plot_fps(ax, fps: List[Dict]) -> None:
    for fp in fps:
        p = fp["point"]
        if fp["kind"] == "stable":
            marker, size = "o", 70
        elif fp["kind"] == "unstable":
            marker, size = "x", 85
        else:
            marker, size = "s", 60
        ax.scatter(p[0], p[1], marker=marker, s=size)


def plot_fp_panel(
    ax,
    W_np: np.ndarray,
    b_np: np.ndarray,
    fps: List[Dict],
    title: str,
    lim: float = 2.5,
) -> None:
    xs = np.linspace(-lim, lim, 37)
    ys = np.linspace(-lim, lim, 37)
    X, Y, U, V = vector_field_readout_plane(W_np, b_np, xs, ys)
    speed = np.sqrt(U ** 2 + V ** 2)
    lw = 0.5 + 1.2 * speed / (np.percentile(speed, 90) + 1e-12)
    ax.streamplot(X, Y, U, V, density=1.0, linewidth=lw)
    plot_fps(ax, fps)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel(r"readout/readin axis $h_1$")
    ax.set_ylabel(r"readout/readin axis $h_2$")


def plot_snapshot_fixed_points(results: Dict, outpath: Optional[str] = None, max_panels: Optional[int] = 36) -> None:
    steps = list(results["snapshot_steps"])
    if max_panels is not None and len(steps) > max_panels:
        idx = np.linspace(0, len(steps) - 1, max_panels).round().astype(int)
        steps = [steps[i] for i in sorted(set(idx.tolist()))]
    ncols = 3
    nrows = math.ceil(len(steps) / ncols)
    fig = plt.figure(figsize=(4.6 * ncols, 4.3 * nrows))
    for i, step in enumerate(steps, start=1):
        snap = results["snapshots"][step]
        ax = plt.subplot(nrows, ncols, i)
        plot_fp_panel(ax, snap["W"], snap["b"], snap["fps"], title=f"student step {step}")
        counts = count_fp_types(snap["fps"])
        ax.text(
            0.03, 0.03,
            f"S={counts['stable']} U={counts['unstable']} M={counts['marginal']}",
            transform=ax.transAxes,
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.2", alpha=0.15),
        )
    plt.tight_layout()
    if outpath:
        plt.savefig(outpath, bbox_inches="tight", dpi=180)


def plot_teacher_student_phase(results: Dict, outpath: Optional[str] = None) -> None:
    fig = plt.figure(figsize=(15, 4.8))
    ax = plt.subplot(1, 3, 1)
    plot_fp_panel(ax, results["student_W_init"], results["student_b_init"], results["student_fps_init"], "student phase space (init)")
    ax = plt.subplot(1, 3, 2)
    plot_fp_panel(ax, results["teacher_W"], results["teacher_b"], results["teacher_fps"], "teacher phase space")
    ax = plt.subplot(1, 3, 3)
    plot_fp_panel(ax, results["student_W_final"], results["student_b_final"], results["student_fps_final"], "student phase space (final)")
    plt.tight_layout()
    if outpath:
        plt.savefig(outpath, bbox_inches="tight", dpi=180)


def plot_training_curves(results: Dict, outpath: Optional[str] = None) -> None:
    fig = plt.figure(figsize=(13, 11))

    ax = plt.subplot(3, 2, 1)
    ax.plot(results["loss"], label="total")
    ax.plot(results["loss_readout"], label="readout")
    ax.set_yscale("log")
    ax.set_title("Loss")
    ax.set_xlabel("step")
    ax.legend()

    ax = plt.subplot(3, 2, 2)
    ax.plot(results["Theta_op"])
    ax.set_yscale("log")
    ax.set_title(r"NTK surrogate operator norm $\|\Theta\|_2$")
    ax.set_xlabel("step")

    ax = plt.subplot(3, 2, 3)
    ax.plot(results["Theta_erank"], label="effective rank")
    ax.plot(results["Theta_stable_rank"], label="stable rank")
    ax.set_title("NTK rank surrogates")
    ax.set_xlabel("step")
    ax.legend()

    ax = plt.subplot(3, 2, 4)
    ax.plot(results["rho"], label=r"$\rho(W)$")
    ax.plot(results["op_norm"], label=r"$\|W\|_2$")
    ax.axhline(1.0, linestyle="--")
    ax.set_title("Linear instability proxies")
    ax.set_xlabel("step")
    ax.legend()

    ax = plt.subplot(3, 2, 5)
    ax.plot(results["top1"], label="top-1 mass")
    ax.plot(results["top2"], label="top-2 mass")
    ax.set_title("NTK concentration")
    ax.set_xlabel("step")
    ax.legend()

    ax = plt.subplot(3, 2, 6)
    ax.plot(results["n_stable"], label="stable")
    ax.plot(results["n_unstable"], label="unstable")
    ax.plot(results["n_marginal"], label="marginal")
    ax.plot(results["bias_norm"], label=r"$\|b\|$", alpha=0.7)
    ax.set_title("Fixed points and learned bias")
    ax.set_xlabel("step")
    ax.legend()

    plt.tight_layout()
    if outpath:
        plt.savefig(outpath, bbox_inches="tight", dpi=180)


def plot_fixed_point_eigs(results: Dict, outpath: Optional[str] = None) -> None:
    steps = results["snapshot_steps"]
    fig = plt.figure(figsize=(11, 4.8))
    ax = plt.subplot(1, 1, 1)
    for step in steps:
        fps = results["snapshots"][step]["fps"]
        radii = [fp["spectral_radius"] for fp in fps]
        if not radii:
            continue
        x = np.full(len(radii), step)
        ax.scatter(x, radii, s=45)
    ax.axhline(1.0, linestyle="--")
    ax.set_title("Jacobian spectral radius at discovered fixed points")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$\rho(Df(h^\star))$")
    plt.tight_layout()
    if outpath:
        plt.savefig(outpath, bbox_inches="tight", dpi=180)


def summarize_fps(fps: List[Dict], max_dims: int = 6) -> str:
    chunks = []
    for fp in fps:
        p = fp["point"]
        p_short = np.round(p[:max_dims], 6)
        ev = np.round(fp["eigvals"], 6)
        chunks.append(
            f"{fp['kind']:>8}  point[:{max_dims}]={p_short.tolist()}  "
            f"residual={fp['residual']:.2e}  rhoJ={fp['spectral_radius']:.6f}  eig={ev.tolist()}"
        )
    return "\n".join(chunks)


def write_summary(results: Dict, outpath: str) -> None:
    with open(outpath, "w") as f:
        f.write(f"n = {results['n']}\n")
        f.write("Teacher W[:2,:2]\n")
        f.write(str(results["teacher_W"][:2, :2]))
        f.write("\n\nTeacher b\n")
        f.write(str(results["teacher_b"]))
        f.write("\n\nStudent init W[:4,:4]\n")
        f.write(str(results["student_W_init"][:4, :4]))
        f.write("\n\nStudent final W[:4,:4]\n")
        f.write(str(results["student_W_final"][:4, :4]))
        f.write("\n\nStudent final b\n")
        f.write(str(results["student_b_final"]))
        f.write("\n\nContraction / instability summary\n")
        f.write(f"init ||W||_2 = {op_norm_np(results['student_W_init']):.6f}, rho(W) = {spectral_radius_np(results['student_W_init']):.6f}\n")
        f.write(f"final ||W||_2 = {op_norm_np(results['student_W_final']):.6f}, rho(W) = {spectral_radius_np(results['student_W_final']):.6f}, ||b|| = {np.linalg.norm(results['student_b_final']):.6f}\n")
        f.write(f"teacher ||W||_2 = {op_norm_np(results['teacher_W']):.6f}, rho(W) = {spectral_radius_np(results['teacher_W']):.6f}\n")
        f.write("\nTeacher fixed points\n")
        f.write(summarize_fps(results["teacher_fps"]))
        f.write("\n\nStudent fixed points (init)\n")
        f.write(summarize_fps(results["student_fps_init"]))
        f.write("\n\nStudent fixed points (final)\n")
        f.write(summarize_fps(results["student_fps_final"]))


def run_and_save_demo(
    output_dir: str = ".",
    show_plots: bool = False,
    n: int = 16,
    steps: int = 35000,
    lr: float = 5e-3,
    diag_every: int = 50,
    fp_count_every: int = 1000,
    fp_count_n_seeds: int = 1024,
    fp_count_refine_steps: int = 600,
    snapshot_n_seeds: int = 2048,
    snapshot_refine_steps: int = 900,
    final_n_seeds: int = 3072,
    final_refine_steps: int = 1000,
    use_tqdm: bool = True,
    snapshot_mode: str = "bif_window",
    bif_center: int = 5000,
    bif_radius: int = 1400,
    bif_stride: int = 25,
    snapshot_steps_override: Optional[List[int]] = None,
    save_snapshot_models: bool = True,
    snapshot_save_dir: Optional[str] = None,
    max_plot_snapshots: Optional[int] = 36,
) -> Dict:
    set_mpl_defaults(14)
    os.makedirs(output_dir, exist_ok=True)

    if snapshot_steps_override is not None:
        snapshot_steps = sorted(set(int(s) for s in snapshot_steps_override if 0 <= s < steps))
    elif snapshot_mode == "sparse":
        snapshot_steps = default_sparse_snapshots(steps)
    elif snapshot_mode == "bif_window":
        snapshot_steps = default_bifurcation_window_snapshots(
            steps, center=bif_center, radius=bif_radius, stride=bif_stride
        )
    else:
        raise ValueError(f"unknown snapshot_mode={snapshot_mode!r}; use 'sparse' or 'bif_window'")

    print(f"Snapshot steps ({len(snapshot_steps)}): {snapshot_steps}")
    if snapshot_save_dir is None:
        snapshot_save_dir = os.path.join(output_dir, "model_snapshots")
    active_snapshot_save_dir = snapshot_save_dir if save_snapshot_models else None
    if active_snapshot_save_dir is not None:
        print(f"Saving model snapshots to: {active_snapshot_save_dir}")
    results = run_experiment(
        n=n,
        T=25,
        batch_size=256,
        steps=steps,
        lr=lr,
        seed=2,
        teacher_a=1.5,
        coupling=0.08,
        latent_decay=0.25,
        latent_h0_noise=0.0,
        bias_lr_mult=1.0,
        snapshot_steps=snapshot_steps,
        diag_every=diag_every,
        fp_count_every=fp_count_every,
        fp_count_n_seeds=fp_count_n_seeds,
        fp_count_refine_steps=fp_count_refine_steps,
        snapshot_n_seeds=snapshot_n_seeds,
        snapshot_refine_steps=snapshot_refine_steps,
        final_n_seeds=final_n_seeds,
        final_refine_steps=final_refine_steps,
        use_tqdm=use_tqdm,
        snapshot_save_dir=active_snapshot_save_dir,
    )

    plot_training_curves(results, outpath=os.path.join(output_dir, "training_curves.png"))
    plot_snapshot_fixed_points(results, outpath=os.path.join(output_dir, "student_fp_snapshots.png"), max_panels=max_plot_snapshots)
    plot_teacher_student_phase(results, outpath=os.path.join(output_dir, "teacher_student_phase.png"))
    plot_fixed_point_eigs(results, outpath=os.path.join(output_dir, "fp_jacobian_spectral_radii.png"))
    write_summary(results, os.path.join(output_dir, "fixed_point_summary.txt"))

    if show_plots:
        plt.show()
    else:
        plt.close("all")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--show", action="store_true", help="Call plt.show() at the end.")
    parser.add_argument("--n", type=int, default=16, help="Student/teacher hidden dimension. First two axes are readin/readout.")
    parser.add_argument("--steps", type=int, default=35000, help="Training steps. Default matches the long SGD run.")
    parser.add_argument("--lr", type=float, default=5e-3, help="Vanilla SGD learning rate.")
    parser.add_argument("--diag_every", type=int, default=50, help="Compute expensive NTK surrogate every k steps.")
    parser.add_argument("--fp_count_every", type=int, default=1000, help="Run precise fixed-point count every k steps outside snapshot windows.")
    parser.add_argument("--fp_count_n_seeds", type=int, default=1024, help="Seeds for sparse fixed-point counts.")
    parser.add_argument("--fp_count_refine_steps", type=int, default=600, help="Residual-minimization steps for sparse fixed-point counts.")
    parser.add_argument("--snapshot_n_seeds", type=int, default=2048, help="Seeds for snapshot fixed-point finder.")
    parser.add_argument("--snapshot_refine_steps", type=int, default=900, help="Residual-minimization steps for snapshot fixed-point finder.")
    parser.add_argument("--final_n_seeds", type=int, default=3072, help="Seeds for final/init/teacher fixed-point finder.")
    parser.add_argument("--final_refine_steps", type=int, default=1000, help="Residual-minimization steps for final/init/teacher fixed-point finder.")
    parser.add_argument("--snapshot_mode", type=str, default="bif_window", choices=["sparse", "bif_window"], help="Snapshot schedule.")
    parser.add_argument("--bif_center", type=int, default=5000, help="Center of dense bifurcation snapshot window.")
    parser.add_argument("--bif_radius", type=int, default=1400, help="Half-width of dense bifurcation snapshot window.")
    parser.add_argument("--bif_stride", type=int, default=25, help="Stride between snapshots inside the dense bifurcation window. Also controls saved fine-grain model checkpoints.")
    parser.add_argument("--snapshot_steps", type=str, default=None, help="Optional comma-separated exact snapshot steps, overrides snapshot_mode.")
    parser.add_argument("--snapshot_save_dir", type=str, default=None, help="Directory for per-snapshot .pt model checkpoints. Default: output_dir/model_snapshots.")
    parser.add_argument("--no_save_snapshot_models", action="store_true", help="Disable saving per-snapshot model checkpoints.")
    parser.add_argument("--max_plot_snapshots", type=int, default=36, help="Max number of snapshot phase panels in the summary PNG. Models are still saved at every snapshot.")
    parser.add_argument("--no_tqdm", action="store_true", help="Disable tqdm progress bar.")
    args = parser.parse_args()

    results = run_and_save_demo(
        output_dir=args.output_dir,
        show_plots=args.show,
        n=args.n,
        steps=args.steps,
        lr=args.lr,
        diag_every=args.diag_every,
        fp_count_every=args.fp_count_every,
        fp_count_n_seeds=args.fp_count_n_seeds,
        fp_count_refine_steps=args.fp_count_refine_steps,
        snapshot_n_seeds=args.snapshot_n_seeds,
        snapshot_refine_steps=args.snapshot_refine_steps,
        final_n_seeds=args.final_n_seeds,
        final_refine_steps=args.final_refine_steps,
        use_tqdm=not args.no_tqdm,
        snapshot_mode=args.snapshot_mode,
        bif_center=args.bif_center,
        bif_radius=args.bif_radius,
        bif_stride=args.bif_stride,
        snapshot_steps_override=parse_snapshot_steps(args.snapshot_steps),
        save_snapshot_models=not args.no_save_snapshot_models,
        snapshot_save_dir=args.snapshot_save_dir,
        max_plot_snapshots=args.max_plot_snapshots,
    )
    print("n:", results["n"])
    print("Teacher W[:2,:2]:\n", results["teacher_W"][:2, :2])
    print("Initial student W[:4,:4]:\n", results["student_W_init"][:4, :4])
    print("Final student W[:4,:4]:\n", results["student_W_final"][:4, :4])
    print("Final student b:\n", results["student_b_final"])
    print("\nTeacher fixed points:")
    print(summarize_fps(results["teacher_fps"]))
    print("\nInitial student fixed points:")
    print(summarize_fps(results["student_fps_init"]))
    print("\nFinal student fixed points:")
    print(summarize_fps(results["student_fps_final"]))
