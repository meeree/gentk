import argparse

import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import FuncNorm
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from tqdm import tqdm
from common import set_mpl_defaults, annotate_subplots

T = 25
DIVERGENCE_THRESHOLD = 1e8
MODEL_SPECS = [
    ("pitchfork", r"Pitchfork: $\alpha_{t+1}=(1+\mu)\alpha_t-\alpha_t^3$", -2.0, 2.0, -2.0, 2.0, r"Initial Condition $\alpha_0$"),
    ("transcritical", r"Transcritical: $\alpha_{t+1}=(1+\mu)\alpha_t-\alpha_t^2$", -3.0, 3.0, -3.0, 3.0, r"Initial Condition $\alpha_0$"),
    ("saddle_node", r"Saddle-node: $\alpha_{t+1}=\alpha_t-\mu-\alpha_t^2$", -2.0, 2.0, -2.0, 3.0, r"Initial Condition $\alpha_0$"),
    ("flip", r"Flip: $\alpha_{t+1}=-(1+\mu)\alpha_t-\alpha_t^3$", -4.0, 1.0, -2.0, 2.0, r"initial condition $\alpha_0$"),
    ("neimark_sacker", r"Neimark-Sacker: $z_{t+1}=(1+\mu)e^{i\omega}z_t-|z_t|^2z_t$", -2.0, 1.0, 0., 1.5, r"Initial Radius $\alpha_0$"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="High-resolution d_mu trajectory-sensitivity comparison.")
    parser.add_argument("--ng", type=int, default=1536, help="mu-axis samples per panel")
    parser.add_argument("--nh", type=int, default=1536, help="initial-condition samples per panel")
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument(
        "--plotly-resolution",
        type=int,
        default=400,
        help="maximum display resolution for each interactive Plotly surface",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument("--output", default="bifurcation_dmu_alpha_summary_T25_highres.pdf")
    parser.add_argument(
        "--html-output",
        default="bifurcation_dmu_alpha_summary_T25_interactive.html",
        help="interactive five-panel Plotly output",
    )
    return parser.parse_args()


def choose_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def update_scalar(model, mu, alpha, sensitivity):
    if model == "pitchfork":
        next_sensitivity = alpha + (1.0 + mu - 3.0 * alpha.square()) * sensitivity
        next_alpha = (1.0 + mu) * alpha - alpha.pow(3)
    elif model == "transcritical":
        next_sensitivity = alpha + (1.0 + mu - 2.0 * alpha) * sensitivity
        next_alpha = (1.0 + mu) * alpha - alpha.square()
    elif model == "saddle_node":
        next_sensitivity = -1.0 + (1.0 - 2.0 * alpha) * sensitivity
        next_alpha = alpha - mu - alpha.square()
    elif model == "flip":
        next_sensitivity = -alpha + (-1.0 - mu - 3.0 * alpha.square()) * sensitivity
        next_alpha = -(1.0 + mu) * alpha - alpha.pow(3)
    else:
        raise ValueError(f"unknown scalar model: {model}")
    return next_alpha, next_sensitivity


def compute_scalar_landscape(model, mu_grid, init_grid, chunk_rows, device):
    mu = torch.as_tensor(mu_grid, dtype=torch.float64, device=device)[None, :]
    out = np.full((len(init_grid), len(mu_grid)), np.nan, dtype=np.float64)

    for start in tqdm(
        range(0, len(init_grid), chunk_rows),
        total=(len(init_grid) + chunk_rows - 1) // chunk_rows,
        desc=model,
        mininterval=2.0,
        unit="chunk",
        leave=False,
    ):
        stop = min(start + chunk_rows, len(init_grid))
        alpha = torch.as_tensor(init_grid[start:stop], dtype=torch.float64, device=device)[:, None]
        alpha = alpha.expand(-1, len(mu_grid)).clone()
        sensitivity = torch.zeros_like(alpha)
        norm_sq = torch.zeros_like(alpha)
        valid = torch.ones_like(alpha, dtype=torch.bool)

        for _ in range(T):
            safe_alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
            safe_s = torch.where(valid, sensitivity, torch.zeros_like(sensitivity))
            next_alpha, next_s = update_scalar(model, mu, safe_alpha, safe_s)
            next_valid = (
                valid
                & torch.isfinite(next_alpha)
                & torch.isfinite(next_s)
                & (next_alpha.abs() <= DIVERGENCE_THRESHOLD)
                & (next_s.abs() <= DIVERGENCE_THRESHOLD)
            )
            norm_sq += torch.where(next_valid, next_s.square(), torch.zeros_like(norm_sq))
            alpha = torch.where(next_valid, next_alpha, torch.full_like(next_alpha, torch.nan))
            sensitivity = torch.where(next_valid, next_s, torch.full_like(next_s, torch.nan))
            valid = next_valid

        norm = torch.sqrt(norm_sq)
        norm = torch.where(valid, norm, torch.full_like(norm, torch.nan))
        out[start:stop] = norm.cpu().numpy()

    return out


def compute_neimark_sacker_landscape(mu_grid, r0_grid, chunk_rows, device):
    mu = torch.as_tensor(mu_grid, dtype=torch.float64, device=device)[None, :]
    out = np.full((len(r0_grid), len(mu_grid)), np.nan, dtype=np.float64)
    theta = torch.tensor(np.pi / 4, dtype=torch.float64, device=device)
    cosine, sine = torch.cos(theta), torch.sin(theta)

    for start in tqdm(
        range(0, len(r0_grid), chunk_rows),
        total=(len(r0_grid) + chunk_rows - 1) // chunk_rows,
        desc="neimark_sacker",
        mininterval=2.0,
        unit="chunk",
        leave=False,
    ):
        stop = min(start + chunk_rows, len(r0_grid))
        x = torch.as_tensor(r0_grid[start:stop], dtype=torch.float64, device=device)[:, None]
        x = x.expand(-1, len(mu_grid)).clone()
        y = torch.zeros_like(x)
        sx, sy = torch.zeros_like(x), torch.zeros_like(x)
        norm_sq = torch.zeros_like(x)
        valid = torch.ones_like(x, dtype=torch.bool)

        for _ in range(T):
            safe_x = torch.where(valid, x, torch.zeros_like(x))
            safe_y = torch.where(valid, y, torch.zeros_like(y))
            safe_sx = torch.where(valid, sx, torch.zeros_like(sx))
            safe_sy = torch.where(valid, sy, torch.zeros_like(sy))
            radius_sq = safe_x.square() + safe_y.square()
            rotation_x = cosine * safe_x - sine * safe_y
            rotation_y = sine * safe_x + cosine * safe_y

            gain = 1.0 + mu
            j11 = gain * cosine - radius_sq - 2.0 * safe_x.square()
            j12 = -gain * sine - 2.0 * safe_x * safe_y
            j21 = gain * sine - 2.0 * safe_x * safe_y
            j22 = gain * cosine - radius_sq - 2.0 * safe_y.square()
            next_sx = rotation_x + j11 * safe_sx + j12 * safe_sy
            next_sy = rotation_y + j21 * safe_sx + j22 * safe_sy
            next_x = gain * rotation_x - radius_sq * safe_x
            next_y = gain * rotation_y - radius_sq * safe_y

            next_valid = (
                valid
                & torch.isfinite(next_x)
                & torch.isfinite(next_y)
                & torch.isfinite(next_sx)
                & torch.isfinite(next_sy)
                & (next_x.abs() <= DIVERGENCE_THRESHOLD)
                & (next_y.abs() <= DIVERGENCE_THRESHOLD)
                & (next_sx.abs() <= DIVERGENCE_THRESHOLD)
                & (next_sy.abs() <= DIVERGENCE_THRESHOLD)
            )
            norm_sq += torch.where(
                next_valid, next_sx.square() + next_sy.square(), torch.zeros_like(norm_sq)
            )
            x = torch.where(next_valid, next_x, torch.full_like(next_x, torch.nan))
            y = torch.where(next_valid, next_y, torch.full_like(next_y, torch.nan))
            sx = torch.where(next_valid, next_sx, torch.full_like(next_sx, torch.nan))
            sy = torch.where(next_valid, next_sy, torch.full_like(next_sy, torch.nan))
            valid = next_valid

        norm = torch.sqrt(norm_sq)
        norm = torch.where(valid, norm, torch.full_like(norm, torch.nan))
        out[start:stop] = norm.cpu().numpy()

    return out


def add_reference(ax, model):
    if model == "pitchfork":
        mu = np.linspace(-2.0, 2.0, 1000)
        mu_pos = mu[mu >= 0.0]
        branch = np.sqrt(mu_pos)
        ax.plot(mu, np.zeros_like(mu), color="white", linewidth=1.2, alpha=0.8)
        ax.plot(mu_pos, branch, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.plot(mu_pos, -branch, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
    elif model == "transcritical":
        mu = np.linspace(-3.0, 3.0, 500)
        ax.plot(mu, np.zeros_like(mu), color="white", linewidth=1.2, alpha=0.8)
        ax.plot(mu, mu, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
    elif model == "saddle_node":
        mu = np.linspace(-2.0, 0.0, 1000)
        branch = np.sqrt(-mu)
        ax.plot(mu, branch, color="white", linewidth=1.2, alpha=0.8)
        ax.plot(mu, -branch, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
    elif model == "flip":
        mu = np.linspace(-4.0, 1.0, 500)
        mu_neg = mu[mu <= 0.0]
        period_two = np.sqrt(-mu_neg)
        ax.plot(mu, np.zeros_like(mu), color="white", linewidth=1.2, alpha=0.8)
        ax.plot(mu_neg, period_two, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.plot(mu_neg, -period_two, color="white", linestyle="--", linewidth=1.1, alpha=0.8)
    else:
        ax.axvline(0.0, color="white", linestyle="--", linewidth=1.2, alpha=0.8)


def plotly_colorscale():
    cmap = colormaps["jet"]
    cmap.set_bad(cmap(1))
    return [
        [i / 255.0, "#%02x%02x%02x" % tuple((255 * np.asarray(cmap(i / 255.0)[:3])).astype(int))]
        for i in range(256)
    ]


def make_detail_log_norm(vmin, vmax):
    """Expand the 10^0 through 10^2 amplification band in color space."""
    log_vmin, log_vmax = np.log10(vmin), np.log10(vmax)
    log_knots = [log_vmin]
    color_knots = [0.0]
    if log_vmin < 0.0 < log_vmax:
        log_knots.append(0.0)
        color_knots.append(0.12)
    if log_vmin < 2.0 < log_vmax:
        log_knots.append(2.0)
        color_knots.append(0.82)
    log_knots.append(log_vmax)
    color_knots.append(1.0)
    log_knots = np.asarray(log_knots)
    color_knots = np.asarray(color_knots)

    def forward(values):
        data = np.ma.asarray(values)
        clipped = np.clip(data.filled(vmin), vmin, vmax)
        mapped = np.interp(np.log10(clipped), log_knots, color_knots)
        return np.ma.array(mapped, mask=np.ma.getmaskarray(data))

    def inverse(values):
        return 10.0 ** np.interp(values, color_knots, log_knots)

    return FuncNorm((forward, inverse), vmin=vmin, vmax=vmax, clip=True), log_knots, color_knots


def detail_color_coordinate(values, vmin, vmax, log_knots, color_knots):
    clipped = np.clip(values, vmin, vmax)
    return np.interp(np.log10(clipped), log_knots, color_knots)


def downsample_surface(mu_grid, init_grid, landscape, maximum_resolution):
    mu_indices = np.linspace(0, len(mu_grid) - 1, min(len(mu_grid), maximum_resolution), dtype=int)
    init_indices = np.linspace(0, len(init_grid) - 1, min(len(init_grid), maximum_resolution), dtype=int)
    return mu_grid[mu_indices], init_grid[init_indices], landscape[np.ix_(init_indices, mu_indices)]


def write_interactive_summary(results, vmin, vmax, log_knots, color_knots, args):
    subplot_titles = [title.split(":")[0] for _, title, *_ in results] + [""]
    figure = make_subplots(
        rows=2,
        cols=3,
        specs=[
            [{"type": "scene"}, {"type": "scene"}, {"type": "scene"}],
            [{"type": "scene"}, {"type": "scene"}, None],
        ],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.03,
        vertical_spacing=0.07,
    )
    colorscale = plotly_colorscale()
    positions = [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]

    for index, ((model, _, mu_grid, init_grid, init_label, landscape), (row, col)) in enumerate(
        zip(results, positions), start=1
    ):
        display_mu, display_init, display_landscape = downsample_surface(
            mu_grid, init_grid, landscape, args.plotly_resolution
        )
        valid = np.isfinite(display_landscape) & (display_landscape > 0.0)
        clipped = np.where(valid, np.clip(display_landscape, vmin, vmax), np.nan)
        log_landscape = np.log10(clipped)
        color_coordinate = np.where(
            valid,
            detail_color_coordinate(clipped, vmin, vmax, log_knots, color_knots),
            np.nan,
        )
        figure.add_trace(
            go.Surface(
                x=display_mu,
                y=display_init,
                z=log_landscape,
                surfacecolor=color_coordinate,
                colorscale=colorscale,
                cmin=0.0,
                cmax=1.0,
                showscale=index == 1,
                colorbar=dict(
                    title=dict(text="sensitivity (detail-weighted log)"),
                    x=1.01,
                    len=0.78,
                ),
                customdata=display_landscape,
                hovertemplate=(
                    "mu=%{x:.4f}<br>initial=%{y:.4f}<br>"
                    "sensitivity=%{customdata:.3e}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )
        scene_name = "scene" if index == 1 else f"scene{index}"
        figure.update_layout(
            **{
                scene_name: dict(
                    xaxis_title="mu",
                    yaxis_title=init_label.replace("$", ""),
                    zaxis_title="log10 sensitivity",
                    camera=dict(eye=dict(x=1.35, y=-1.35, z=1.15)),
                    aspectmode="manual",
                    aspectratio=dict(x=1.2, y=1.0, z=0.55),
                )
            }
        )

    figure.update_layout(
        title=dict(text=rf"Interactive parameter-sensitivity landscapes, T={T}", x=0.5),
        template="plotly_white",
        font=dict(size=14),
        margin=dict(l=0, r=80, t=70, b=0),
        height=1050,
    )
    figure.write_html(
        args.html_output,
        include_plotlyjs="cdn",
        full_html=True,
        config={"displaylogo": False, "responsive": True},
    )
    print(f"saved {args.html_output}")


def main():
    args = parse_args()
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
        }
    )
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"using device: {device}")

    results = []
    for model, title, mu_min, mu_max, init_min, init_max, init_label in tqdm(
        MODEL_SPECS, desc="models", unit="model"
    ):
        mu_grid = np.linspace(mu_min, mu_max, args.ng)
        init_grid = np.linspace(init_min, init_max, args.nh)
        if model == "neimark_sacker":
            landscape = compute_neimark_sacker_landscape(mu_grid, init_grid, args.chunk_rows, device)
        else:
            landscape = compute_scalar_landscape(model, mu_grid, init_grid, args.chunk_rows, device)
        results.append((model, title, mu_grid, init_grid, init_label, landscape))

    all_positive = np.concatenate(
        [landscape[np.isfinite(landscape) & (landscape > 0.0)] for *_, landscape in results]
    )
    vmin, vmax = np.nanpercentile(all_positive, [1, 99])
    vmin = max(vmin, 1e-12)
    vmax = max(vmax, vmin * np.e)
    norm, log_knots, color_knots = make_detail_log_norm(vmin, vmax)

    fig = plt.figure(figsize=(21, 13), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]
    for ax, (model, title, mu_grid, init_grid, init_label, landscape) in zip(axes, results):
        masked = np.ma.masked_where(~np.isfinite(landscape) | (landscape <= 0.0), landscape)
        cmap = colormaps["jet"]
        cmap.set_bad(cmap(1))
        image = ax.imshow(
            masked,
            origin="lower",
            extent=[mu_grid[0], mu_grid[-1], init_grid[0], init_grid[-1]],
            aspect="auto",
            cmap=cmap,
            norm=norm,
            interpolation="bilinear",
        )
        ax.axvline(0., color = 'green', alpha = .9, linewidth = 2, linestyle = 'dashed')
        add_reference(ax, model)
        ax.set_title(title)
        ax.set_xlabel(r"Bifurcation Parameter $\mu$")
        ax.set_ylabel(init_label)

    slice_ax = fig.add_subplot(grid[1, 2])
    slice_value = 0.001
    slice_markers = ["o", "s", "^", "D", "P"]
    slice_ax.set_facecolor("#ECECEC")
    slice_colors = ["#00E5FF", "#FFD166", "#FF5C8A", "#A7F432", "#C77DFF"]
    for marker, color, (model, title, mu_grid, init_grid, _, landscape) in zip(slice_markers, slice_colors, results):
        slice_index = int(np.argmin(np.abs(init_grid - slice_value)))
        sensitivity_slice = landscape[slice_index, :]
        valid_slice = np.isfinite(sensitivity_slice) & (sensitivity_slice > 0.0)
        slice_ax.semilogy(
            mu_grid[valid_slice],
            sensitivity_slice[valid_slice],
#            color=color,
            linewidth=2.5,
        #    marker=marker,
        #    markevery=max(1, len(mu_grid[valid_slice]) // 18),
        #    markerfacecolor="#000084",
        #    markeredgecolor="white",
        #    markersize=5,
            label=title.split(":")[0],
        )
    slice_ax.axvline(0.0, color="green", alpha=0.9, linewidth=2, linestyle="dashed")
    slice_ax.set_title(rf"Slices $\alpha_0 = 0.001$", color="black")
    slice_ax.set_xlabel(r"Bifurcation Parameter $\mu$", color="black")
    slice_ax.set_ylabel(r"Amplification $\|d_\mu \alpha\|$", color="black")
    slice_ax.tick_params(colors="black")
    for spine in slice_ax.spines.values():
        spine.set_color("black")
    slice_ax.grid(True, which="both", color="black", alpha=0.05)
    slice_ax.legend(
        fontsize=13,
        loc="best",
        ncol=2,
        facecolor="white",
        edgecolor="black",
        labelcolor="black",
    )

    annotate_subplots(fontsize = 16)

    cbar = fig.colorbar(image, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label(r"$\|d_\mu \alpha\|_2$", fontsize = 15)# = \sqrt{\sum_{t=1}^{T}\|\partial_\mu \mathrm{state}_t\|_2^2}$", fontsize=15)
    min_exponent = int(np.ceil(np.log10(vmin)))
    max_exponent = int(np.floor(np.log10(vmax)))
    tick_exponents = sorted(
        {min_exponent, 0, 1, 2, max_exponent}
        | set(range(3, max_exponent + 1, 2))
    )
    tick_exponents = [e for e in tick_exponents if min_exponent <= e <= max_exponent]
    cbar.set_ticks([10.0**e for e in tick_exponents])
    cbar.set_ticklabels([rf"$10^{{{e}}}$" for e in tick_exponents])
    fig.suptitle(rf"Total Parameter Sensitivity Across Bifurcations, $T={T}$", fontsize=18)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"saved {args.output}")
    plt.close(fig)
    write_interactive_summary(results, vmin, vmax, log_knots, color_knots, args)


if __name__ == "__main__":
    set_mpl_defaults(14)
    main()
