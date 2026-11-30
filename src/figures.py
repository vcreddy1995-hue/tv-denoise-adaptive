"""Figures, drawn from the saved CSV/JSON results (no numbers are typed in by hand).

The example panels re-run the two methods on the stated seeds with the saved tuned
parameters (tuning.json); everything is deterministic, so the panels match the CSV values.

Colour encodes the method and is never the only cue: every series also has its own marker
and a legend entry. Palette: reference categorical slots 1-3 (validated with the
dataviz palette checker; CVD-safe). References/oracles are grey and dashed.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .baseline import denoise_fixed  # noqa: E402
from .experiments import get_case, read_csv  # noqa: E402
from .modified import denoise_adaptive  # noqa: E402
from .metrics import psnr  # noqa: E402

STYLE = {
    "baseline": {"color": "#257de0", "marker": "o", "label": "Baseline (fixed λ)"},
    "modified": {"color": "#f47230", "marker": "s", "label": "Modified (λ = κ·σ̂)"},
    "ablation": {"color": "#00b894", "marker": "^", "label": "Ablation (λ = κ·σ̄, constant)"},
    "ref_oracle_sigma": {"color": "#666666", "marker": "D", "label": "Reference: κ·σ (true σ)"},
    "ref_per_level": {"color": "#999999", "marker": "v", "label": "Reference: λ tuned per level"},
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "figure.dpi": 100, "legend.frameon": False,
})


def _save(fig, out: Path, name: str) -> None:
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", bbox_inches="tight")
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _rows(out: Path, name: str):
    p = out / name
    return read_csv(p) if p.exists() else None


def _by(rows, **conds):
    return [r for r in rows if all(r[k] == v for k, v in conds.items())]


def _paired(rows, setting, new, old, metric="psnr"):
    a = {r["seed"]: r[metric] for r in _by(rows, setting=setting, variant=new)}
    b = {r["seed"]: r[metric] for r in _by(rows, setting=setting, variant=old)}
    seeds = sorted(set(a) & set(b))
    return seeds, np.array([a[s] - b[s] for s in seeds])


def _summary(summary, setting, comparison, metric="psnr"):
    for r in summary:
        if r["setting"] == setting and r["comparison"] == comparison and r["metric"] == metric:
            return r
    return None


def _strip(ax, x, values, style, offset=0.0, ci=None, mean=None, jitter_seed=0):
    rng = np.random.default_rng(jitter_seed)
    xs = x + offset + rng.uniform(-0.07, 0.07, size=len(values))
    ax.scatter(xs, values, s=10, color=style["color"], marker=style["marker"], alpha=0.45,
               linewidths=0, zorder=2)
    if mean is not None:
        ax.errorbar(x + offset + 0.17, mean, yerr=[[mean - ci[0]], [ci[1] - mean]], fmt=style["marker"],
                    color=style["color"], markersize=5, capsize=3, elinewidth=1.5,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3)


# ------------------------------------------------------------------ figure 1: example


def fig_example(cfg, out, tuning, test_rows):
    """Representative test image: the seed with the median dPSNR at the highest noise level."""
    hi = max(cfg["noise_levels"])
    setting = f"sigma={hi:.2f}"
    seeds, d = _paired(test_rows, setting, "modified", "baseline")
    seed = seeds[int(np.argsort(d)[len(d) // 2])]
    levels = [min(cfg["noise_levels"]), hi]
    fig, axes = plt.subplots(len(levels), 5, figsize=(7.2, 3.15),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.35]})
    for i, sg in enumerate(levels):
        clean, noisy, *_ = get_case("plain", seed, sg, cfg["image_size"])
        b = denoise_fixed(noisy, tuning["lambda_fixed"], **cfg["solver"])
        m, s_hat = denoise_adaptive(noisy, tuning["kappa"], **cfg["solver"])
        row = int(np.argmax(np.abs(np.diff(clean, axis=1)).sum(axis=1)))  # row crossing most edges
        panels = [(clean, "Clean"), (noisy, f"Noisy σ={sg:.2f}\n{psnr(noisy, clean):.1f} dB"),
                  (b.u, f"Baseline λ={b.lam:.3f}\n{psnr(b.u, clean):.1f} dB"),
                  (m.u, f"Modified λ={m.lam:.3f}\n{psnr(m.u, clean):.1f} dB")]
        for j, (img, title) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(title, fontsize=7.5)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j == 0:
                ax.axhline(row, color="#f2a600", linewidth=0.8, linestyle=(0, (3, 2)))
                ax.set_ylabel(f"σ = {sg:.2f}", fontsize=8)
        ax = axes[i, 4]
        x = np.arange(clean.shape[1])
        ax.plot(x, clean[row], color=INK, linewidth=1.2, label="Clean")
        ax.plot(x, b.u[row], color=STYLE["baseline"]["color"], linewidth=1.2, label="Baseline")
        ax.plot(x, m.u[row], color=STYLE["modified"]["color"], linewidth=1.2, linestyle=(0, (4, 1.5)),
                label="Modified")
        ax.set_xlim(0, clean.shape[1] - 1)
        ax.set_ylabel("intensity")
        ax.set_title(f"Profile along dashed row {row}", fontsize=7.5)
        if i == len(levels) - 1:
            ax.set_xlabel("column (pixel)")
        if i == 0:
            ax.legend(loc="upper right", fontsize=6.5, handlelength=1.6)
    fig.suptitle(f"Representative test image (seed {seed}): fixed λ over-smooths at low noise and "
                 f"under-smooths at high noise", fontsize=8.5, y=1.01)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    _save(fig, out, "fig1_example")
    return seed


# ------------------------------------------------------------------ figure 2: overall


def fig_overall(cfg, out, tuning, test_rows, summary, scaling_fit):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    settings = [f"sigma={sg:.2f}" for sg in cfg["noise_levels"]]
    for i, setting in enumerate(settings):
        for comp, off in [(("modified", "baseline"), -0.2), (("ablation", "baseline"), 0.2)]:
            _, d = _paired(test_rows, setting, *comp)
            s = _summary(summary, setting, f"{comp[0]} - {comp[1]}")
            _strip(ax1, i, d, STYLE[comp[0]], offset=off, ci=(s["ci_low"], s["ci_high"]),
                   mean=s["mean_diff"], jitter_seed=i)
    ax1.axhline(0, color=INK2, linewidth=0.8)
    ax1.set_xticks(range(len(settings)), [f"σ = {sg:.2f}" for sg in cfg["noise_levels"]])
    ax1.set_ylabel("ΔPSNR vs baseline (dB)")
    ax1.set_title("(a) Paired per-image differences, test set\n(dots: images; marker+bar: mean, 95% CI)")
    h = [plt.Line2D([], [], color=STYLE[v]["color"], marker=STYLE[v]["marker"], linestyle="",
                    label=lab) for v, lab in [("modified", "Modified − baseline"),
                                              ("ablation", "Ablation − baseline")]]
    ax1.legend(handles=h, loc="upper center")

    # (b) lambda actually used versus true sigma
    sig_all = sorted(set(cfg["noise_levels"]) | {cfg["stress"]["extrapolation"]["sigma"]})
    rows = [r for r in test_rows if not r["setting"].startswith("texture")]
    rng = np.random.default_rng(1)
    mod = [r for r in rows if r["variant"] == "modified"]
    ax2.scatter([r["sigma"] * (1 + rng.uniform(-0.04, 0.04)) for r in mod], [r["lam"] for r in mod],
                s=9, color=STYLE["modified"]["color"], marker="s", alpha=0.5, linewidths=0,
                label=STYLE["modified"]["label"])
    ax2.axhline(tuning["lambda_fixed"], color=STYLE["baseline"]["color"], linewidth=2,
                label=f"Baseline λ = {tuning['lambda_fixed']:.3f}")
    ax2.axhline(tuning["kappa"] * tuning["sigma_bar"], color=STYLE["ablation"]["color"], linewidth=2,
                linestyle=(0, (4, 2)), label=f"Ablation λ = κσ̄ = {tuning['kappa'] * tuning['sigma_bar']:.3f}")
    grid = np.linspace(min(sig_all) * 0.8, max(sig_all) * 1.05, 50)
    if scaling_fit:
        ax2.plot(grid, scaling_fit["prefactor"] * grid ** scaling_fit["slope"], color=INK2,
                 linewidth=1.2, linestyle=(0, (1, 1.5)),
                 label=f"Dev. study λ* ≈ {scaling_fit['prefactor']:.2f}·σ^{scaling_fit['slope']:.2f}")
    per = tuning["lambda_per_level_reference"]
    ax2.scatter([float(k) for k in per], list(per.values()), s=28, color=STYLE["ref_per_level"]["color"],
                marker="v", zorder=3, label="λ tuned per level (reference)")
    ax2.axvspan(max(cfg["noise_levels"]) * 1.15, max(sig_all) * 1.05, color="#f4f4f4", zorder=0)
    ax2.text(max(sig_all), 0.01, "outside\nvalidated\nrange", ha="right", va="bottom", fontsize=6.5,
             color=INK2)
    ax2.set_xlabel("true noise level σ")
    ax2.set_ylabel("λ used")
    ax2.set_xlim(grid[0], grid[-1])
    ax2.set_ylim(0, None)
    ax2.set_title("(b) Regularization weight chosen by each rule")
    ax2.legend(loc="upper left", fontsize=6.2)
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig2_overall")


# ------------------------------------------------------------------ figure 3: stress


def fig_stress(cfg, out, tuning, test_rows, summary):
    tx = cfg["stress"]["texture"]
    sg = max(tx["sigmas"])
    setting = f"texture sigma={sg:.2f}"
    seeds, d = _paired(test_rows, setting, "modified", "baseline")
    seed = seeds[int(np.argsort(d)[len(d) // 2])]
    clean, noisy, base, texture, mask = get_case("textured", seed, sg, cfg["image_size"], tx)
    b = denoise_fixed(noisy, tuning["lambda_fixed"], **cfg["solver"])
    m, s_hat = denoise_adaptive(noisy, tuning["kappa"], **cfg["solver"])
    rr, cc = np.where(mask)
    r0, c0 = rr.min(), cc.min()
    crop = (slice(r0, r0 + 24), slice(c0, c0 + 24))

    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.55, wspace=0.45)
    tr = {v: r["texture_retention"] for v in ("baseline", "modified")
          for r in _by(test_rows, setting=setting, variant=v, seed=seed)}
    for j, (img, title) in enumerate([(clean, "Clean (24×24 crop)"), (noisy, f"Noisy σ={sg:.2f}"),
                                      (b.u, f"Baseline λ={b.lam:.3f}\nretained {tr['baseline']:.0%}"),
                                      (m.u, f"Modified λ={m.lam:.3f} (σ̂={s_hat:.3f})\nretained {tr['modified']:.0%}")]):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img[crop], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=7.2)
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)

    # (b) sigma_hat / sigma: plain vs textured images
    ax = fig.add_subplot(gs[1, :2])
    groups = []
    for s in cfg["noise_levels"]:
        groups.append((f"plain\n{s:.2f}", _by(test_rows, setting=f"sigma={s:.2f}", variant="modified")))
    for s in tx["sigmas"]:
        groups.append((f"texture\n{s:.2f}", _by(test_rows, setting=f"texture sigma={s:.2f}", variant="modified")))
    for i, (lab, rows) in enumerate(groups):
        ratio = np.array([r["sigma_hat"] / r["sigma"] for r in rows])
        style = STYLE["modified"] if lab.startswith("texture") else STYLE["ref_oracle_sigma"]
        _strip(ax, i, ratio, style, jitter_seed=i)
        ax.plot([i - 0.2, i + 0.2], [np.median(ratio)] * 2, color=INK, linewidth=1.5)
    ax.axhline(1, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("σ̂ / true σ")
    ax.set_title("(b) Texture inflates the MAD noise estimate (bar: median)")

    # (c) dPSNR in the stress settings
    ax = fig.add_subplot(gs[1, 2:])
    stress_settings = [f"texture sigma={s:.2f}" for s in tx["sigmas"]]
    stress_settings.append(f"out-of-range sigma={cfg['stress']['extrapolation']['sigma']:.2f}")
    labels = [f"texture\nσ={s:.2f}" for s in tx["sigmas"]] + \
             [f"out of range\nσ={cfg['stress']['extrapolation']['sigma']:.2f}"]
    for i, st in enumerate(stress_settings):
        for comp, off, sty in [(("modified", "baseline"), -0.2, STYLE["modified"]),
                               (("modified", "ref_oracle_sigma"), 0.2, STYLE["ref_oracle_sigma"])]:
            _, dd = _paired(test_rows, st, *comp)
            s = _summary(summary, st, f"{comp[0]} - {comp[1]}")
            if s is None:  # summary stores (oracle - modified); flip sign
                s0 = _summary(summary, st, "ref_oracle_sigma - modified")
                s = {"mean_diff": -s0["mean_diff"], "ci_low": -s0["ci_high"], "ci_high": -s0["ci_low"]}
            _strip(ax, i, dd, sty, offset=off, ci=(s["ci_low"], s["ci_high"]), mean=s["mean_diff"],
                   jitter_seed=10 + i)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("ΔPSNR (dB, symlog)")
    ax.set_title("(c) Stress cases: modified minus …")
    h = [plt.Line2D([], [], color=STYLE["modified"]["color"], marker="s", linestyle="", label="… baseline"),
         plt.Line2D([], [], color=STYLE["ref_oracle_sigma"]["color"], marker="D", linestyle="",
                    label="… true-σ reference")]
    ax.legend(handles=h, loc="upper left")
    fig.suptitle(f"Stress cases. Top: textured test image (seed {seed}, σ={sg:.2f}); TV erases fine texture "
                 "and a biased σ̂ makes it worse", fontsize=8.5, y=0.99)
    _save(fig, out, "fig3_stress")


# ------------------------------------------------------------------ figure 4: cost


def fig_cost(cfg, out, test_rows):
    timing, size_rows = _rows(out, "timing.csv"), _rows(out, "timing_size.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    settings = [f"sigma={sg:.2f}" for sg in cfg["noise_levels"]]
    ax = axes[0]
    for i, st in enumerate(settings):
        for v, off in [("baseline", -0.2), ("modified", 0.2)]:
            it = np.array([r["iterations"] for r in _by(test_rows, setting=st, variant=v)])
            _strip(ax, i, it, STYLE[v], offset=off, jitter_seed=i)
            ax.plot([i + off - 0.15, i + off + 0.15], [np.median(it)] * 2, color=INK, linewidth=1.5)
    ax.set_xticks(range(len(settings)), [f"σ={sg:.2f}" for sg in cfg["noise_levels"]])
    ax.set_ylabel("iterations to rel. gap ≤ 1e-4")
    ax.set_title("(a) Iterations per test image\n(bar: median)")
    h = [plt.Line2D([], [], color=STYLE[v]["color"], marker=STYLE[v]["marker"], linestyle="",
                    label=v.capitalize()) for v in ("baseline", "modified")]
    ax.legend(handles=h, loc="upper left")
    if timing:
        ax = axes[1]
        for v, off in [("baseline", -0.12), ("modified", 0.12)]:
            for i, sg in enumerate(cfg["noise_levels"]):
                t = np.array([r["median_s"] * 1e3 for r in _by(timing, variant=v, sigma=sg)])
                ax.scatter(np.full(len(t), i + off), t, s=14, color=STYLE[v]["color"],
                           marker=STYLE[v]["marker"], alpha=0.7, linewidths=0)
        ax.set_xticks(range(len(cfg["noise_levels"])), [f"σ={sg:.2f}" for sg in cfg["noise_levels"]])
        ax.set_yscale("log")
        ax.set_ylabel("wall time per image (ms, log)")
        ax.set_title(f"(b) Runtime, {cfg['image_size']}×{cfg['image_size']}\n(median of repeats, after warm-up)")
    if size_rows:
        ax = axes[2]
        px = np.array([r["pixels"] for r in size_rows])
        ti = np.array([r["per_iteration_s"] * 1e3 for r in size_rows])
        ax.loglog(px, ti, color=STYLE["baseline"]["color"], marker="o", markersize=5)
        ax.loglog(px, ti[0] * px / px[0], color=INK2, linewidth=1, linestyle=(0, (3, 2)),
                  label="∝ pixels")
        for p_, t_, r in zip(px, ti, size_rows):
            ax.annotate(f"{int(r['size'])}²", (p_, t_), textcoords="offset points", xytext=(4, -9),
                        fontsize=6.5, color=INK2)
        ax.set_xlabel("pixels H·W")
        ax.set_ylabel("ms per iteration")
        ax.set_title("(c) Cost per iteration\nvs problem size")
        ax.legend(loc="upper left")
    fig.tight_layout(w_pad=1.2)
    _save(fig, out, "fig4_cost")


# ------------------------------------------------------------------ figure 5: dev study + convergence


def fig_dev(cfg, out):
    scal, conv = _rows(out, "scaling_dev.csv"), _rows(out, "convergence_dev.csv")
    fit_path = out / "scaling_fit.json"
    if not scal:
        return
    fit = json.loads(fit_path.read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    s = np.array([r["sigma"] for r in scal])
    lam = np.array([r["lam_opt"] for r in scal])
    ax1.loglog(s, lam, linestyle="", marker="o", markersize=4, color=STYLE["modified"]["color"],
               alpha=0.6, label="PSNR-optimal λ* (one dev image)")
    g = np.geomspace(s.min() * 0.9, s.max() * 1.1, 20)
    ax1.loglog(g, fit["prefactor"] * g ** fit["slope"], color=INK, linewidth=1.2,
               label=f"fit: λ* = {fit['prefactor']:.2f}·σ^{fit['slope']:.2f}")
    sm = np.median(s)
    lm = fit["prefactor"] * sm ** fit["slope"]
    ax1.loglog(g, lm * (g / sm) ** 2, color=INK2, linewidth=1, linestyle=(0, (3, 2)),
               label="slope 2 (λ ∝ σ², MAP with fixed α)")
    ax1.set_xlabel("noise level σ")
    ax1.set_ylabel("optimal λ*")
    ax1.set_title(f"(a) Development study ({fit['n']} image/σ pairs)")
    ax1.legend(loc="upper left", fontsize=6.5)
    if conv:
        for lam_v, col, ls in zip(sorted({r["lam"] for r in conv}), ["#257de0", "#f47230", "#00b894"],
                                  ["-", (0, (4, 1.5)), (0, (1, 1))]):
            rr = _by(conv, lam=lam_v)
            ax2.semilogy([r["iteration"] for r in rr], [r["relative_gap"] for r in rr], color=col,
                         linestyle=ls, linewidth=1.5, label=f"λ = {lam_v:.2f}")
        ax2.axhline(cfg["solver"]["rtol"], color=INK2, linewidth=0.8)
        ax2.text(ax2.get_xlim()[1], cfg["solver"]["rtol"], " stopping\n tolerance", va="center",
                 ha="left", fontsize=6.5, color=INK2)
        ax2.set_xlabel("iteration k")
        ax2.set_ylabel("relative duality gap G/F(u)")
        ax2.set_title(f"(b) Convergence certificate, σ = {conv[0]['sigma']:.2f}")
        ax2.legend(loc="upper right")
    fig.tight_layout(w_pad=2.0)
    _save(fig, out, "fig5_dev_scaling_convergence")


# ------------------------------------------------------------------ entry point


def make_all(cfg: dict, out: Path) -> None:
    tuning = json.loads((out / "tuning.json").read_text()) if (out / "tuning.json").exists() else None
    test_rows, summary = _rows(out, "test_cases.csv"), _rows(out, "summary.csv")
    fit = json.loads((out / "scaling_fit.json").read_text()) if (out / "scaling_fit.json").exists() else None
    fig_dev(cfg, out)
    if tuning and test_rows:
        fig_example(cfg, out, tuning, test_rows)
        fig_overall(cfg, out, tuning, test_rows, summary, fit)
        fig_stress(cfg, out, tuning, test_rows, summary)
        fig_cost(cfg, out, test_rows)
