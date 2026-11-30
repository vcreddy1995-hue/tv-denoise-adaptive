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
    "modified": {"color": "#f47230", "marker": "s", "label": r"Modified ($\lambda=\kappa\hat{\sigma}$)"},
    "ablation": {"color": "#00b894", "marker": "^", "label": r"Ablation ($\lambda=\kappa\bar{\sigma}$, constant)"},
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
    "mathtext.default": "regular",
})
SIG_HAT, SIG_BAR = r"$\hat{\sigma}$", r"$\bar{\sigma}$"


def _plain_log_ticks(ax, axis="both"):
    """Plain decimal tick labels on log axes (no 10^x notation)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for name in (["x", "y"] if axis == "both" else [axis]):
        a = getattr(ax, f"{name}axis")
        a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        a.set_major_formatter(fmt)
        a.set_minor_formatter(NullFormatter())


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
            handles = ax.get_legend_handles_labels()
    fig.suptitle(f"Representative test image (seed {seed}): fixed λ over-smooths at low noise and "
                 f"under-smooths at high noise", fontsize=8.5, y=1.01)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    fig.legend(*handles, loc="upper center", bbox_to_anchor=(0.86, 0.02), ncol=3, fontsize=6.8,
               handlelength=1.8, columnspacing=1.0)
    _save(fig, out, "fig2_example")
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
                linestyle=(0, (4, 2)), label=rf"Ablation $\lambda=\kappa\bar{{\sigma}}$ = {tuning['kappa'] * tuning['sigma_bar']:.3f}")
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
    ax2.set_ylim(0, max(r["lam"] for r in mod) * 1.45)
    ax2.set_title("(b) Regularization weight chosen by each rule")
    ax2.legend(loc="upper left", fontsize=6.2)
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig1_overall")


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

    fig = plt.figure(figsize=(7.2, 3.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.5, wspace=0.45, top=0.86)
    tr = {v: r["texture_retention"] for v in ("baseline", "modified")
          for r in _by(test_rows, setting=setting, variant=v, seed=seed)}
    for j, (img, title) in enumerate([(clean, "Clean (24×24 crop)"), (noisy, f"Noisy σ={sg:.2f}"),
                                      (b.u, f"Baseline λ={b.lam:.3f}\nretained {tr['baseline']:.0%}"),
                                      (m.u, f"Modified λ={m.lam:.3f} ({SIG_HAT}={s_hat:.3f})\nretained {tr['modified']:.0%}")]):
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
    ax.set_ylabel(f"{SIG_HAT} / true σ")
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
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("ΔPSNR (dB, symlog)")
    ax.set_title("(c) Stress cases: modified minus …")
    h = [plt.Line2D([], [], color=STYLE["modified"]["color"], marker="s", linestyle="", label="… baseline"),
         plt.Line2D([], [], color=STYLE["ref_oracle_sigma"]["color"], marker="D", linestyle="",
                    label="… true-σ reference")]
    ax.legend(handles=h, loc="lower right", markerscale=0.7, handletextpad=0.2)
    fig.suptitle(f"Stress cases. Top: textured test image (seed {seed}, σ={sg:.2f}): TV erases fine texture, "
                 f"and an inflated {SIG_HAT} makes λ larger", fontsize=8.5, y=0.995)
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
    cap = cfg["solver"]["max_iter"]
    ax.axhline(cap, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.set_ylim(0, cap * 1.12)
    ax.set_ylabel("iterations to rel. gap ≤ 1e-4")
    ax.set_title("(a) Iterations per test image\n(bar: median; dashed: cap)")
    h = [plt.Line2D([], [], color=STYLE[v]["color"], marker=STYLE[v]["marker"], linestyle="",
                    label=v.capitalize()) for v in ("baseline", "modified")]
    ax.legend(handles=h, loc="center right", bbox_to_anchor=(1.0, 0.62))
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
        _plain_log_ticks(ax, "y")
    if size_rows:
        ax = axes[2]
        px = np.array([r["pixels"] for r in size_rows])
        ti = np.array([r["per_iteration_s"] * 1e3 for r in size_rows])
        ax.loglog(px, ti, color=STYLE["baseline"]["color"], marker="o", markersize=5)
        ax.loglog(px, ti[0] * px / px[0], color=INK2, linewidth=1, linestyle=(0, (3, 2)),
                  label="∝ pixels")
        for p_, t_, r in zip(px, ti, size_rows):
            ax.annotate(f"{int(r['size'])}²", (p_, t_), textcoords="offset points", xytext=(-16, 4),
                        fontsize=6.5, color=INK2)
        ax.set_xlabel("pixels H·W")
        ax.set_ylabel("ms per iteration")
        ax.set_title("(c) Cost per iteration\nvs problem size")
        ax.legend(loc="upper left")
        _plain_log_ticks(ax)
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
               alpha=0.6, label="PSNR-optimal λ* (one dev image at one σ)")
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
    _plain_log_ticks(ax1)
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
        write_tables(cfg, out, tuning, test_rows, summary, fit)


# ------------------------------------------------------------------ LaTeX tables and macros


def _setting_keys(cfg):
    """Map setting names to letter-only suffixes usable in LaTeX macro names."""
    keys = {}
    for i, sg in enumerate(cfg["noise_levels"]):
        keys[f"sigma={sg:.2f}"] = "Main" + "ABCDEFG"[i]
    for j, sg in enumerate(cfg["stress"]["texture"]["sigmas"]):
        keys[f"texture sigma={sg:.2f}"] = "Tex" + "ABCDEFG"[j]
    keys[f"out-of-range sigma={cfg['stress']['extrapolation']['sigma']:.2f}"] = "Out"
    return keys


def _label(setting):
    if setting.startswith("texture"):
        return "texture, $\\sigma=" + setting.split("=")[1] + "$"
    if setting.startswith("out-of-range"):
        return "out of range, $\\sigma=" + setting.split("=")[1] + "$"
    return "$\\sigma=" + setting.split("=")[1] + "$"


def write_tables(cfg, out, tuning, test_rows, summary, fit):
    """Write tables/results_table.tex and tables/macros.tex from the saved results.

    The report \\input{}s these files, so no result number is typed into the report by hand.
    """
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    keys = _setting_keys(cfg)
    macros = {}

    def m(name, value):
        macros[name] = value

    def sgn(x, nd=2):
        return f"{x:+.{nd}f}"

    m("lamFixed", f"{tuning['lambda_fixed']:.3f}")
    m("kappaVal", f"{tuning['kappa']:.3f}")
    m("sigmaBar", f"{tuning['sigma_bar']:.3f}")
    m("lamAbl", f"{tuning['kappa'] * tuning['sigma_bar']:.3f}")
    m("nVal", str(tuning["validation_images"]))
    m("gridSize", str(tuning["grid_size"]["lambda"]))
    for i, (lev, lam) in enumerate(tuning["lambda_per_level_reference"].items()):
        m("lamLevel" + "ABCDEFG"[i], f"{lam:.3f}")
    if fit:
        m("fitSlope", f"{fit['slope']:.2f}")
        m("fitPref", f"{fit['prefactor']:.2f}")
        m("ratioMin", f"{fit['ratio_min']:.2f}")
        m("ratioMax", f"{fit['ratio_max']:.2f}")
        m("nFit", str(fit["n"]))

    lines, md = [], []
    for setting, k in keys.items():
        rows_s = [r for r in test_rows if r["setting"] == setting]
        if not rows_s:
            continue
        n = len({r["seed"] for r in rows_s})
        m("n" + k, str(n))
        med = lambda v, f: float(np.median([r[f] for r in rows_s if r["variant"] == v]))  # noqa: E731
        mean = lambda v, f: float(np.mean([r[f] for r in rows_s if r["variant"] == v]))  # noqa: E731
        m("psnrNoisy" + k, f"{mean('baseline', 'psnr_noisy'):.2f}")
        m("psnrBase" + k, f"{mean('baseline', 'psnr'):.2f}")
        m("psnrMod" + k, f"{mean('modified', 'psnr'):.2f}")
        m("itBase" + k, f"{med('baseline', 'iterations'):.0f}")
        m("itMod" + k, f"{med('modified', 'iterations'):.0f}")
        m("sigRatio" + k, f"{np.median([r['sigma_hat'] / r['sigma'] for r in rows_s if r['variant'] == 'modified']):.2f}")
        m("lamModMed" + k, f"{med('modified', 'lam'):.3f}")
        if setting.startswith("texture"):
            m("texBase" + k, f"{100 * mean('baseline', 'texture_retention'):.0f}")
            m("texMod" + k, f"{100 * mean('modified', 'texture_retention'):.0f}")
            m("texOra" + k, f"{100 * mean('ref_oracle_sigma', 'texture_retention'):.0f}")
        cells = {}
        for comp, tag in [("modified - baseline", "ModBase"), ("ablation - baseline", "AblBase"),
                          ("modified - ablation", "ModAbl"), ("ref_oracle_sigma - modified", "OraMod"),
                          ("ref_per_level - modified", "LvlMod")]:
            s = _summary(summary, setting, comp)
            if s is None:
                cells[tag] = "--"
                continue
            m("d" + tag + k, sgn(s["mean_diff"]))
            m("ci" + tag + k, f"[{sgn(s['ci_low'])}, {sgn(s['ci_high'])}]")
            m("wins" + tag + k, f"{s['wins']}/{s['n']}")
            m("p" + tag + k, f"{s['p_wilcoxon']:.1g}")
            cells[tag] = f"{sgn(s['mean_diff'])} [{sgn(s['ci_low'])}, {sgn(s['ci_high'])}]"
            cells[tag + "_mean"] = sgn(s["mean_diff"])
            for metric, mt in [("edge_mse", "Edge"), ("flat_mse", "Flat")]:
                se = _summary(summary, setting, comp, metric)
                if se is not None:
                    m("d" + mt + tag + k, f"{se['mean_diff'] * 1e3:+.2f}")
                    m("rel" + mt + tag + k, f"{100 * se['mean_diff'] / se['mean_old']:+.0f}")
        wins = macros.get("winsModBase" + k, "--")
        md.append(f"| {setting} | {macros['psnrNoisy' + k]} | {macros['psnrBase' + k]} | "
                  f"{macros['psnrMod' + k]} | {cells['ModBase']} | {wins} | {cells['AblBase']} | "
                  f"{cells['OraMod']} | {cells['LvlMod']} | {macros['itBase' + k]} / {macros['itMod' + k]} |")
        lines.append(f"{_label(setting)} & {macros['psnrNoisy' + k]} & {macros['psnrBase' + k]} & "
                     f"{macros['psnrMod' + k]} & {cells['ModBase']} & {wins} & "
                     f"{cells.get('AblBase_mean', '--')} & {cells.get('OraMod_mean', '--')} & "
                     f"{cells.get('LvlMod_mean', '--')} & {macros['itBase' + k]} / {macros['itMod' + k]} \\\\")
        if k == "Main" + "ABCDEFG"[len(cfg["noise_levels"]) - 1]:
            lines.append("\\midrule")

    table = [
        "% Generated by src/figures.py from summary.csv and test_cases.csv -- do not edit by hand.",
        "\\begin{tabular}{@{}lccc@{\\hspace{8pt}}cc@{\\hspace{8pt}}cccc@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{mean PSNR (dB)} & \\multicolumn{2}{c}{modified $-$ baseline} & "
        "\\multicolumn{3}{c}{mean $\\Delta$PSNR (dB)} & median \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}",
        "setting & noisy & base. & mod. & $\\Delta$PSNR [95\\% CI] & wins & abl.$-$base. & "
        "true-$\\sigma-$mod. & per-level$-$mod. & iterations b./m. \\\\",
        "\\midrule",
        *lines,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (tdir / "results_table.tex").write_text("\n".join(table) + "\n")
    md_head = [
        "<!-- Generated by src/figures.py from summary.csv and test_cases.csv; do not edit by hand. -->",
        "",
        f"Tuned on validation: baseline lambda = {macros['lamFixed']}, modified kappa = {macros['kappaVal']}, "
        f"ablation lambda = kappa * sigma_bar = {macros['lamAbl']}.",
        "Differences are paired per test image: mean [95% t-CI]. PSNR in dB, higher is better.",
        "",
        "| setting | noisy PSNR | baseline | modified | modified - baseline | wins | ablation - baseline "
        "| true-sigma ref - modified | per-level ref - modified | median iterations (base / mod) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    (tdir / "results_table.md").write_text("\n".join(md_head + md) + "\n")

    timing = _rows(out, "timing.csv")
    if timing:
        for i, sg in enumerate(cfg["noise_levels"]):
            for v, tag in [("baseline", "Base"), ("modified", "Mod")]:
                t = [r["median_s"] for r in timing if r["variant"] == v and r["sigma"] == sg]
                m("time" + tag + "Main" + "ABCDEFG"[i], f"{1e3 * np.median(t):.0f}")
    sz = _rows(out, "timing_size.csv")
    if sz:
        m("nsPerPixelIter", f"{sz[-1]['per_iteration_per_pixel_ns']:.0f}")
        m("sizeLargest", str(int(sz[-1]["size"])))
        m("msPerIterLargest", f"{1e3 * sz[-1]['per_iteration_s']:.2f}")
    p = out / "cap_check.json"
    if p.exists():
        cc = json.loads(p.read_text())
        m("capRuns", str(cc["capped_runs_in_test"]))
        m("capRechecked", str(cc["rechecked"]))
        if "max_abs_psnr_change_db" in cc:
            m("capMaxChange", f"{cc['max_abs_psnr_change_db']:.3f}")
            mant, ex = f"{cc['max_relative_gap_at_cap']:.1e}".split("e")
            m("capMaxRelGap", f"{mant}\\times10^{{{int(ex)}}}")
    p = out / "timing_sigma_estimate.json"
    if p.exists():
        m("sigmaCostUs", f"{1e6 * json.loads(p.read_text())['seconds_per_call']:.0f}")
    env = out / "environment.json"
    if env.exists():
        e = json.loads(env.read_text())
        m("envCpu", e["cpu"].replace("(R)", "").replace("(TM)", "").replace("@", "at"))
        m("envPython", e["python"])
        m("envNumpy", e["numpy"])
        commits = sorted({v["git_commit"][:10] for v in e.get("stages", {}).values()})
        m("envCommit", ", ".join(commits))

    text = ["% Generated by src/figures.py from the saved results -- do not edit by hand."]
    text += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (tdir / "macros.tex").write_text("\n".join(text) + "\n")
