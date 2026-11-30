"""Experiment stages: data -> both methods -> metrics -> CSV files.

Every stage reads its settings from the JSON config and writes machine-readable CSV/JSON
into the configured output directory. Figures are produced afterwards from these files
(src/figures.py). Results do not depend on the number of worker processes, because every
case is generated from its own seed and solved independently.

Stages
------
scaling     development images only: PSNR-optimal lambda for each (seed, sigma).
validation  grid search: lambda for the baseline, kappa for the modified method.
test        final paired comparison on independent test seeds (3 noise levels).
stress      textured images (estimator bias) and an out-of-range noise level.
timing      serial runtime measurement with warm-up and repeats; per-iteration scaling.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .baseline import chambolle_tv, denoise_fixed
from .data import SPLITS, make_image, make_textured_image
from .metrics import edge_mask, mse, psnr, texture_retention
from .modified import denoise_adaptive, estimate_sigma
from .stats import paired_summary

# ------------------------------------------------------------------ helpers


def seeds_from(spec: dict) -> list[int]:
    """Config seed spec {"split": name, "count": n} -> first n seeds of that split."""
    seeds = SPLITS[spec["split"]]
    n = spec.get("count", len(seeds))
    if n > len(seeds):
        raise ValueError(f"split {spec['split']} has only {len(seeds)} seeds")
    return seeds[:n]


def log_grid(spec: dict) -> np.ndarray:
    """{"min": a, "max": b, "n": k} -> k log-spaced values from a to b."""
    return np.geomspace(spec["min"], spec["max"], spec["n"])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Read a CSV written by write_csv, converting numeric fields back to int/float."""
    def convert(v: str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v
    with open(path, newline="") as fh:
        return [{k: convert(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def run_parallel(func, jobs: list, workers: int) -> list:
    if workers <= 1:
        return [func(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(func, jobs, chunksize=max(1, len(jobs) // (8 * workers))))


def get_case(kind: str, seed: int, sigma: float, size: int, stress_cfg: dict | None = None):
    """Return (clean, noisy, base, texture, texture_mask) for one case.

    base is the clean image without texture (equal to clean for ordinary images).
    """
    if kind == "textured":
        s = stress_cfg or {}
        clean, noisy, mask, texture = make_textured_image(
            seed, size=size, sigma=sigma, cell=s.get("cell", 2),
            amplitude=s.get("amplitude", 0.2), region_frac=s.get("region_frac", 0.6))
        return clean, noisy, clean - texture, texture, mask
    clean, noisy = make_image(seed, size=size, sigma=sigma)
    return clean, noisy, clean, None, None


def environment_info(config_path: str) -> dict:
    """Versions, hardware and git state, saved next to the results."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return "unavailable"
    import matplotlib
    import scipy
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "config": config_path,
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain") not in ("", "unavailable"),
    }


# ------------------------------------------------------------------ stage: scaling (dev)


def _scaling_job(args):
    seed, sigma, size, solver, bounds, xatol = args
    clean, noisy = make_image(seed, size=size, sigma=sigma)

    def neg_psnr(log_lam):
        return -psnr(chambolle_tv(noisy, float(np.exp(log_lam)), **solver).u, clean)

    opt = minimize_scalar(neg_psnr, bounds=(np.log(bounds[0]), np.log(bounds[1])),
                          method="bounded", options={"xatol": xatol})
    lam = float(np.exp(opt.x))
    return {"seed": seed, "sigma": sigma, "sigma_hat": estimate_sigma(noisy),
            "lam_opt": lam, "ratio_lam_over_sigma": lam / sigma, "psnr_opt": -float(opt.fun),
            "evaluations": int(opt.nfev)}


def stage_scaling(cfg: dict, out: Path, workers: int) -> dict:
    sc = cfg["scaling"]
    jobs = [(s, sg, cfg["image_size"], cfg["solver"], sc["lambda_bounds"], sc["xatol"])
            for s in seeds_from(sc["seeds"]) for sg in sc["sigmas"]]
    rows = run_parallel(_scaling_job, jobs, workers)
    write_csv(out / "scaling_dev.csv", rows)
    s = np.log([r["sigma"] for r in rows])
    lam = np.log([r["lam_opt"] for r in rows])
    slope, intercept = np.polyfit(s, lam, 1)
    fit = {"slope": float(slope), "prefactor": float(np.exp(intercept)),
           "ratio_min": float(min(r["ratio_lam_over_sigma"] for r in rows)),
           "ratio_max": float(max(r["ratio_lam_over_sigma"] for r in rows)), "n": len(rows)}
    (out / "scaling_fit.json").write_text(json.dumps(fit, indent=2))

    # convergence evidence: relative duality gap G/F(u) along the iterations
    conv = sc.get("convergence")
    if conv:
        seed0 = seeds_from(sc["seeds"])[0]
        _, noisy = make_image(seed0, size=cfg["image_size"], sigma=conv["sigma"])
        rows = []
        for lam in conv["lambdas"]:
            res = chambolle_tv(noisy, lam, tau=cfg["solver"]["tau"], rtol=0.0,
                               max_iter=conv["iterations"], check_every=conv["check_every"],
                               record_history=True)
            rows += [{"seed": seed0, "sigma": conv["sigma"], "lam": lam, "iteration": k,
                      "gap": gap, "primal": primal, "relative_gap": gap / primal}
                     for k, gap, primal in res.gap_history]
        write_csv(out / "convergence_dev.csv", rows)
    return fit


# ------------------------------------------------------------------ stage: validation


def _validation_job(args):
    method, value, seed, sigma, size, solver = args
    clean, noisy = make_image(seed, size=size, sigma=sigma)
    if method == "fixed":
        res, lam, s_used = denoise_fixed(noisy, value, **solver), value, float("nan")
    else:
        res, s_used = denoise_adaptive(noisy, value, **solver)
        lam = res.lam
    return {"method": method, "value": float(value), "seed": seed, "sigma": sigma,
            "lam": float(lam), "sigma_hat": s_used, "psnr": psnr(res.u, clean),
            "iterations": res.iterations, "converged": int(res.converged)}


def stage_validation(cfg: dict, out: Path, workers: int) -> dict:
    v = cfg["validation"]
    seeds = seeds_from(v["seeds"])
    lam_grid, kappa_grid = log_grid(v["lambda_grid"]), log_grid(v["kappa_grid"])
    jobs = [("fixed", lam, s, sg, cfg["image_size"], cfg["solver"])
            for lam in lam_grid for s in seeds for sg in cfg["noise_levels"]]
    jobs += [("adaptive", k, s, sg, cfg["image_size"], cfg["solver"])
             for k in kappa_grid for s in seeds for sg in cfg["noise_levels"]]
    rows = run_parallel(_validation_job, jobs, workers)
    write_csv(out / "validation.csv", rows)

    def best(method, level=None):
        scores = {}
        for r in rows:
            if r["method"] == method and (level is None or r["sigma"] == level):
                scores.setdefault(r["value"], []).append(r["psnr"])
        means = {k: float(np.mean(x)) for k, x in scores.items()}
        k_best = max(means, key=means.get)
        edge = k_best in (min(means), max(means))
        return k_best, means[k_best], edge

    lam_fixed, psnr_fixed, edge_f = best("fixed")
    kappa, psnr_adapt, edge_a = best("adaptive")
    sigma_hats = [estimate_sigma(make_image(s, size=cfg["image_size"], sigma=sg)[1])
                  for s in seeds for sg in cfg["noise_levels"]]
    per_level = {str(sg): best("fixed", sg)[0] for sg in cfg["noise_levels"]}
    tuning = {
        "lambda_fixed": lam_fixed, "val_psnr_fixed": psnr_fixed, "lambda_on_grid_edge": edge_f,
        "kappa": kappa, "val_psnr_adaptive": psnr_adapt, "kappa_on_grid_edge": edge_a,
        "sigma_bar": float(np.mean(sigma_hats)),
        "lambda_per_level_reference": per_level,
        "grid_size": {"lambda": len(lam_grid), "kappa": len(kappa_grid)},
        "validation_images": len(seeds) * len(cfg["noise_levels"]),
    }
    (out / "tuning.json").write_text(json.dumps(tuning, indent=2))
    return tuning


# ------------------------------------------------------------------ stage: test & stress


def variant_lambdas(tuning: dict, sigma_true: float, level_key: str | None) -> dict:
    """The lambda (or sigma override) each variant uses. Only 'modified' looks at the image."""
    v = {
        "baseline": ("fixed", tuning["lambda_fixed"]),
        "modified": ("adaptive", None),
        "ablation": ("adaptive", tuning["sigma_bar"]),        # sigma_hat frozen to a constant
        "ref_oracle_sigma": ("adaptive", sigma_true),         # reference: true sigma
    }
    if level_key is not None and level_key in tuning["lambda_per_level_reference"]:
        v["ref_per_level"] = ("fixed", tuning["lambda_per_level_reference"][level_key])
    return v


def _test_job(args):
    setting, kind, seed, sigma, level_key, size, solver, tuning, stress_cfg = args
    clean, noisy, base, texture, tmask = get_case(kind, seed, sigma, size, stress_cfg)
    emask = edge_mask(base, width=1)
    s_hat = estimate_sigma(noisy)
    rows = []
    for variant, (mode, value) in variant_lambdas(tuning, sigma, level_key).items():
        if mode == "fixed":
            res, s_used = denoise_fixed(noisy, value, **solver), float("nan")
        else:
            res, s_used = denoise_adaptive(noisy, tuning["kappa"], sigma=value, **solver)
        rows.append({
            "setting": setting, "seed": seed, "sigma": sigma, "variant": variant,
            "lam": res.lam, "sigma_used": s_used, "sigma_hat": s_hat,
            "psnr": psnr(res.u, clean), "mse": mse(res.u, clean),
            "edge_mse": mse(res.u, clean, emask), "flat_mse": mse(res.u, clean, ~emask),
            "texture_retention": (texture_retention(res.u, base, texture, tmask)
                                  if texture is not None else float("nan")),
            "iterations": res.iterations, "converged": int(res.converged),
            "psnr_noisy": psnr(noisy, clean),
        })
    return rows


def settings_list(cfg: dict, include_test: bool, include_stress: bool) -> list:
    out = []
    if include_test:
        for sg in cfg["noise_levels"]:
            out.append((f"sigma={sg:.2f}", "plain", seeds_from(cfg["test"]["seeds"]), sg, str(sg)))
    if include_stress:
        st = cfg["stress"]
        tx = st["texture"]
        for sg in tx["sigmas"]:
            out.append((f"texture sigma={sg:.2f}", "textured", seeds_from(tx["seeds"]),
                        sg, str(sg)))
        ex = st["extrapolation"]
        out.append((f"out-of-range sigma={ex['sigma']:.2f}", "plain", seeds_from(ex["seeds"]),
                    ex["sigma"], None))
    return out


def stage_test(cfg: dict, out: Path, workers: int, tuning: dict, include_test=True,
               include_stress=True) -> list:
    stress_cfg = cfg["stress"]["texture"]
    jobs = [(name, kind, s, sg, key, cfg["image_size"], cfg["solver"], tuning, stress_cfg)
            for name, kind, seeds, sg, key in settings_list(cfg, include_test, include_stress)
            for s in seeds]
    rows = [r for block in run_parallel(_test_job, jobs, workers) for r in block]
    write_csv(out / "test_cases.csv", rows)
    write_csv(out / "summary.csv", summarize(rows))
    return rows


COMPARISONS = [  # (new, old): differences are new - old
    ("modified", "baseline"),       # primary comparison
    ("ablation", "baseline"),       # ablation: adaptivity switched off
    ("modified", "ablation"),
    ("ref_oracle_sigma", "modified"),
    ("ref_per_level", "modified"),
]
METRICS = [("psnr", "dB, higher better"), ("edge_mse", "lower better"),
           ("flat_mse", "lower better"), ("texture_retention", "higher better"),
           ("iterations", "count")]


def summarize(rows: list[dict]) -> list[dict]:
    """Paired summaries per setting, comparison and metric (unit of analysis = image)."""
    table = []
    settings = list(dict.fromkeys(r["setting"] for r in rows))
    for setting in settings:
        by = {}
        for r in rows:
            if r["setting"] == setting:
                by.setdefault(r["variant"], {})[r["seed"]] = r
        for new, old in COMPARISONS:
            if new not in by or old not in by:
                continue
            seeds = sorted(set(by[new]) & set(by[old]))
            for metric, meaning in METRICS:
                a = np.array([by[new][s][metric] for s in seeds], dtype=float)
                b = np.array([by[old][s][metric] for s in seeds], dtype=float)
                if np.all(np.isnan(a)):
                    continue
                stats_row = paired_summary(a, b)
                table.append({"setting": setting, "comparison": f"{new} - {old}",
                              "metric": metric, "meaning": meaning,
                              "mean_new": float(a.mean()), "mean_old": float(b.mean()),
                              **stats_row})
    return table


# ------------------------------------------------------------------ stage: timing


def stage_timing(cfg: dict, out: Path, tuning: dict) -> None:
    """Serial wall-clock timing (run with no other stage in parallel).

    For each case: one warm-up call, then `repeats` timed calls of the complete method
    (the modified method's time INCLUDES estimating sigma_hat). Reported value: median.
    """
    t = cfg["timing"]
    size, solver = cfg["image_size"], cfg["solver"]
    rows = []
    seeds = seeds_from(t["seeds"])
    for sg in cfg["noise_levels"]:
        for seed in seeds:
            _, noisy = make_image(seed, size=size, sigma=sg)
            methods = {
                "baseline": lambda f: denoise_fixed(f, tuning["lambda_fixed"], **solver),
                "modified": lambda f: denoise_adaptive(f, tuning["kappa"], **solver)[0],
            }
            for name, fn in methods.items():
                res = fn(noisy)  # warm-up
                times = []
                for _ in range(t["repeats"]):
                    t0 = time.perf_counter()
                    fn(noisy)
                    times.append(time.perf_counter() - t0)
                rows.append({"sigma": sg, "seed": seed, "variant": name, "size": size,
                             "iterations": res.iterations, "median_s": float(np.median(times)),
                             "min_s": float(np.min(times)), "repeats": t["repeats"]})
    write_csv(out / "timing.csv", rows)

    # setup cost of the change: the sigma estimate alone
    _, noisy = make_image(seeds[0], size=size, sigma=0.1)
    estimate_sigma(noisy)
    n_rep = t["sigma_estimate_repeats"]
    t0 = time.perf_counter()
    for _ in range(n_rep):
        estimate_sigma(noisy)
    sigma_cost = (time.perf_counter() - t0) / n_rep

    # per-iteration cost versus problem size (fixed iteration count, no stopping checks)
    size_rows = []
    for n in t["sizes"]:
        rng = np.random.default_rng(0)
        f = rng.uniform(size=(n, n))
        chambolle_tv(f, 0.1, rtol=None, max_iter=10)  # warm-up
        times = []
        for _ in range(t["repeats"]):
            t0 = time.perf_counter()
            chambolle_tv(f, 0.1, rtol=None, max_iter=t["size_iterations"])
            times.append(time.perf_counter() - t0)
        per_it = float(np.median(times)) / t["size_iterations"]
        size_rows.append({"size": n, "pixels": n * n, "per_iteration_s": per_it,
                          "per_iteration_per_pixel_ns": per_it / (n * n) * 1e9})
    write_csv(out / "timing_size.csv", size_rows)
    (out / "timing_sigma_estimate.json").write_text(json.dumps(
        {"image_size": size, "seconds_per_call": sigma_cost, "repeats": n_rep}, indent=2))


# ------------------------------------------------------------------ stage: iteration-cap check


def _capcheck_job(args):
    row, size, solver, tuning, stress_cfg, max_iter_long = args
    kind = "textured" if row["setting"].startswith("texture") else "plain"
    clean, noisy, *_ = get_case(kind, row["seed"], row["sigma"], size, stress_cfg)
    lam = row["lam"]
    capped = chambolle_tv(noisy, lam, **solver)
    long = chambolle_tv(noisy, lam, **{**solver, "max_iter": max_iter_long})
    from .operators import primal_objective
    return {"setting": row["setting"], "seed": row["seed"], "variant": row["variant"], "lam": lam,
            "iterations_capped": capped.iterations,
            "relative_gap_at_cap": capped.gap / primal_objective(capped.u, noisy, lam),
            "psnr_capped": psnr(capped.u, clean), "iterations_long": long.iterations,
            "converged_long": int(long.converged), "psnr_long": psnr(long.u, clean),
            "psnr_change": psnr(long.u, clean) - psnr(capped.u, clean)}


def stage_capcheck(cfg: dict, out: Path, workers: int, tuning: dict) -> dict:
    """Quantify the effect of the iteration cap on runs that stopped at max_iter.

    Re-solves up to `per_group` capped test cases per (setting, variant) with a much larger
    cap and records the PSNR change. Answers: could the cap bias the comparison?
    """
    cc = cfg["capcheck"]
    rows = [r for r in read_csv(out / "test_cases.csv") if r["converged"] == 0]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["setting"], r["variant"]), []).append(r)
    chosen = [r for g in groups.values() for r in sorted(g, key=lambda x: x["seed"])[:cc["per_group"]]]
    jobs = [(r, cfg["image_size"], cfg["solver"], tuning, cfg["stress"]["texture"], cc["max_iter_long"])
            for r in chosen]
    res = run_parallel(_capcheck_job, jobs, workers) if jobs else []
    summary = {"capped_runs_in_test": len(rows),
               "capped_by_group": {f"{k[0]} | {k[1]}": len(v) for k, v in groups.items()},
               "rechecked": len(res)}
    if res:
        write_csv(out / "cap_check.csv", res)
        ch = np.array([r["psnr_change"] for r in res])
        summary.update({"max_abs_psnr_change_db": float(np.max(np.abs(ch))),
                        "mean_psnr_change_db": float(ch.mean()),
                        "max_relative_gap_at_cap": float(max(r["relative_gap_at_cap"] for r in res))})
    (out / "cap_check.json").write_text(json.dumps(summary, indent=2))
    return summary
