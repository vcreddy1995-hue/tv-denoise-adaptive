"""Reproduce the experiments: data -> baseline and modified methods -> metrics -> figures.

Usage (from the repository root):
    python run_experiments.py --config configs/smoke.json          # ~1 minute check
    python run_experiments.py --config configs/final.json          # full results
    python run_experiments.py --config configs/final.json --stages figures   # redraw only

Outputs go to the directory named by "output_dir" in the config (created automatically).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import experiments as ex

ALL_STAGES = ["scaling", "validation", "test", "stress", "capcheck", "timing", "figures"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="path to a JSON config in configs/")
    ap.add_argument("--stages", default=",".join(ALL_STAGES),
                    help=f"comma-separated subset of {ALL_STAGES}")
    ap.add_argument("--workers", type=int, default=None,
                    help="processes for quality runs (default: config value); timing is always serial")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers if args.workers is not None else cfg.get("workers", 1)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"unknown stages: {sorted(unknown)}")

    t_start = time.perf_counter()
    print(f"[config] {args.config} -> {out}/  (workers={workers}, stages={stages})")
    if any(s != "figures" for s in stages):
        # one entry per stage, so a partial re-run never hides which code produced which file
        env_path = out / "environment.json"
        env = json.loads(env_path.read_text()) if env_path.exists() else {}
        info = ex.environment_info(args.config)
        env.setdefault("stages", {})
        for s in stages:
            if s != "figures":
                env["stages"][s] = {"date_utc": info["date_utc"], "git_commit": info["git_commit"],
                                    "git_dirty": info["git_dirty"]}
        env.update({k: v for k, v in info.items() if k not in ("date_utc", "git_commit", "git_dirty")})
        env["config_contents"] = cfg
        env_path.write_text(json.dumps(env, indent=2))

    def timed(label, fn, *a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        print(f"[{label}] done in {time.perf_counter() - t0:.1f} s")
        return r

    if "scaling" in stages:
        fit = timed("scaling", ex.stage_scaling, cfg, out, workers)
        print(f"          lambda* ~ {fit['prefactor']:.3f} * sigma^{fit['slope']:.3f} "
              f"(lambda*/sigma in [{fit['ratio_min']:.2f}, {fit['ratio_max']:.2f}])")
    if "validation" in stages:
        tun = timed("validation", ex.stage_validation, cfg, out, workers)
        print(f"          baseline lambda = {tun['lambda_fixed']:.4f}   modified kappa = "
              f"{tun['kappa']:.4f}   ablation sigma_bar = {tun['sigma_bar']:.4f}")
    if "test" in stages or "stress" in stages:
        tuning_path = out / "tuning.json"
        if not tuning_path.exists():
            raise SystemExit("run the validation stage first (tuning.json not found)")
        tuning = json.loads(tuning_path.read_text())
        timed("test+stress", ex.stage_test, cfg, out, workers, tuning,
              include_test="test" in stages, include_stress="stress" in stages)
        for row in ex.read_csv(out / "summary.csv"):
            if row["comparison"] == "modified - baseline" and row["metric"] == "psnr":
                print(f"          {row['setting']:<28} dPSNR = {row['mean_diff']:+.3f} dB "
                      f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]  wins {row['wins']}/{row['n']}")
    if "capcheck" in stages:
        tuning = json.loads((out / "tuning.json").read_text())
        cap = timed("capcheck", ex.stage_capcheck, cfg, out, workers, tuning)
        print(f"          capped test runs: {cap['capped_runs_in_test']}; rechecked {cap['rechecked']}; "
              f"max |PSNR change| with a longer cap = {cap.get('max_abs_psnr_change_db', 0):.4f} dB")
    if "timing" in stages:
        tuning = json.loads((out / "tuning.json").read_text())
        timed("timing", ex.stage_timing, cfg, out, tuning)
    if "figures" in stages:
        from src import figures
        timed("figures", figures.make_all, cfg, out)
    print(f"[total] {time.perf_counter() - t_start:.1f} s; outputs in {out}/")


if __name__ == "__main__":
    main()
