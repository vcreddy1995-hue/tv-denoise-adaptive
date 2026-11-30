"""Small reproducible demonstration: one image, baseline vs modified, one saved figure.

Usage (from the repository root):
    python demo.py                          # test seed 1001, sigma = 0.20
    python demo.py --seed 1005 --sigma 0.05
    python demo.py --texture --sigma 0.10   # textured stress image

Uses the tuned lambda (baseline) and kappa (modified) saved in results/final/tuning.json,
so it calls exactly the same code and settings as the experiments. Output:
results/demo/demo_seed<seed>_sigma<sigma>.png plus a printed comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.baseline import denoise_fixed  # noqa: E402
from src.experiments import get_case  # noqa: E402
from src.metrics import edge_mask, mse, psnr  # noqa: E402
from src.modified import denoise_adaptive  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1001, help="image seed (test seeds: 1000-1029)")
    ap.add_argument("--sigma", type=float, default=0.20, help="noise standard deviation")
    ap.add_argument("--texture", action="store_true", help="use the checkerboard stress image")
    ap.add_argument("--tuning", default="results/final/tuning.json", help="saved tuned parameters")
    ap.add_argument("--config", default="configs/final.json", help="solver settings and image size")
    ap.add_argument("--out", default="results/demo", help="output directory")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    tuning = json.loads(Path(args.tuning).read_text())
    kind = "textured" if args.texture else "plain"
    clean, noisy, base, *_ = get_case(kind, args.seed, args.sigma, cfg["image_size"],
                                      cfg["stress"]["texture"])
    b = denoise_fixed(noisy, tuning["lambda_fixed"], **cfg["solver"])
    m, s_hat = denoise_adaptive(noisy, tuning["kappa"], **cfg["solver"])
    emask = edge_mask(base, width=1)

    print(f"image: {kind}, seed={args.seed}, true sigma={args.sigma}, size={cfg['image_size']}")
    print(f"settings: tau={cfg['solver']['tau']}, rtol={cfg['solver']['rtol']}, "
          f"max_iter={cfg['solver']['max_iter']} (from {args.config}); tuning from {args.tuning}")
    print(f"noisy input          PSNR {psnr(noisy, clean):6.2f} dB")
    for name, r, extra in [("baseline", b, f"fixed lambda = {b.lam:.4f}"),
                           ("modified", m, f"lambda = kappa*sigma_hat = {tuning['kappa']:.3f}*{s_hat:.4f} = {m.lam:.4f}")]:
        print(f"{name:<9} PSNR {psnr(r.u, clean):6.2f} dB | edge-band MSE {mse(r.u, clean, emask):.5f} | "
              f"iterations {r.iterations:5d} (converged={r.converged}) | {extra}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
    for ax, img, title in zip(axes, [clean, noisy, b.u, m.u],
                              ["clean", f"noisy  {psnr(noisy, clean):.1f} dB",
                               f"baseline λ={b.lam:.3f}  {psnr(b.u, clean):.1f} dB",
                               f"modified λ={m.lam:.3f}  {psnr(m.u, clean):.1f} dB"]):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{kind} image, seed {args.seed}, σ = {args.sigma}", fontsize=10)
    path = out / f"demo_{kind}_seed{args.seed}_sigma{args.sigma:.2f}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved figure: {path}")


if __name__ == "__main__":
    main()
