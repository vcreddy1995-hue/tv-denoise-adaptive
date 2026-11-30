# Progress log

Short record of decisions, problems and next steps, newest entries at the bottom.

## 1. Plan

**Track:** I. Image processing, total-variation denoising.
Paper: A. Chambolle (2004), *An Algorithm for Total Variation Minimization and Applications*, JMIV 20, 89–97.

**Scope reproduced:** grayscale denoising with isotropic TV (ROF model) using the paper's dual
fixed-point iteration (Section 3, Theorem 3.1), with forward differences and the matching
divergence (Neumann-type boundary). Not reproduced: the paper's zooming/inpainting applications.
The paper's constrained-problem algorithm (Section 4) is discussed as related work only.

**Planned change:** replace the single fixed regularization weight λ with a noise-adaptive rule
λ = κ·σ̂(f), where σ̂ is a MAD noise estimate computed from the noisy image itself.

**Planned protocol:**
- Development seeds: used to debug and to check how the best λ scales with σ.
- Validation seeds: used to tune λ (baseline) and κ (modified) with equal grid budgets.
- Test seeds: never used for any choice; 3 noise levels × 30 paired images.
- Stress cases: checkerboard texture, plus a noise level outside the validated range.
- Ablation: the modified pipeline with σ̂ frozen to a constant.

**Next:** implement operators and the baseline solver, then verification checks.

## 2. Baseline implemented

- `src/operators.py`: `grad`/`div` exactly as in the guide (forward differences, zero last
  row/column; `div` = negative adjoint). Added TV, primal F(u), dual D(p) and the duality gap.
- `src/baseline.py`: Chambolle's fixed-point iteration, tau = 1/8, p^0 = 0, u = f - lam div p.
- **Stopping-rule decision.** A per-pixel absolute gap tolerance needed >15,000 iterations at
  lam = 0.2, because the gap grows with lam. Switched to the *relative* duality gap
  G/F(u) <= 1e-4 (checked every 20 iterations, cap 10,000). Development check on seed 3,
  sigma in {0.05, 0.1, 0.2}, lam in [0.02, 0.4] against 60,000-iteration references: PSNR
  shortfall at this tolerance was at most ~0.015 dB, much smaller than the method
  differences being studied. The gap certifies optimality (0.5||u - u*||^2 <= G), unlike a
  small change between iterates.
- Observation: iterations grow quickly with lam (about 200 iterations at lam = 0.02 vs about
  10,000 at lam = 0.4). Any rule that picks larger lam will pay in runtime.

**Next:** verification tests.
