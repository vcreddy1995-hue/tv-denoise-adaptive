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
