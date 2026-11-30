# Interview notes (5 minutes)

## 2 min: problem, baseline, change, main finding

1. **Problem.** Remove Gaussian noise from a grayscale image without blurring its edges. The
   ROF/TV model minimizes `½‖u − f‖² + λ·TV(u)`. TV adds up gradient *lengths*, so one big edge
   costs no more than many small steps of the same total height, and edges survive.
2. **Baseline.** Chambolle (2004): a dual fixed-point iteration on a field p with two numbers
   per pixel. `p ← (p + τg)/(1 + τ|g|)`, `g = ∇(div p − f/λ)`, τ = 1/8, and `u = f − λ div p`.
   It stops on the relative duality gap ≤ 1e-4. The gap is a certificate: ½‖u − u*‖² ≤ gap.
3. **Change.** One line: λ = κ·σ̂(f) per image instead of one fixed λ. σ̂ is the guide's MAD
   estimate. Evidence for the linear form: on development images the optimal λ fits ∝ σ^1.03.
   Meyer's G-norm argument gives the same answer: the λ needed to flatten noise is linear in
   its amplitude.
4. **Main finding.** Show **Figure 1** (`results/final/figures/fig1_overall.png`). The modified
   method wins on 30/30 images at every level: +4.7 / +0.6 / +1.9 dB at σ = 0.05 / 0.10 / 0.20.
   The ablation shows the gain comes from adaptivity. It sits within 0.02 dB of using the true
   σ. Failure: texture inflates σ̂ by about 1.7×, and the method then loses 1.1 dB to the
   true-σ reference.

## 1 min: demonstration

```bash
python demo.py                          # seed 1001, sigma 0.20 -> results/demo/demo_plain_seed1001_sigma0.20.png
python demo.py --seed 1005 --sigma 0.05
python demo.py --texture --sigma 0.10   # the failure case
```
Point out the inputs: the seed, σ, `configs/final.json` (solver settings) and
`results/final/tuning.json` (λ = 0.149, κ = 1.0). The output goes to `results/demo/`. The demo
calls the same `denoise_fixed` / `denoise_adaptive` as the experiments.
Backup if the live run fails: `results/final/figures/fig2_example.png`.

## Equation → code map

| Math | Code |
|---|---|
| ∇u (forward differences, zero last row/col) | `src/operators.py: grad` |
| div p = −∇ᵀp | `src/operators.py: div` (test: `test_div_is_negative_adjoint_of_grad`) |
| g = ∇(div p − f/λ) | `src/baseline.py`, line `g1, g2 = grad(div(p1, p2) - f_over_lam)` |
| p ← (p + τg)/(1 + τ‖g‖) | `denom = 1.0 + tau * np.sqrt(g1*g1 + g2*g2)`; `p1 = (p1 + tau*g1)/denom` |
| u = f − λ div p | `u = f - lam * div(p1, p2)` |
| D(p), gap G = F(u) − D(p) | `src/operators.py: dual_objective, duality_gap` |
| stop if G ≤ rtol·F(u) | `if gap <= rtol * primal:` |
| σ̂ = MAD/0.67449 of (f₂ₖ₊₁ − f₂ₖ)/√2 | `src/modified.py: estimate_sigma` |
| **λ = κσ̂ (the change)** | `src/modified.py: adaptive_lambda`, `denoise_adaptive` |

## Likely questions, short answers

- **What does it optimize? What do the parameters mean?** F(u) = ½‖u − f‖² + λTV(u). λ trades
  fidelity against smoothness, in intensity units. τ is the dual step: ≤ 1/8 is proven to
  converge for this discretization. κ is a unitless ratio, λ per unit of noise σ.
- **How do you know the baseline is correct?** The adjoint identity to 1e-12. A hand-computed
  2-pixel case: f = [0, 1] → [λ, 1 − λ] for λ < ½, else [½, ½]. A constant image stays
  constant. The mean is preserved. |p| ≤ 1. The gap is ≥ 0 and decreasing, and weak duality
  holds at random points. Perturbations never lower F. Very large λ → the mean image.
  scikit-image agrees to < 1e-4 (optional test). *Correct code ≠ a good model*: the tests show
  F is minimized; the experiments ask whether the minimizer is a good image.
- **Why stop on the duality gap?** It bounds the distance to the true minimizer. A small change
  between iterates does not (Chambolle's iteration slows down a lot for large λ).
- **Exactly what changed? What extra cost?** Only how λ is set. Same solver, τ, tolerance and
  cap (a test asserts the outputs are identical given the same λ). The extra cost is one
  median, ~0.1 ms. But iterations depend on λ/σ: it is cheaper at low noise and about 2.6×
  slower at σ = 0.20.
- **Why λ ∝ σ and not σ² (the MAP formula)?** MAP gives λ = ασ² only if the prior strength α
  is fixed. TV is not the true image prior, and the data say slope 1.03 (Fig. 5a). Meyer: u is
  flat on a region iff the G-norm of the oscillation ≤ λ, and the G-norm scales linearly with
  amplitude.
- **How did you prevent unfair tuning or leakage?** Disjoint seeds (dev 0–9, validation 100–119,
  test 1000–1029, stress 2000–2029). Both methods get 15 grid values over the same 16× span,
  scored on the same validation images. No clean test image is used for any choice. σ̂ comes
  from the noisy image by a rule fixed in advance. The primary metric was declared before
  testing.
- **Is the baseline a straw man?** It is the natural fixed-λ method when noise levels vary and
  are unknown. I also report a fixed λ re-tuned per *known* level. It ties at σ ≤ 0.10 and is
  0.10 dB *better* at σ = 0.20, so with a fixed, known σ my change brings nothing.
- **What if I change the noise level?** Fixed λ degrades in both directions; the adaptive rule
  extrapolates (σ = 0.30: +6.9 dB, within 0.01 dB of the true-σ reference).
- **Problem size?** Per-iteration cost is linear in pixels (Fig. 4c). λ ∝ σ is unchanged.
  Iteration counts may grow for larger images (not studied).
- **Least convincing result / where does it fail?** Texture. σ̂ is inflated about 1.7×, λ is
  too large, and the texture is erased. It loses 1.1 dB to true σ, and at σ = 0.05 both
  methods are *worse than the noisy input*. A fixed λ tuned for a known level beats it on
  textured images. Also: synthetic piecewise-constant images flatter TV.
- **Uncertainty?** The image is the unit (pixels share a noise draw). I report the paired
  mean, a 95% t-CI with 29 degrees of freedom, wins, and a Wilcoxon p-value in `summary.csv`.
- **The iteration cap?** 130 test runs hit 10⁴ (all with λ large relative to σ). Re-solving 25 of
  them with 6× the cap changed PSNR by ≤ 0.011 dB (`results/final/cap_check.json`).
- **Reproduce Figure 1?** `git checkout v1.0-submission`, `pip install -r requirements.txt`,
  `python run_experiments.py --config configs/final.json` (~20 min). Or redraw from the saved
  CSVs with `--stages figures`.

## Possible extensions (if asked "what next?")

A power-law rule λ = κσ̂ᵇ (the slope was 1.03; one κ is slightly low at high noise). A
texture-robust noise estimate (e.g. wavelet-diagonal MAD, or smallest-variance patches). A
spatially varying λ for non-uniform noise. Chambolle–Pock or FISTA for speed. Comparison with
the discrepancy principle (Chambolle §4).
