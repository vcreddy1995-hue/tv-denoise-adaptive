# TV denoising with a noise-adaptive regularization weight

**EEP55C36 Computational Methods and Algorithms, final project, Track I (image processing).**
Ashwin Sathyanarayanan Astapatri (26334122), Trinity College Dublin.

This project reproduces the **total-variation (TV) denoising algorithm of Chambolle (2004)**
and tests **one change**: instead of one fixed regularization weight λ for every image, it
sets λ per image from a noise estimate of that same image, **λ = κ·σ̂(f)**. Both methods use
the same solver, and they are compared on identical synthetic images with a fixed protocol:
separate development, validation and test seeds, paired statistics, an ablation and stress
cases.

> Paper: A. Chambolle, "An Algorithm for Total Variation Minimization and Applications,"
> *Journal of Mathematical Imaging and Vision* 20, 89–97 (2004). doi:10.1023/B:JMIV.0000011325.36760.1e
> (The paper PDF is not included in this repository.)

**Main findings** (30 paired test images per setting; full table:
[`results/final/tables/results_table.md`](results/final/tables/results_table.md)):

| setting | baseline PSNR | modified PSNR | modified − baseline [95% CI] | wins |
|---|---|---|---|---|
| σ = 0.05 | 34.99 | 39.66 | +4.66 dB [+4.49, +4.84] | 30/30 |
| σ = 0.10 | 33.67 | 34.30 | +0.62 dB [+0.54, +0.70] | 30/30 |
| σ = 0.20 | 27.33 | 29.27 | +1.93 dB [+1.80, +2.06] | 30/30 |
| σ = 0.30 (outside validated range) | 19.61 | 26.55 | +6.94 dB [+6.68, +7.21] | 30/30 |

- **Why it helps.** Validation picks one compromise λ = 0.149 for all noise levels. That is
  too large at σ = 0.05 and 0.10 (per-level optima 0.055 and 0.100), and too small at σ = 0.20
  (0.221). The rule λ = κ·σ̂ (κ = 1.0) tracks each image's optimum. The ablation, which freezes
  σ̂ to a constant, loses the gain, so the benefit comes from adaptivity itself.
- **Close to "being told σ".** The rule is within 0.02 dB of the same rule using the *true* σ.
  A fixed λ re-tuned for one *known* noise level ties at σ ≤ 0.10, but is 0.10 dB better at
  σ = 0.20. If the noise level is fixed and known, the change brings nothing.
- **Failure case (predicted, confirmed).** Fine texture inflates σ̂ (median ×1.72 at
  σ = 0.05). The modified method still beats the fixed λ, but it loses 1.09 / 0.14 dB to the
  true-σ reference, and it keeps 11% of the texture where the reference keeps 24%. On textured
  images at σ = 0.05, both methods score *below the noisy input*: TV erases the texture.
- **Cost.** σ̂ takes ~0.1 ms. Iterations grow with λ relative to the noise. The modified
  method needs a similar ~3 700–4 600 iterations at every level, while the baseline hits the
  10 000 cap at σ ≤ 0.10 but needs only ~1 700 at σ = 0.20. So the change is faster at low
  noise and ~2.6× slower at high noise. Capped runs were re-checked: running 6× longer changed
  PSNR by ≤ 0.011 dB.

---

## Contents

| What | Where |
|---|---|
| Baseline solver (Chambolle dual fixed-point iteration, fixed λ) | [`src/baseline.py`](src/baseline.py) |
| Operators: gradient, divergence, TV, primal/dual objectives, duality gap | [`src/operators.py`](src/operators.py) |
| **The modification** (MAD noise estimate, λ = κ·σ̂) | [`src/modified.py`](src/modified.py) |
| Synthetic data generator and seed splits | [`src/data.py`](src/data.py) |
| Metrics (PSNR, edge-band / flat MSE, texture retention) and paired statistics | [`src/metrics.py`](src/metrics.py), [`src/stats.py`](src/stats.py) |
| Experiment stages / figure and table generation | [`src/experiments.py`](src/experiments.py), [`src/figures.py`](src/figures.py) |
| Entry points | [`run_experiments.py`](run_experiments.py), [`demo.py`](demo.py) |
| Checks (42 tests) | [`tests/`](tests) |
| Configurations | [`configs/smoke.json`](configs/smoke.json), [`configs/final.json`](configs/final.json) |
| Final results (CSV/JSON, figures, generated tables) | [`results/final/`](results/final) |
| Report (PDF and LaTeX source) | [`report/report.pdf`](report/report.pdf), [`report/report.tex`](report/report.tex) |
| Decisions and development log | [`docs/progress.md`](docs/progress.md) |
| Interview preparation notes | [`docs/interview_notes.md`](docs/interview_notes.md) |

**Exactly what changed.** In [`src/modified.py`](src/modified.py), `denoise_adaptive` computes
`lam = kappa * estimate_sigma(f)` and calls the *same* `chambolle_tv` as the baseline
(`denoise_fixed(f, lam)` in [`src/baseline.py`](src/baseline.py)). The step τ = 1/8, the stopping
rule and the iteration cap are shared. The baseline is kept unchanged. Git tag
`baseline-verified` marks the verified baseline before the change was introduced.

## Method in brief

Given a noisy image f (H×W, intensities ≈ [0, 1]), TV denoising solves

  min_u F(u) = ½‖u − f‖² + λ·TV(u),  TV(u) = Σᵢⱼ √((D₁u)ᵢⱼ² + (D₂u)ᵢⱼ²),

with forward differences D₁, D₂ that are zero on the last row/column. Chambolle's iteration
works on a dual field p (two numbers per pixel). It starts from p⁰ = 0 and repeats
`p ← (p + τ g) / (1 + τ|g|)` with `g = ∇(div p − f/λ)`; the image is `u = f − λ div p`.
**Stopping rule:** the relative primal–dual gap G/F(u) ≤ 10⁻⁴, checked every 20
iterations, with a cap of 10 000. Because ½‖u − u*‖² ≤ G, the gap *certifies* closeness to
the unique minimizer. A small change between iterates would not.

**Why λ ∝ σ.** On development images the PSNR-optimal λ follows λ* ≈ 1.14·σ^1.03
([figure](results/final/figures/fig5_dev_scaling_convergence.png)): linear, not the σ² that
a fixed-strength MAP prior would suggest. Meyer's (2001) G-norm argument explains this:
the λ needed to flatten noise grows linearly with its amplitude. The MAD estimate is the
course guide's estimator, after Donoho & Johnstone (1994).

## Tested environment

| | |
|---|---|
| OS | Linux x86_64 (kernel 6.18), 2 logical CPUs, Intel Xeon @ 2.10 GHz |
| Python | 3.13.18 |
| Packages | numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, pytest 9.1.1 (pinned in `requirements.txt`) |

Exact versions, CPU and the git commit of the final run are recorded automatically in
[`results/final/environment.json`](results/final/environment.json). Windows/macOS were not
tested. The code is pure NumPy/SciPy, so no platform-specific steps are expected.

## Install

```bash
git clone https://github.com/vcreddy1995-hue/tv-denoise-adaptive.git
cd tv-denoise-adaptive
git checkout v1.0-submission
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

All commands run from the repository root. Output folders are created automatically.

| Command | What it does | Time* | Output |
|---|---|---|---|
| `python -m pytest -q` | 42 checks (operators, solver, modification, data, metrics, stats) | ~20 s | `42 passed` (one optional scikit-image test is skipped if that package is absent) |
| `python demo.py` | one test image (seed 1001, σ = 0.20), both methods, printed comparison | ~5 s | `results/demo/demo_plain_seed1001_sigma0.20.png` |
| `python run_experiments.py --config configs/smoke.json` | **smoke run**: every stage at toy size (64×64, development seeds), both methods | ~40 s | `results/smoke/` (CSV, JSON, figures, tables) |
| `python run_experiments.py --config configs/final.json` | **full evaluation** reported here | ~20–25 min | `results/final/` |
| `python run_experiments.py --config configs/final.json --stages figures` | redraw figures/tables from saved CSVs only | ~10 s | `results/final/figures/`, `results/final/tables/` |

\*On the tested machine with 2 worker processes. Use `--workers 1` to run serially (about twice as long) or
`--workers N` on a machine with more cores. The quality results do not depend on the number of workers.

Other `demo.py` options: `--seed`, `--sigma`, `--texture` (checkerboard stress image), `--tuning`.

### What `results/final/` contains

| File | Content |
|---|---|
| `scaling_dev.csv`, `scaling_fit.json` | development study: PSNR-optimal λ per (seed, σ) and the log-log fit |
| `convergence_dev.csv` | duality gap vs iteration for three λ values |
| `validation.csv`, `tuning.json` | every validation run and the chosen λ, κ, σ̄ (ablation) and per-level reference λ |
| `test_cases.csv` | one row per (setting, test image, variant): λ, σ̂, PSNR, MSE, edge/flat MSE, texture retention, iterations |
| `summary.csv` | paired comparisons per setting/metric: mean difference, SD, 95% CI, median, wins, Wilcoxon p |
| `timing.csv`, `timing_size.csv`, `timing_sigma_estimate.json` | runtime measurements |
| `figures/fig1…fig5` (PNG + PDF) | report figures, same numbering: 1 overall comparison, 2 example, 3 stress, 4 cost, 5 development study + convergence |
| `cap_check.csv`, `cap_check.json` | runs that hit the iteration cap, re-solved with a 6× larger cap |
| `tables/results_table.{md,tex}`, `tables/macros.tex` | tables and numbers used by the report, generated from the CSVs |
| `environment.json` | versions, CPU, git commit per stage, full config |

Expected numerical tolerance on another machine: quality metrics and iteration counts should
match to floating-point roundoff, because everything is seeded and deterministic. Runtimes will
differ.

## Experimental protocol

- **Data (synthetic):** the course guide's generator, 96×96 images of 4 rectangles and 2 disks
  (intensities 0.15–0.9) plus unclipped Gaussian noise. Stress images add a 2-pixel
  checkerboard (±0.1) over a square covering 36% of the image.
- **Splits (disjoint seeds):** development 0–9 (design decisions only; clean truth allowed),
  validation 100–119 × 3 noise levels (all tuning), test 1000–1029 (30 paired images per
  setting, never used for any choice), stress 2000–2029.
- **Tuning (equal budgets):** 15 log-spaced λ values (0.025–0.4) for the baseline and 15
  log-spaced κ values (0.25–4) for the modification. Both span a 16× range at the same
  resolution, and both are scored by mean validation PSNR pooled over σ ∈ {0.05, 0.10, 0.20}.
  No clean test image is used for any choice. σ̂ is computed from the noisy image only, with a
  rule fixed in advance.
- **Settings:** σ = 0.05, 0.10, 0.20 (main), plus the stress cases: texture at σ = 0.05 and
  0.10, and σ = 0.30 (outside the validated range).
- **Variants:** baseline; modified; **ablation** (λ = κ·σ̄, with σ̂ frozen to its validation
  mean, so only adaptivity is switched off). Two **references** that are *not* estimators
  because they use information a real method lacks: κ·(true σ), and λ tuned per noise level
  using the true level label.
- **Statistics:** the image is the unit of analysis (pixels are not independent). Paired
  differences are reported as mean with a 95% t-interval, plus wins and a Wilcoxon p-value.
  Primary metric, declared in advance: PSNR (dB, higher is better).
- **Runtime:** measured serially after a warm-up, as the median of 5 repeats. The modified time
  includes estimating σ̂. Per-iteration cost is measured separately for 64² to 256² pixels.

## Limitations

The images are synthetic and piecewise constant, which is exactly what TV favours, and the
noise is exactly Gaussian with one σ per image. The MAD estimate uses horizontal neighbour
pairs and is biased by texture and edges (shown in the stress case). PSNR is the only
quality criterion. The runtime numbers come from one machine. Chambolle's iteration converges
slowly for large λ; faster solvers (e.g. Chambolle–Pock 2011) are outside this project's scope.
See the report for discussion.

## References and attribution

- A. Chambolle (2004), JMIV 20:89–97, the reproduced algorithm.
- L. Rudin, S. Osher, E. Fatemi (1992), *Physica D* 60:259–268, the TV denoising model.
- Y. Meyer (2001), *Oscillating Patterns in Image Processing and Nonlinear Evolution Equations*, AMS: G-norm argument for λ ∝ σ.
- D. Donoho, I. Johnstone (1994), *Biometrika* 81:425–455: MAD noise estimate, σ-proportional thresholds.
- V. A. Morozov (1966), discrepancy principle, used for λ in Chambolle (2004, Sec. 4). C. Stein (1981), SURE. Both are related parameter-selection ideas that were not implemented.
- S. van der Walt et al. (2014), scikit-image, *PeerJ* 2:e453. Used **only** as an optional
  test-time cross-check (`tests/test_baseline.py`). It is not a dependency and not part of the assessed code.
- The image generator and MAD estimator follow the EEP55C36 Track I mathematical guide.

## Assistance declaration

> **Edit this before submission so that it is accurate.**
>
> This project was developed with the help of an AI assistant (Claude, by Anthropic). It
> drafted the implementation, tests, experiment pipeline, figures, report text and these
> notes, following the course brief and guide. Commits made during that session carry a
> `Co-Authored-By: Claude` trailer. *[Describe your own contribution here: what you
> designed, checked, changed or re-derived, and confirm that you can explain all of the code.]*
> No other external code was used. No collaboration with other students.
