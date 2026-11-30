"""TV denoising project package (EEP55C36 Track I).

Modules
-------
operators : discrete gradient, divergence, TV, primal/dual objectives, duality gap.
baseline  : Chambolle (2004) dual fixed-point solver and the fixed-lambda baseline.
modified  : MAD noise estimate and the noise-adaptive lambda = kappa * sigma_hat rule.
data      : synthetic image generators and the seed splits.
metrics   : PSNR/MSE and edge / flat / texture region errors.
stats     : paired-difference summaries with 95% confidence intervals.
"""
