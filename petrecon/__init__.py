"""Diffusion priors for low-count 2D brain PET reconstruction without MRI or CT guidance.

Modules
    data         simulated 2D BrainWeb data: splits, doses, slice lists
    simulation   simulate the data from the BrainWeb PET/MR phantoms
    projector    2D PET forward model (GE Discovery MI geometry, parallelproj) and its PyTorch wrappers
    likelihood   Poisson data terms
    classical    MLEM, filtered MLEM, MAP-RDP
    denoiser     supervised U-Net post-reconstruction denoiser
    prior        unconditional score-based prior (VP-SDE, U-Net)
    samplers     LiSch and PET-DDS reverse diffusion with data consistency
    reconstruct  reconstruct a split with one method; posterior mean of K samples
    masks        brain masks and lesion regions
    metrics      image metrics
    scoring      score reconstructions as in the paper
    training     prior training recipe
    tuning       setting-selection rules
    discrepancy  Poisson discrepancy and the data-fit level at doses without selected settings
    stats        paired and multi-subject statistics
    lesions      MLEM noise-contrast curves and matched-noise contrast
    uncertainty  calibrated intervals from the posterior standard deviation
    results      read the outputs of the run scripts
"""
__version__ = "0.1.0"
