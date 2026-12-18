# mri-free-dm-pet-recon

Diffusion priors for low-count 2D brain PET reconstruction without MRI or CT guidance (MIDL 2027).

The reconstruction is the posterior mean of K = 16 samples from a score-based diffusion prior, drawn with two
samplers that enforce consistency with the measured data: LiSch (likelihood scheduling) and PET-DDS. The prior is
unconditional (trained on PET images only). Baselines: MLEM, filtered MLEM, MAP with the relative difference prior
and a supervised U-Net denoiser. Data: 2D slices simulated from the BrainWeb PET/MR phantoms at 2.5, 5, 10 and 50 %
of the full count level (and at 7.5 and 25 % for the dose-transfer comparison).

## Installation

```bash
conda env create -f environment.yml
conda activate petrecon
python -m pytest tests          # unit tests, CPU, under a minute
```

`environment.yml` lists the versions the results were produced with (Python 3.12, PyTorch 2.14, CuPy 14, parallelproj
1.10, CUDA 13). The scripts run on an NVIDIA GPU; `--device cpu` works for reconstruction but is slow. Run them from
the repository folder.

## Data

1. Download `brainweb_petmr.zip` (10.5 GB, md5 `8d96406559a913f6ca2f528018e4ffa5`) from
   [Zenodo 10.5281/zenodo.4897350](https://doi.org/10.5281/zenodo.4897350) (G. Schramm, CC BY 4.0) and unzip it. It
   holds 20 BrainWeb phantoms `subjectNN/`, each with an attenuation map, a T1 MRI and three activity maps
   (`sim_0`, `sim_1`, `sim_2`).
2. Simulate the data folder (one GPU, about 1-2 hours; about 60 GB):

   ```bash
   python scripts/simulate_data.py --brainweb <folder>/brainweb_petmr --out data
   ```

   `--splits` simulates only some splits; files already present are kept, so an interrupted run resumes. The method
   (1 mm forward model, lesion insertion, Poisson noise with a constant background, OSEM) is described in
   `petrecon/simulation.py`; the splits and their seeds are in `configs/simulation.yaml`.

| Split | Phantom, activity map | Lesions | Doses (%) | Realisations | Use |
|---|---|---|---|---|---|
| `train` | 19 phantoms x 3 maps (4,569 slices) | | 5, 10, 50 | 1 | Prior (clean images) and U-Net training |
| `val`, `val_lesion` | subject04, `sim_1` (80 slices; 20 used) | hot | 2.5-50 (`val` also 7.5, 25) | 5 | Setting selection |
| `dev`, `dev_lesion` | subject04, `sim_0` (80 slices) | hot | 2.5-50 (`dev` also 7.5, 25) | 10 | Development test set |
| `subjectNN`, `subjectNN_lesion` | subject05, 18, 42, 45, `sim_0` (79-81 slices) | hot | 2.5-50 | 10 | Unseen test subjects |
| `subjectNN_cold` | as above | cold | 2.5, 5, 10 | 10 | Unseen test subjects, cold lesions |

Hot lesions: 1-3 ellipses per slice at 1.3-1.8 times the slice maximum. Cold lesions: the same lesion regions with
50-80 % of the uptake removed. Subjects 05, 18, 42 and 45 are left out of the 14-subject prior only; subject04 is in
no training set.

**Which data equal the paper's.** With CuPy on a GPU, the seeds of `configs/simulation.yaml` regenerate the paper's
data for `val`, `val_lesion`, the unseen subjects (all three versions), the 7.5 and 25 % files and the clean training
images. The paper's `dev`, `dev_lesion` and U-Net training sinograms came from an earlier pipeline without fixed
seeds; here they get new seeds, so their noise (and the `dev_lesion` lesions) differ from the paper's. The simulation
code is the code that made the paper's data, checked against it on a synthetic phantom and against the stored noisy
files; it has not been run end to end on the Zenodo phantoms for this release.

## Pretrained weights

The weights are one zip file, `mri_free_dm_weights.zip` (326 MB), on
**[OneDrive](https://uctcloud-my.sharepoint.com/:u:/g/personal/fdgjer001_myuct_ac_za/IQBD694EmbB8QqZw8uWvTw0NAWgHYsF4t4DgpGs3DlTC4ag?e=b0Cidf)**.
Download it in a browser or with the command below, unpack it into `weights/` and check the files:

```bash
curl -L -b '' -o mri_free_dm_weights.zip \
    "https://uctcloud-my.sharepoint.com/:u:/g/personal/fdgjer001_myuct_ac_za/IQBD694EmbB8QqZw8uWvTw0NAWgHYsF4t4DgpGs3DlTC4ag?e=b0Cidf&download=1"
unzip mri_free_dm_weights.zip -d weights
cd weights && sha256sum -c SHA256SUMS && cd ..
```

`-b ''` keeps the cookie that OneDrive sets during the redirect; without it the download fails with error 401.

| File | Size | Contents |
|---|---|---|
| `prior_18subj.pt` | 161 MB | Prior trained on all 18 training phantoms (subject54 held out for early stopping); used on subject04 (`val*`, `dev*`) |
| `prior_14subj.pt` | 161 MB | The same without subjects 05, 18, 42 and 45; used on those four unseen subjects |
| `unet_dose<d>.pt` | 8 MB each | Supervised U-Net denoiser of MLEM images, one per dose (2.5, 5, 10, 50) |

## Reconstruct with the pretrained weights

```bash
# LiSch, posterior mean of 16 samples, unseen subject 05 at 2.5 %
python scripts/reconstruct.py --method lisch --samples 16 --split subject05 --dose 2.5 \
    --data data --weights weights --out runs/lisch16_subject05_2.5
# PET-DDS with one sample, MLEM and the U-Net on the same data
python scripts/reconstruct.py --method pet_dds --samples 1 --split subject05 --dose 2.5 --data data --weights weights --out runs/dds1
python scripts/reconstruct.py --method mlem --split subject05 --dose 2.5 --data data --weights weights --out runs/mlem
python scripts/reconstruct.py --method unet --split subject05 --dose 2.5 --data data --weights weights --out runs/unet
```

Methods: `mlem`, `mlem_filtered`, `map_rdp`, `unet`, `lisch`, `pet_dds` (`--samples 1` or `16`). Each method uses the
settings selected for that dose on the validation split (`configs/methods/`); the diffusion methods use the prior that
`configs/priors.yaml` assigns to the split. A run writes `reconstruction.pt` (images, reference, slices; for means of
several samples also the posterior standard deviation), `scores.csv` (per slice: brain-mask and whole-image PSNR,
SSIM, NRMSE; on lesion splits contrast recovery, lesion bias and background variability), `scores.json` (summary) and
`run.json` (settings, command, commit). `--slices` and `--realisations` restrict a run. GPU time for 80 slices x 10
realisations: seconds (MLEM) to 3-7 h (16 samples).

All test runs of the paper: `python scripts/run_tests.py --data data --weights weights --out results/tests`
(`--dry-run` prints the commands, e.g. to submit them as separate jobs; several hundred GPU hours in total, mostly the
16-sample runs).

## Train

**Prior** (denoising score matching on the clean training images, about 2-3 GPU hours each):

```bash
python scripts/train_prior.py --data data --out runs/prior_18subj                            # as prior_18subj.pt
python scripts/train_prior.py --data data --out runs/prior_14subj --without-unseen --seed 0  # as prior_14subj.pt
```

Each writes `<out>/prior.pt` (the best held-out EMA weights, in the format `reconstruct.py` reads), `checkpoint.pt`
and `train.log`. Copy `prior.pt` to `weights/prior_18subj.pt` or `weights/prior_14subj.pt` to use it.

**U-Net denoiser** (one per dose; the inputs are MLEM images of the training sinograms):

```bash
python scripts/prepare_denoiser_data.py --data data --dose 2.5 --out runs/unet             # minutes
python scripts/train_denoiser.py --data runs/unet/denoiser_data_dose2.5.pt --out weights   # under 1 h
```

The 2.5 % inputs are thinned from the 5 % sinograms. The training sinograms are newly simulated (see Data), so a
retrained U-Net differs slightly from the released one.

## Select the settings on validation

```bash
python scripts/tune.py --method lisch --samples 16 --dose 2.5 --data data --weights weights --out results/tuning
```

`tune.py` runs every setting of `configs/tuning/<method>.yaml` on 20 validation slices x 3 realisations, applies the
selection rule (highest brain PSNR; settings within 0.05 dB count as ties and the faster one is taken; the mean of 16
samples is selected on means of 8) and compares the result with `configs/methods/<method>.yaml`. GPU time: minutes
(MLEM) to 5-20 h (16 samples) per dose.

## Rebuild the paper's results

| Step | Script (`--data data --weights weights` omitted) | GPU time |
|---|---|---|
| Test runs | `run_tests.py --out RES/tests` | several hundred h |
| Extra runs behind the figures and quoted numbers | `run_experiment.py --experiment e --out RES/experiments` for `k_curves`, `calibration_14subj`, `long_chain`, `lesion_sweep`, `dose_transfer_val`, `dose_transfer_test` (`configs/experiments.yaml`) | tens of hours each for the first four, a few hours for `dose_transfer_val`, 3-7 h per `dose_transfer_test` run |
| MLEM noise-contrast curves | `mlem_curve.py --split s --dose d --out RES/curves` for `dev_lesion` (2.5-10 %), `val_lesion` and `subjectNN_lesion` (all doses), `subjectNN_cold` (2.5-10 %) | minutes each |
| MLEM validation curves | `tune.py --method mlem --dose d --out RES/tuning` | minutes |
| Data-fit levels at other doses | `dose_transfer.py --results RES` | CPU, under an hour |
| Tables, figures, quoted numbers | `paper_results.py --results RES --out O` | CPU, about 5 min |

`paper_results.py` writes the unseen-subject table, the lesion table (hot-lesion contrast and noise; matched-noise
tests for hot and cold lesions), the two dose-transfer tables, the four figures (posterior mean against K, qualitative
development slice, lesion contrast and noise, coverage) and `numbers.csv`.

Dose transfer: LiSch's settings are selected per dose on validation images. At a dose without that selection, the
other settings are taken from 10 % and only the data-fit level N_MLEM is chosen, from measured data: the level whose
validation posterior mean fits the sinograms down to the Poisson noise level (`petrecon/discrepancy.py`).
`dose_transfer.py` recomputes the levels in `configs/dose_transfer.yaml`, which `dose_transfer_test` uses.

**What to expect.** Bootstrap statistics are seeded, so the tables and numbers follow exactly from the runs. GPU runs
are not bit-reproducible (the projector accumulates with atomic additions): repeated runs of the same command differ
by about 1e-4 of a metric's spread over noise realisations, and by up to 1e-2 on single slices of short LiSch
schedules. With the released weights and the simulated data, the results on the validation split and the unseen
subjects (hot and cold lesions) match the paper's at that level. Results on the development subject (the dose-transfer
tables, the qualitative and lesion figures, the development-set numbers) use the new `dev` data and differ within
noise.

## Layout

| Path | Contents |
|---|---|
| `petrecon/` | Library: data, simulation, projector, likelihood, classical methods, U-Net denoiser, prior, samplers, reconstruction, masks, metrics, scoring, training, setting selection, statistics, discrepancy |
| `configs/methods/`, `configs/tuning/` | Selected settings per method and dose; the settings searched on validation |
| `configs/simulation.yaml`, `configs/priors.yaml`, `configs/splits/` | Splits and seeds; which prior each split uses; slice lists |
| `configs/experiments.yaml`, `configs/dose_transfer.yaml` | Extra runs; data-fit levels of the dose-transfer runs |
| `scripts/` | Command-line scripts (above) |
| `data/masks/` | Brain masks of the five test phantoms (scoring) |
| `tests/` | Unit tests |

## Acknowledgements

### Code

This code builds on the following projects. We thank their authors.

| Source | Used in |
|---|---|
| OpenAI guided-diffusion, https://github.com/openai/guided-diffusion | `petrecon/unet/` (U-Net of the prior and of the denoiser) |
| Y. Song et al., score_sde_pytorch, https://github.com/yang-song/score_sde_pytorch | VP-SDE and exponential moving average of the weights (`petrecon/prior.py`, `petrecon/training.py`) |
| educating-dip, score_based_model_baselines, https://github.com/educating-dip/score_based_model_baselines | U-Net output scaled by the marginal standard deviation, VP-SDE wrapper, score-matching loss |
| I. Singh et al., Score-Based Generative Models for PET Image Reconstruction (MELBA 2024), https://github.com/Imraj-Singh/Score-Based-Generative-Models-for-PET-Image-Reconstruction | PET-DDS sampler, PET likelihood terms, the 2D BrainWeb data pipeline (`petrecon/samplers.py`, `petrecon/likelihood.py`, `petrecon/simulation.py`) |
| G. Webber et al., Likelihood-Scheduled Score-Based Generative Modeling for Fully 3D PET Image Reconstruction (arXiv:2412.04339), https://github.com/GeorgeWebber/Likelihood-Scheduled-Score-Based-Generative-Modeling-for-Fully-3D-PET-Image-Reconstruction | LiSch sampler (`petrecon/samplers.py`) |
| G. Schramm, pyparallelproj examples, https://github.com/gschramm/pyparallelproj | Scanner geometry, sinogram order, OSEM subset order (`petrecon/projector.py`, `petrecon/simulation.py`) |
| parallelproj (Schramm and Thielemans, Front. Nucl. Med. 2024), https://github.com/KUL-recon-lab/parallelproj | Joseph projector (dependency) |

### Data

The data are simulated from *Simulated brainweb PET/MR data sets for denoising and deblurring* (G. Schramm, Zenodo,
https://doi.org/10.5281/zenodo.4897350, CC BY 4.0), which is built on the BrainWeb anatomical models: C. A. Cocosco
et al., NeuroImage 5 (1997) S425; R. K.-S. Kwan, A. C. Evans, G. B. Pike, IEEE TMI 18 (1999) 1085; D. L. Collins et
al., IEEE TMI 17 (1998) 463. The simulated data and the trained weights are derived from that data set.
