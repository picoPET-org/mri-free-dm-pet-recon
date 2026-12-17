# mri-free-dm-pet-recon

Diffusion priors for low-count 2D brain PET reconstruction without MRI or CT guidance (MIDL 2027).

The reconstruction is the posterior mean of K = 16 samples from a score-based diffusion prior, drawn with two
samplers that enforce consistency with the measured data: LiSch (likelihood scheduling) and PET-DDS. The prior is
unconditional (trained on PET images only). Baselines: MLEM, filtered MLEM, MAP with the relative difference prior
and a supervised U-Net denoiser. Data: simulated 2D BrainWeb slices at 2.5, 5, 10 and 50 % of the full count level.

## Layout

| Path | Contents |
|---|---|
| `petrecon/` | Library: data, projector, likelihood, classical methods, U-Net denoiser, prior, samplers, reconstruction, masks, metrics, scoring, training, tuning rules |
| `configs/methods/` | Settings of each method per dose (selected on the validation split) |
| `configs/tuning/` | The settings searched on the validation split |
| `configs/priors.yaml`, `configs/splits/` | Which prior each split uses; slice lists |
| `scripts/` | Command-line scripts (below) |
| `data/masks/` | Brain masks of the five test subjects |
| `tests/` | Unit tests |

## Splits

`val`, `val_lesion` (subject04, a second simulation; setting selection), `dev`, `dev_lesion` (subject04, development
test set) and `subject05`, `subject18`, `subject42`, `subject45` with `_lesion` versions (unseen test subjects).
Lesion splits carry three hot lesions per slice. Each test slice has 10 noise realisations per dose.

## Scripts

| Step | Script | GPU time |
|---|---|---|
| Train the prior | `train_prior.py --data D --out O [--without-unseen --seed 0]` | 2-3 h |
| Train the U-Net denoiser | `prepare_denoiser_data.py --data D --dose d --out O`, then `train_denoiser.py --data O/denoiser_data_dose<d>.pt --out W` | minutes + under 1 h per dose |
| Select settings on validation | `tune.py --method m [--samples 1/16] --dose d --data D --weights W --out O` | minutes (MLEM) to 5-20 h (16 samples) per dose |
| Reconstruct and score | `reconstruct.py --method m [--samples 1/16] --split s --dose d --data D --weights W --out O` | seconds (MLEM) to 3-7 h (16 samples, 80 slices) |
| All test runs | `run_tests.py --data D --weights W --out O [--dry-run]` | several hundred h in total, mostly the 16-sample runs |
| MLEM noise-contrast curves (lesion splits) | `mlem_curve.py --split s --dose d --data D --out O` | minutes |
| Extra runs for the figures and quoted numbers | `run_experiment.py --experiment e --data D --weights W --out O [--dry-run]` | `k_curves` and `calibration_14subj` tens of hours, `long_chain` 3-7 h per split and dose, `lesion_sweep` tens of hours |
| Main-text tables, figures, quoted numbers | `paper_results.py --results RES --data D --out O` | CPU, about 5 min |

## Rebuild the paper's results

Put every output under one results folder `RES`: `run_tests.py --out RES/tests`, `run_experiment.py --out
RES/experiments` (experiments `k_curves`, `calibration_14subj`, `long_chain`, `lesion_sweep`, see
`configs/experiments.yaml`), `mlem_curve.py --out RES/curves` (splits `dev_lesion` at 2.5, 5, 10 %, `val_lesion` and
the four `subjectNN_lesion` at all doses) and `tune.py --method mlem --out RES/tuning`. Then `paper_results.py` writes
the unseen-subject table, the hot-lesion table, the four figures (posterior mean against K, qualitative development
slice, lesion contrast and noise, coverage) and `numbers.csv`. Bootstrap statistics are seeded, so the tables and
numbers are exactly reproducible from the same runs; re-running the GPU methods changes metrics only at the level of
1e-4 of their spread over noise realisations.

`D`: data folder (`clean/<split>.pt`, `noisy/<split>_<dose>.pt`); `W`: weights folder (`prior_18subj.pt`,
`prior_14subj.pt`, `unet_dose<d>.pt`). Methods: `mlem`, `mlem_filtered`, `map_rdp`, `unet`, `lisch`, `pet_dds`.
The diffusion methods use the prior that `configs/priors.yaml` assigns to the split: the 18-subject prior on subject04
(validation and development test sets), the 14-subject prior (trained without the four unseen subjects) on those
subjects. `--device cpu` works but is slow.

Example:

```bash
python scripts/reconstruct.py --method lisch --samples 16 --split subject05 --dose 2.5 \
    --data <data folder> --weights <weights folder> --out runs/lisch16_subject05_2.5
```

Installation and the data and weights download are added in the next step.
