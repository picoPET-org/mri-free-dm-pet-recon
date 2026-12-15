"""Setting selection on the validation split.

Every method is tuned per dose on the validation split (subject04, second simulation): 20 slices
(configs/splits/val.txt), 3 noise realisations, seed 42, diffusion methods on the 18-subject prior. The score of a
setting is its mean brain PSNR over the 20 slices (each slice averaged over its realisations). The settings searched
are listed in configs/tuning/<method>.yaml; they are the points of the paper's staged searches (a grid, then the
stochasticity or number of steps at the grid's best point, and extensions wherever the best point was on a grid edge).

Rules:
    lisch, pet_dds        highest score; settings within 0.05 dB of the highest go to the lowest mean runtime.
                          The mean of 16 samples is tuned with 8 samples per realisation; K = 16 is then used at the
                          selected setting (the score rises with K, 16 is the largest K considered).
    mlem, map_rdp         highest score (iterations; beta)
    mlem_filtered         highest score over FWHM x iterations; within 0.05 dB: smaller FWHM, then fewer iterations
"""
TIE_DB = 0.05


def select_fastest_within(rows, tie=TIE_DB):
    best = max(r["psnr_brain"] for r in rows)
    near = [r for r in rows if r["psnr_brain"] >= best - tie]
    return min(near, key=lambda r: r["runtime_s"])


def select_max(rows):
    return max(rows, key=lambda r: r["psnr_brain"])


def select_filtered(rows, tie=TIE_DB):
    best = max(r["psnr_brain"] for r in rows)
    return min((r for r in rows if r["psnr_brain"] >= best - tie), key=lambda r: (r["fwhm_mm"], r["iterations"]))


SELECT = {"lisch": select_fastest_within, "pet_dds": select_fastest_within, "mlem": select_max,
          "map_rdp": select_max, "mlem_filtered": select_filtered}
TUNING_SAMPLES = {1: 1, 16: 8}  # reconstruction K -> K used for tuning
