import numpy as np

from petrecon import metrics as M


def test_psnr_ssim_nrmse():
    rng = np.random.default_rng(0)
    ref = rng.random((32, 32))
    assert M.psnr(ref, ref) == float("inf")
    x = ref + 0.1
    assert np.isclose(M.psnr(x, ref), 20 * np.log10(ref.max() - ref.min()) - 10 * np.log10(0.01))
    mask = np.zeros_like(ref, bool)
    mask[8:24, 8:24] = True
    assert np.isclose(M.nrmse(x, ref, mask), np.linalg.norm(np.full(mask.sum(), 0.1)) / np.linalg.norm(ref[mask]))
    assert np.isclose(M.ssim(ref, ref), 1.0) and np.isclose(M.ssim(ref, ref, mask), 1.0)


def test_crc_and_background():
    ref = np.ones((16, 16))
    les = np.zeros((1, 16, 16), bool)
    les[0, 4:8, 4:8] = True
    ref[les[0]] = 3.0
    bg = ~les[0]
    assert np.isclose(M.crc(ref, ref, les, bg), 1.0)
    half = ref.copy()
    half[les[0]] = 2.0  # half of the true contrast
    assert np.isclose(M.crc(half, ref, les, bg), 0.5)
    xs = np.stack([np.ones((16, 16)), 3 * np.ones((16, 16))])
    assert np.isclose(M.background_variability(xs, bg), np.std([1, 3], ddof=1) / 2)


def test_evaluate_shapes_and_summary():
    rng = np.random.default_rng(1)
    refs = rng.random((3, 16, 16)) + 1
    images = refs[:, None] + 0.05 * rng.standard_normal((3, 4, 16, 16))
    brain = np.ones((3, 16, 16), bool)
    per_slice, summary = M.evaluate(images, refs, brain=brain, extras={"kldiv": np.ones((3, 4))}, slice_ids=[5, 6, 7])
    assert [r["slice"] for r in per_slice] == [5, 6, 7]
    assert {"psnr", "psnr_std_r", "ssim_brain", "bias_brain", "std_brain", "kldiv"} <= set(per_slice[0])
    assert summary["n_slices"] == 3 and summary["n_realisations"] == 4
    assert np.isclose(summary["psnr"]["mean"], np.mean([r["psnr"] for r in per_slice]))
