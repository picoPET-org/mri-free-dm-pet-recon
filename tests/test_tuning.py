from petrecon.tuning import select_fastest_within, select_filtered, select_max


def test_fastest_within_tie():
    rows = [{"psnr_brain": 15.00, "runtime_s": 10.0, "id": "a"}, {"psnr_brain": 14.96, "runtime_s": 2.0, "id": "b"},
            {"psnr_brain": 14.90, "runtime_s": 1.0, "id": "c"}]
    assert select_fastest_within(rows)["id"] == "b"  # within 0.05 dB of the best and faster; c is 0.10 dB below


def test_max_and_filtered():
    assert select_max([{"psnr_brain": 1.0, "id": 1}, {"psnr_brain": 2.0, "id": 2}])["id"] == 2
    rows = [{"psnr_brain": 15.00, "fwhm_mm": 6, "iterations": 40}, {"psnr_brain": 14.97, "fwhm_mm": 4, "iterations": 60},
            {"psnr_brain": 14.98, "fwhm_mm": 4, "iterations": 50}]
    assert select_filtered(rows) == rows[2]  # smaller FWHM, then fewer iterations
