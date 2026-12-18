import numpy as np
import pytest

from petrecon.simulation import generate_lesions


def phantom():
    yy, xx = np.mgrid[:256, :256]
    head = ((yy - 128) / 105.) ** 2 + ((xx - 128) / 90.) ** 2 < 1
    core = ((yy - 120) / 50.) ** 2 + ((xx - 135) / 40.) ** 2 < 1
    return (head * 1.0 + core * 2.0).astype(np.float32)


def test_hot_and_cold_lesions_share_geometry():
    img = phantom()
    np.random.seed(3)
    hot, bg_h, rois_h = generate_lesions(img.copy())
    np.random.seed(3)
    cold, bg_c, rois_c = generate_lesions(img.copy(), cold=True)
    assert rois_h.shape == (3, 256, 256) and rois_h.any()
    assert np.array_equal(rois_h, rois_c) and np.array_equal(bg_h, bg_c)
    les = rois_h.any(0)
    assert (hot[les] >= img[les]).all() and hot[les].mean() > 1.3 * img.max() * 0.5
    assert (cold <= img + 1e-6).all() and cold[les].mean() < img[les].mean()
    assert not (bg_h.astype(bool) & les).any()  # the background region keeps clear of the lesions


def test_view_subsets_partition_the_sinogram():
    pytest.importorskip("parallelproj")
    import scipy.ndimage as ndi
    from petrecon.projector import GEDiscoveryMI2DProjector
    p = GEDiscoveryMI2DProjector(np, ndi)
    p.set_view_subsets(34)
    idx = np.concatenate(p.subset_indices)
    assert len(p.subset_indices) == 34 and np.array_equal(np.sort(idx), np.arange(p.xstart.shape[0]))
