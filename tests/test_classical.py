import numpy as np
import torch

from petrecon.classical import gaussian_postfilter, rdp_gradient, rdp_neighbours


def test_rdp_neighbours_and_flat_image():
    x = torch.arange(16.).reshape(1, 1, 4, 4)
    nb = rdp_neighbours(x)
    assert nb.shape == (1, 9, 4, 4) and torch.equal(nb[:, 4:5], x)
    flat = torch.ones(1, 1, 4, 4)
    assert torch.equal(rdp_gradient(flat, rdp_neighbours(flat)), torch.zeros(1, 1, 4, 4))


def test_postfilter_identity_and_mass():
    img = np.zeros((1, 32, 32), np.float32)
    img[0, 16, 16] = 1.0
    assert gaussian_postfilter(img, 0) is img
    assert np.isclose(gaussian_postfilter(img, 6.0).sum(), 1.0, atol=1e-5)
