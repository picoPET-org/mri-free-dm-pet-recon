"""2D PET forward model: one ring of the GE Discovery MI, Joseph projector (parallelproj), 4.5 mm FWHM resolution model.

The geometry, sinogram order (radial, view) and order of operations (resolution model, projection, multiplicative
corrections; reversed for the adjoint) are those used to simulate the data, so the stored sinograms and attenuation
factors line up bin for bin. Runs on the GPU through CuPy, or on the CPU through NumPy.

The back projection accumulates with atomic additions, so repeated runs differ in the last bits (relative ~1e-7);
diffusion sampling amplifies this to ~1e-5 of the across-realisation spread of the metrics.
"""
import numpy as np
import torch

DETECTOR_EFFICIENCY = 1. / 30  # the stored attenuation factors are divided by 30 (detector efficiency)


class GEDiscoveryMI2DProjector:
    radius = 0.5 * (744.1 + 2 * 8.51)
    num_sides = 34
    num_lor_endpoints_per_side = 16
    lor_spacing = 4.03125
    radial_trim = 65

    def __init__(self, xp, ndi, image_shape=(128, 128, 1), image_origin=(-127.0, -127.0, 0.0),
                 voxel_size=(2.0, 2.0, 2.0), fwhm_mm=4.5):
        self.xp = xp
        self._ndi = ndi
        self.image_shape = tuple(image_shape)
        self.image_origin = xp.asarray(image_origin, dtype=xp.float32)
        self.voxel_size = xp.asarray(voxel_size, dtype=xp.float32)
        self.sigma = None if fwhm_mm is None else tuple(fwhm_mm / (2.35 * v) for v in voxel_size)
        self.multiplicative_corrections = None
        xstart, xend = self._lor_endpoints()
        self.xstart = xp.asarray(xstart, dtype=xp.float32)
        self.xend = xp.asarray(xend, dtype=xp.float32)

    def _lor_endpoints(self):
        n = self.num_sides * self.num_lor_endpoints_per_side
        inds = np.arange(n)
        side = inds // self.num_lor_endpoints_per_side
        tmp = inds - side * self.num_lor_endpoints_per_side - (self.num_lor_endpoints_per_side / 2 - 0.5)
        phi = 2 * np.pi * side / self.num_sides
        endpoints = np.zeros((n, 3))
        endpoints[:, 1] = np.cos(phi) * self.radius - np.sin(phi) * self.lor_spacing * tmp
        endpoints[:, 0] = np.sin(phi) * self.radius + np.cos(phi) * self.lor_spacing * tmp
        num_views = n // 2
        start = np.zeros((num_views, n + 1 - 2 * self.radial_trim), dtype=np.int64)
        end = np.zeros_like(start)
        for view in range(num_views):
            start[view] = (np.concatenate((np.repeat(np.arange(n // 2), 2), [n // 2])) - view)[self.radial_trim:-self.radial_trim]
            end[view] = (np.concatenate(([-1], np.repeat(-np.arange(n // 2) - 2, 2))) - view)[self.radial_trim:-self.radial_trim]
        start[start < 0] += n
        end[end < 0] += n
        start, end = start.T.ravel(), end.T.ravel()  # sinogram order: radial, view
        return endpoints[start], endpoints[end]

    def _blur(self, x):
        return x if self.sigma is None else self._ndi.gaussian_filter(x, self.sigma)

    def forward(self, x):
        import parallelproj
        x = self._blur(x)
        y = parallelproj.joseph3d_fwd(self.xstart, self.xend, x.astype(self.xp.float32), self.image_origin,
                                      self.voxel_size)
        if self.multiplicative_corrections is not None:
            y = y * self.multiplicative_corrections
        return y

    def adjoint(self, y):
        import parallelproj
        if self.multiplicative_corrections is not None:
            y = y * self.multiplicative_corrections
        x = parallelproj.joseph3d_back(self.xstart, self.xend, self.image_shape, self.image_origin, self.voxel_size,
                                       y.astype(self.xp.float32))
        return self._blur(x)

    # view subsets for OSEM (data simulation): as pyparallelproj's sinogram view subsetter
    def set_view_subsets(self, num_subsets):
        """Subset k holds views start_views[k]::num_subsets; start views alternate between the upper and the lower
        half ([n // 2, 0, n // 2 + 1, 1, ...]), the order in which OSEM visits them."""
        start_views = np.arange(num_subsets)
        start_views[0::2] = np.arange(num_subsets)[num_subsets // 2:]
        start_views[1::2] = np.arange(num_subsets)[:num_subsets // 2]
        num_views = self.num_sides * self.num_lor_endpoints_per_side // 2
        idx = np.arange(self.xstart.shape[0]).reshape(-1, num_views)  # (radial, view)
        self.subset_indices = [self.xp.asarray(idx[:, s::num_subsets].ravel()) for s in start_views]
        self._subset_xstart = [self.xstart[i] for i in self.subset_indices]
        self._subset_xend = [self.xend[i] for i in self.subset_indices]

    def forward_subset(self, x, s):
        import parallelproj
        x = self._blur(x)
        y = parallelproj.joseph3d_fwd(self._subset_xstart[s], self._subset_xend[s], x.astype(self.xp.float32),
                                      self.image_origin, self.voxel_size)
        if self.multiplicative_corrections is not None:
            y = y * self.multiplicative_corrections[self.subset_indices[s]]
        return y

    def adjoint_subset(self, y, s):
        import parallelproj
        if self.multiplicative_corrections is not None:
            y = y * self.multiplicative_corrections[self.subset_indices[s]]
        x = parallelproj.joseph3d_back(self._subset_xstart[s], self._subset_xend[s], self.image_shape,
                                       self.image_origin, self.voxel_size, y.astype(self.xp.float32))
        return self._blur(x)


def get_projector(device="cuda"):
    """The projector on the GPU (CuPy), or on the CPU (NumPy, much slower) for device "cpu"."""
    if str(device).startswith("cuda"):
        import cupy
        import cupyx.scipy.ndimage as ndi
        return GEDiscoveryMI2DProjector(cupy, ndi)
    import scipy.ndimage as ndi
    return GEDiscoveryMI2DProjector(np, ndi)


def project(x, projector, attn_factors):
    """Images (B, C, H, W) -> sinograms (B, C, L), sample by sample with each sample's attenuation factors (B, 1, L)."""
    xp = projector.xp
    a = xp.ascontiguousarray(xp.from_dlpack(x.detach()))
    out = []
    for b in range(a.shape[0]):
        projector.multiplicative_corrections = xp.from_dlpack(attn_factors[b, 0, ...])
        out.append(xp.stack([projector.forward(a[b, c, :, :][:, :, None]) for c in range(a.shape[1])]))
    return torch.from_dlpack(xp.stack(out))


def back_project(y, projector, attn_factors):
    """Sinograms (B, C, L) -> images (B, C, H, W): the adjoint of `project`."""
    xp = projector.xp
    a = xp.ascontiguousarray(xp.from_dlpack(y.detach()))
    out = []
    for b in range(a.shape[0]):
        projector.multiplicative_corrections = xp.from_dlpack(attn_factors[b, 0, ...])
        out.append(xp.stack([projector.adjoint(a[b, c, :])[..., 0] for c in range(a.shape[1])]))
    return torch.from_dlpack(xp.stack(out))


class ForwardProjection(torch.autograd.Function):
    """`project` with its adjoint as the gradient."""

    @staticmethod
    def forward(ctx, x, projector, attn_factors):
        ctx.set_materialize_grads(False)
        ctx.projector, ctx.attn_factors = projector, attn_factors
        return project(x, projector, attn_factors)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None
        return back_project(grad_output, ctx.projector, ctx.attn_factors), None, None


class BackProjection(torch.autograd.Function):
    """`back_project` with the forward projection as the gradient."""

    @staticmethod
    def forward(ctx, y, projector, attn_factors):
        ctx.set_materialize_grads(False)
        ctx.projector, ctx.attn_factors = projector, attn_factors
        return back_project(y, projector, attn_factors)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None
        return project(grad_output, ctx.projector, ctx.attn_factors), None, None
