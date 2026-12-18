"""Simulate the 2D data sets from the BrainWeb PET/MR phantoms (Schramm, Zenodo 10.5281/zenodo.4897350, CC BY 4.0).

Each phantom folder holds mu.nii.gz (attenuation), t1.nii.gz (MRI) and sim_0..2/true_pet.nii.gz (three activity
maps), 256 x 256 x 258 voxels of 1 mm. Per axial slice pair (2 mm slices, 1 x 1 x 2 mm voxels):

clean   the activity slice is forward projected on the 1 mm grid (256 x 256; 4.5 mm FWHM resolution model; attenuation
        factors exp(-A mu) times the detector efficiency 1/30), so the data do not come from the 128 x 128 model used
        for reconstruction. The reference image, mu and MRI are averaged to 2 mm voxels (128 x 128). Slices with at
        most 2000 non-zero reference pixels are skipped. Lesion splits insert 1-3 elliptical lesions on the 1 mm slice
        first (generate_lesions): hot lesions at 1.3-1.8 x the slice maximum; cold lesions keep 20-50 % of the local
        uptake on the same lesion regions (the same seed draws the same geometry).
noisy   per noise realisation: the clean sinogram is scaled so that the trues per emission voxel equal the dose
        (2.5 -> 2.5 trues per 2 x 2 x 2 mm voxel of the reference support; 100 = full count level), a constant background
        equal to the mean scaled sinogram is added (scatter and randoms), Poisson counts are drawn, and one OSEM
        iteration with 34 view subsets on the 128 x 128 model gives the stored OSEM image (LiSch's scale estimate).

Seeds: the lesion generator draws from numpy's global generator (seeded per split); Poisson counts from the array
module's generator (seeded per split and dose). The paper's data were simulated with CuPy on a GPU; NumPy draws other
counts from the same seeds.
"""
import numpy as np
import torch

from .projector import GEDiscoveryMI2DProjector

COLD_RESIDUAL = (0.2, 0.5)  # a cold lesion keeps 20-50 % of the local uptake
MIN_NONZERO_PIXELS = 2000
OSEM_SUBSETS = 34


def generate_lesions(image, cold=False):
    """Insert 1-3 elliptical lesions into a 1 mm activity slice (numpy, H x W); returns (image, background region,
    lesion regions (3, H, W)). Random draws from numpy's global generator.

    Hot: lesion = the ellipse at image.max() x U(1.3, 1.8), blurred (sigma U(1, 3) pixels), combined by maximum.
    Cold: image x (1 - (1 - f) m), m = the blurred ellipse with peak 1, f ~ U(0.2, 0.5). The cold draw replaces the hot
    intensity draw, so the same seed gives the same lesion geometry. Background region: a 20-pixel ring around the
    lesions inside the eroded head, without an 8-pixel margin around each lesion.
    """
    from skimage.draw import ellipse
    from skimage.filters import gaussian
    from skimage.morphology import area_closing, isotropic_dilation, isotropic_erosion
    seg = np.zeros_like(image)
    seg[image <= 0] = 0
    seg[image > 0] = 1
    seg = isotropic_erosion(area_closing(seg, 1e4), 20)

    n_ellipses = np.random.choice([1, 1, 1, 2, 2, 3])
    shape = image.shape
    lesion_rois = []
    background = np.zeros_like(image)
    for _ in range(n_ellipses):
        r_radius = max(np.random.poisson(10.), 4)
        c_radius = max(np.random.poisson(10.), 4)
        tmp_seg = isotropic_erosion(seg, max(r_radius, c_radius))
        coords = np.where(tmp_seg == 1)
        if coords[0].shape[0] == 0:
            break
        k = np.random.randint(0, coords[0].shape[0])
        rr, cc = ellipse(coords[0][k], coords[1][k], r_radius, c_radius, shape=shape,
                         rotation=np.random.uniform(0, 2 * np.pi))
        lesion = np.zeros_like(image)
        lesion[rr, cc] = 1.
        lesion_rois.append(lesion)
        if cold:
            residual = np.random.uniform(*COLD_RESIDUAL)
            m = gaussian(lesion, sigma=np.random.uniform(1., 3.0))
            image = image * (1. - (1. - residual) * m / m.max())
        else:
            intensity = image.max() * np.random.uniform(1.3, 1.8)
            hot = gaussian(lesion * intensity, sigma=np.random.uniform(1., 3.0))
            image = np.maximum(hot, image)
        ring = isotropic_dilation(lesion, 20) * 1.
        ring *= seg
        background += ring
    while len(lesion_rois) < 3:
        lesion_rois.append(np.zeros_like(image))
    background[background > 0] = 1.
    for k in range(n_ellipses):
        margin = isotropic_dilation(lesion_rois[k], 8) * 1.
        background *= -1 * (margin - 1)
    return image, background, np.stack(lesion_rois)


def _load(path, xp):
    import nibabel as nib
    img = xp.array(nib.as_closest_canonical(nib.load(path)).get_fdata(), dtype=xp.float32)
    return (img[:, :, ::2] + img[:, :, 1::2]) / 2  # [1, 1, 2] mm


def _down2(img):  # [1, 1, 2] mm -> [2, 2, 2] mm
    img = (img[::2, :, :] + img[1::2, :, :]) / 2
    return (img[:, ::2, :] + img[:, 1::2, :]) / 2


def simulate_clean(phantom_dir, sim, lesions=None, seed=None, xp=np, ndi=None):
    """Noise-free data of one phantom and activity map. lesions: None, "hot" or "cold". Returns ({clean_measurements
    (N, 1, L), mu, reference, mri (N, 1, 128, 128), [background (N, 1, 128, 128), tumour_rois (N, 3, 128, 128)]},
    slice numbers)."""
    if seed is not None:
        np.random.seed(seed)
    mu_projector = GEDiscoveryMI2DProjector(xp, ndi, (256, 256, 1), (-127.5, -127.5, 0), (1, 1, 2), fwhm_mm=None)
    true_projector = GEDiscoveryMI2DProjector(xp, ndi, (256, 256, 1), (-127.5, -127.5, 0), (1, 1, 2))
    image_gt = _load(f"{phantom_dir}/sim_{sim}/true_pet.nii.gz", xp)
    mu_gt = _load(f"{phantom_dir}/mu.nii.gz", xp)
    mri_gt = _load(f"{phantom_dir}/t1.nii.gz", xp)
    image_ref, mu_ref, mri_ref = _down2(image_gt), _down2(mu_gt), _down2(mri_gt)
    asnumpy = (lambda a: a.get()) if xp is not np else (lambda a: a)

    out = {k: [] for k in ("clean_measurements", "mu", "reference", "mri")}
    if lesions:
        out.update(background=[], tumour_rois=[])
    slice_numbers = []
    for s in range(image_ref.shape[-1]):
        if len(xp.nonzero(image_ref[:, :, [s]])[0]) <= MIN_NONZERO_PIXELS:
            continue
        attenuation_factors = xp.exp(-mu_projector.forward(mu_gt[:, :, [s]]))
        true_projector.multiplicative_corrections = attenuation_factors * 1. / 30  # detector efficiency
        if lesions:
            image_gt_slice, background, rois = generate_lesions(asnumpy(image_gt[:, :, s]), cold=lesions == "cold")
            image_gt_slice = xp.expand_dims(xp.asarray(image_gt_slice), -1)
            image_ref_slice = _down2(image_gt_slice)
            rois = (rois[:, ::2, :] + rois[:, 1::2, :]) / 2
            rois = (rois[:, :, ::2] + rois[:, :, 1::2]) / 2
            rois[rois < 1.] = 0.
            background = (background[::2, :] + background[1::2, :]) / 2
            background = (background[:, ::2] + background[:, 1::2]) / 2
            background[background < 1.] = 0.
            out["background"].append(torch.from_numpy(background)[None][None].float())
            out["tumour_rois"].append(torch.from_numpy(rois)[None].float())
        else:
            image_gt_slice = image_gt[..., [s]]
            image_ref_slice = image_ref[..., [s]]
        clean_data = true_projector.forward(image_gt_slice)
        out["clean_measurements"].append(torch.from_dlpack(clean_data[None][None]).float().cpu())
        out["mu"].append(torch.from_dlpack(xp.ascontiguousarray(mu_ref[:, :, s])[None][None]).float().cpu())
        out["reference"].append(torch.from_dlpack(xp.ascontiguousarray(image_ref_slice[:, :, 0])[None][None]).float().cpu())
        out["mri"].append(torch.from_dlpack(xp.ascontiguousarray(mri_ref[:, :, s])[None][None]).float().cpu())
        slice_numbers.append(s)
    return {k: torch.cat(v) for k, v in out.items()}, slice_numbers


def osem(data, contamination, projector, num_iterations=1):
    """OSEM from a uniform image (ones), subsets visited in order (projector.set_view_subsets first)."""
    xp = projector.xp
    x = xp.ones(projector.image_shape, dtype=xp.float32)
    sens = [projector.adjoint_subset(xp.ones(i.shape, dtype=xp.float32), s) for s, i in enumerate(projector.subset_indices)]
    for _ in range(num_iterations):
        for s, ind in enumerate(projector.subset_indices):
            ybar = projector.forward_subset(x, s) + contamination[ind]
            x *= projector.adjoint_subset(data[ind] / ybar, s) / sens[s]
    return x


def simulate_noisy(clean, dose, realisations, seed, xp=np, ndi=None):
    """Noisy data of every slice of `clean` at `dose` (% of the full count level). Returns {osem (N, R, 128, 128),
    scale_factor (N, R), measurements (N, R, L), contamination_factor (N, R), attn_factors (N, R, L)}."""
    xp.random.seed(seed)
    mu_projector = GEDiscoveryMI2DProjector(xp, ndi, fwhm_mm=None)
    projector = GEDiscoveryMI2DProjector(xp, ndi)
    projector.set_view_subsets(OSEM_SUBSETS)
    keys = ["osem", "scale_factor", "measurements", "contamination_factor", "attn_factors"]
    out = {k: [] for k in keys}
    for idx in range(clean["reference"].shape[0]):
        y = xp.asarray(clean["clean_measurements"][idx].squeeze().numpy())
        mu = xp.asarray(clean["mu"][idx].squeeze().numpy())[:, :, None]
        gt = xp.asarray(clean["reference"][idx].squeeze().numpy())[:, :, None]
        tmp = {k: [] for k in keys}
        for _ in range(realisations):
            attenuation_factors = xp.exp(-mu_projector.forward(mu))
            projector.multiplicative_corrections = attenuation_factors * 1. / 30  # detector efficiency
            # scale so that the trues per emission voxel (2 x 2 x 2 mm voxels of the reference support) equal the dose
            emission_volume = xp.where(gt > 0)[0].shape[0] * 8
            scaling_factor = dose / float(y.sum() / emission_volume)
            image_fwd_scaled = y * scaling_factor
            contamination_scale = image_fwd_scaled.mean()  # constant background (scatter and randoms)
            contamination = xp.full(image_fwd_scaled.shape, contamination_scale, dtype=xp.float32)
            data = xp.random.poisson(image_fwd_scaled + contamination).astype(xp.uint16).astype(xp.float32)
            osem_x = osem(data, contamination, projector, num_iterations=1)
            tmp["osem"].append(torch.from_dlpack(xp.ascontiguousarray(osem_x[:, :, 0]))[None].float().cpu())
            tmp["scale_factor"].append(torch.tensor(scaling_factor)[None].float())
            tmp["measurements"].append(torch.from_dlpack(data)[None].float().cpu())
            tmp["contamination_factor"].append(torch.tensor(float(contamination_scale))[None].float())
            tmp["attn_factors"].append(torch.from_dlpack(attenuation_factors)[None].float().cpu())
        for k in keys:
            out[k].append(torch.cat(tmp[k])[None])
    return {k: torch.cat(v) for k, v in out.items()}
