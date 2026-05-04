"""
UBO2014 BTF Dataset loaders for stage-2 single-material overfitting.

The Bonn UBO2014 BTF dataset stores per-texel BRDF measurements as a
compressed 5-D tensor: (nL, nV, H, W, 3).  We use the ``btf-extractor``
package to read the binary ``.btf`` files and decode images on the fly.

Data characteristics (important for pipeline correctness):
  - Values are **LDR** float32 in roughly [0, 0.7].  No HDR tone-mapping
    is needed; simple gamma for display is sufficient.
  - Angles from btf-extractor are ``(theta_l, phi_l, theta_v, phi_v)``
    in **degrees** (inclination from +Z, azimuth from +X toward +Y).
  - The sample is a flat surface with normal = (0, 0, 1).  All directions
    are already in the **local tangent frame** — no world-to-local
    transform is needed.
  - Images are RGB float32, shape ``(H, W, 3)``.

Directory layout expected:
    btf_folder/
        <material_name>_W400xH400_L151xV151.btf   (or resampled variant)
"""

from __future__ import annotations

import math
import numpy as np
import torch
from torch.utils.data import IterableDataset, Dataset
from pathlib import Path
from scipy.spatial import KDTree
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Spherical → Cartesian   (physics convention: theta = inclination from +Z)
# ---------------------------------------------------------------------------

def _sph2cart(theta_deg, phi_deg):
    """Convert (theta, phi) in degrees to unit Cartesian (x, y, z).

    Convention matches UBO dome:
      theta = polar angle from +Z  (0° = straight up/down, 90° = horizon)
      phi   = azimuth from +X toward +Y
    Returns (x, y, z) as float32.
    """
    theta = np.deg2rad(np.asarray(theta_deg, dtype=np.float64))
    phi = np.deg2rad(np.asarray(phi_deg, dtype=np.float64))
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


class UBOBTFInterpolator:
    """Preloaded UBO2014 sampler for Mitsuba BSDF evaluation.

    This uses the same data layout as ``UBOBTFTrainDataset``: all light/view
    images are decoded once into ``self.rgbs`` as RGB float32, and arbitrary
    BSDF queries are answered by kNN interpolation over ``self.wi_all`` and
    ``self.wo_all`` followed by direct texel gathering.
    """

    color_space = "linear"
    channel_order = "BGR"

    def __init__(self, btf_path: str | Path, k: int = 4, p: float = 4.0, chunk_size: int = 8192):
        from btf_extractor import Ubo2014

        self.btf_path = Path(btf_path)
        self.k = max(1, int(k))
        self.p = float(p)
        self.chunk_size = max(1, int(chunk_size))

        print(f"\n{'='*60}")
        print(f"UBOBTFInterpolator  |  {self.btf_path.stem}")
        print(f"{'='*60}")

        self.btf = Ubo2014(str(self.btf_path))
        self.H, self.W, self.C = self.btf.img_shape
        self.n_pixels = self.H * self.W

        self.angles = sorted(self.btf.angles_set)
        self.n_angles = len(self.angles)
        self.k = min(self.k, self.n_angles)

        theta_l = np.array([a[0] for a in self.angles], dtype=np.float64)
        phi_l = np.array([a[1] for a in self.angles], dtype=np.float64)
        theta_v = np.array([a[2] for a in self.angles], dtype=np.float64)
        phi_v = np.array([a[3] for a in self.angles], dtype=np.float64)

        self.wi_all = _sph2cart(theta_l, phi_l)
        self.wo_all = _sph2cart(theta_v, phi_v)
        self._tree = KDTree(np.concatenate([self.wi_all, self.wo_all], axis=-1))

        bytes_required = self.n_angles * self.n_pixels * self.C * np.dtype(np.float32).itemsize
        print(f"Loading {self.n_angles} BTF images into memory...")
        print(f"  Image shape: {self.H}x{self.W}, expanded RGB cache: {bytes_required / 1e9:.2f} GB")

        self.rgbs = np.empty((self.n_angles, self.n_pixels, self.C), dtype=np.float32)
        for i, a in enumerate(tqdm(self.angles, desc="Loading BTF angles")):
            img = self.btf.angles_to_image(*a)  # BGR
            img = img[:, :, ::-1].copy()        # BGR -> RGB
            np.clip(img, 0.0, None, out=img)
            self.rgbs[i] = img.reshape(self.n_pixels, self.C)

        print("Loading complete.")
        print(f"{'='*60}\n")

    def _weighted_average(self, values: np.ndarray, distances: np.ndarray) -> np.ndarray:
        if self.k == 1:
            return values[:, 0, :]

        exact = distances <= 1e-8
        has_exact = np.any(exact, axis=-1, keepdims=True)
        inverse = 1.0 / np.maximum(distances, 1e-8) ** self.p
        weights = np.where(has_exact, exact.astype(np.float32), inverse.astype(np.float32))
        return np.sum(values * weights[..., np.newaxis], axis=-2) / np.sum(weights, axis=-1, keepdims=True)

    def _xy_from_uv(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = uv[..., 0]
        v = uv[..., 1]
        x = np.clip(np.mod(u * (self.W - 1), self.W).astype(np.uint32), 0, self.W - 1)
        y = np.clip(np.mod(v * (self.H - 1), self.H).astype(np.uint32), 0, self.H - 1)
        return x, y

    def _query_chunk(self, wi: np.ndarray, wo: np.ndarray, uv: np.ndarray) -> np.ndarray:
        points = np.concatenate([wi, wo], axis=-1)
        distances, angle_indices = self._tree.query(points, k=self.k, p=2, workers=-1)

        distances = np.asarray(distances, dtype=np.float32)
        angle_indices = np.asarray(angle_indices, dtype=np.int64)
        if self.k == 1:
            distances = distances[..., np.newaxis]
            angle_indices = angle_indices[..., np.newaxis]

        x, y = self._xy_from_uv(uv)
        pixel_indices = (y * self.W + x).astype(np.int64)
        rgb_neighbors = self.rgbs[angle_indices, pixel_indices[:, np.newaxis]]
        rgb = self._weighted_average(rgb_neighbors, distances)
        return rgb[..., ::-1].astype(np.float32, copy=False)  # RGB -> BGR

    def __call__(self, wi, wo, uv) -> np.ndarray:
        wi = np.asarray(wi, dtype=np.float32)
        wo = np.asarray(wo, dtype=np.float32)
        uv = np.asarray(uv, dtype=np.float32)

        if wi.ndim == 1:
            wi = wi[np.newaxis, :]
            wo = wo[np.newaxis, :]
            uv = uv[np.newaxis, :]

        if wi.shape != wo.shape or wi.shape[:-1] != uv.shape[:-1]:
            raise ValueError(f"wi, wo, and uv batch shapes do not match: {wi.shape}, {wo.shape}, {uv.shape}")
        if wi.shape[-1] != 3 or uv.shape[-1] != 2:
            raise ValueError(f"Expected wi/wo shape (*, 3) and uv shape (*, 2), got {wi.shape}, {uv.shape}")

        flat_wi = wi.reshape(-1, 3)
        flat_wo = wo.reshape(-1, 3)
        flat_uv = uv.reshape(-1, 2)

        result = np.empty((flat_wi.shape[0], self.C), dtype=np.float32)
        for begin in range(0, flat_wi.shape[0], self.chunk_size):
            end = min(begin + self.chunk_size, flat_wi.shape[0])
            result[begin:end] = self._query_chunk(flat_wi[begin:end], flat_wo[begin:end], flat_uv[begin:end])

        return result.reshape((*wi.shape[:-1], self.C))


# ---------------------------------------------------------------------------
# UBOBTFTrainDataset  (IterableDataset, single-material stage-2)
# ---------------------------------------------------------------------------

class UBOBTFTrainDataset(IterableDataset):
    """Training dataset for UBO2014 BTF single-material overfitting.

    Loads one ``.btf`` file, caches all angle combos, and yields infinite
    random batches of ``(wi, wo, rgb, point_id)`` tuples.

    Each batch draws ``rays_num`` samples by randomly picking:
      - a random (light, view) angle pair  →  wi, wo
      - a random pixel (row, col)          →  point_id, rgb
    """

    def __init__(self, cfg, btf_path: str, split='train'):
        from btf_extractor import Ubo2014

        self.cfg = cfg
        self.split = split
        self.rays_num = cfg.data.rays_num
        self.val_ratio = getattr(cfg.data, 'val_view_ratio', 0.2)
        self.val_seed = getattr(cfg.data, 'val_seed', 42)

        print(f"\n{'='*60}")
        print(f"UBOBTFTrainDataset ({split})  |  {Path(btf_path).stem}")
        print(f"{'='*60}")

        # Load BTF
        self.btf = Ubo2014(btf_path)
        self.H, self.W, _ = self.btf.img_shape
        self.n_pixels = self.H * self.W

        # All available angle tuples: (theta_l, phi_l, theta_v, phi_v)
        all_angles = sorted(self.btf.angles_set)
        n_total = len(all_angles)

        # Train/val split on angle combos with a fixed seed
        rng = np.random.RandomState(self.val_seed)
        perm = rng.permutation(n_total)
        n_val = max(1, int(n_total * self.val_ratio))
        if split == 'train':
            indices = np.sort(perm[n_val:])
        else:
            indices = np.sort(perm[:n_val])

        self.angles = [all_angles[i] for i in indices]
        self.n_angles = len(self.angles)

        # Precompute direction vectors  (n_angles, 3) each
        theta_l = np.array([a[0] for a in self.angles], dtype=np.float64)
        phi_l = np.array([a[1] for a in self.angles], dtype=np.float64)
        theta_v = np.array([a[2] for a in self.angles], dtype=np.float64)
        phi_v = np.array([a[3] for a in self.angles], dtype=np.float64)

        self.wi_all = _sph2cart(theta_l, phi_l)  # (n_angles, 3)
        self.wo_all = _sph2cart(theta_v, phi_v)  # (n_angles, 3)

        # Preload all valid images into memory directly
        print(f"Loading {self.n_angles} images into memory... (This may take a few minutes)")
        self.rgbs = np.empty((self.n_angles, self.n_pixels, 3), dtype=np.float32)
        for i, a in enumerate(tqdm(self.angles, desc="Loading BTF angles")):
            img = self.btf.angles_to_image(*a)  # returns BGR (OpenCV convention)
            img = img[:, :, ::-1].copy()         # BGR → RGB
            np.clip(img, 0.0, None, out=img)
            self.rgbs[i] = img.reshape(self.n_pixels, 3)


        print("Loading complete.")

        total_obs = self.n_angles * self.n_pixels
        print(f"  {split}: {self.n_pixels:,} pixels × {self.n_angles} angle combos "
              f"= {total_obs:,} observations ({(self.rgbs.nbytes / 1e9):.2f} GB)")
        print(f"  Image shape: {self.H}×{self.W}, LDR float32")
        print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    def set_step(self, step: int):
        """Compatibility with trainer on_train_batch_start."""
        pass

    def __len__(self):
        return 1_000_000

    # ------------------------------------------------------------------
    def _sample_batch(self, n_rays):
        # Random angle indices and pixel indices
        angle_i = np.random.randint(0, self.n_angles, n_rays)
        pix_i = np.random.randint(0, self.n_pixels, n_rays)

        # Gather directions
        wi = self.wi_all[angle_i]       # (n_rays, 3)
        wo = self.wo_all[angle_i]       # (n_rays, 3)

        # Gather RGB values (vectorized from preloaded array)
        rgbs = self.rgbs[angle_i, pix_i]

        # Point IDs are just the flat pixel indices
        point_ids = pix_i.astype(np.int64)

        # Normal is always (0,0,1) for flat BTF samples
        normal = np.zeros((n_rays, 3), dtype=np.float32)
        normal[:, 2] = 1.0

        return {
            'wi':         torch.from_numpy(wi).float(),
            'wo':         torch.from_numpy(wo).float(),
            'rgbs':       torch.from_numpy(rgbs).float(),
            'point_ids':  torch.from_numpy(point_ids).long(),
            'gt_normals': torch.from_numpy(normal).float(),
        }

    # ------------------------------------------------------------------
    def __iter__(self):
        while True:
            yield self._sample_batch(self.rays_num)


# ---------------------------------------------------------------------------
# UBOBTFValDataset  (Dataset, one full image per __getitem__)
# ---------------------------------------------------------------------------

class UBOBTFValDataset(Dataset):
    """Validation dataset for UBO2014 BTF single-material overfitting.

    Returns **all** held-out angle combos so val metrics (loss / PSNR) are
    computed on the full validation set. ``valid_num`` is exposed for the
    trainer to gate per-view image / JSON saving — it does NOT subset the
    metric computation.

    Each ``__getitem__`` returns all pixels (H*W) for one angle combo,
    together with ``img_hw`` for 2-D image reconstruction.
    """

    def __init__(self, cfg, btf_path: str):
        from btf_extractor import Ubo2014

        self.cfg = cfg
        self.valid_num = getattr(cfg.data, 'valid_num', 10)
        self.val_ratio = getattr(cfg.data, 'val_view_ratio', 0.2)
        self.val_seed = getattr(cfg.data, 'val_seed', 42)

        print(f"\n{'='*60}")
        print(f"UBOBTFValDataset  |  {Path(btf_path).stem}")
        print(f"{'='*60}")

        # Load BTF
        btf = Ubo2014(btf_path)
        self.H, self.W, _ = btf.img_shape
        self.n_pixels = self.H * self.W

        # Reproduce the held-out angle split — keep ALL val angles
        all_angles = sorted(btf.angles_set)
        n_total = len(all_angles)
        rng = np.random.RandomState(self.val_seed)
        perm = rng.permutation(n_total)
        n_val = max(1, int(n_total * self.val_ratio))
        val_indices = perm[:n_val]   # keep random permutation order so the
                                     # first valid_num items (used for image
                                     # saving) are representative across angle
                                     # space, not clustered at low indices

        self.angles = [all_angles[i] for i in val_indices]
        self.n_angles = len(self.angles)
        n_save = min(self.valid_num, self.n_angles) if self.valid_num > 0 else self.n_angles
        print(f"  {self.n_angles} val angle combos for metrics; "
              f"saving images/JSON for first {n_save}")
        print(f"  ({self.n_pixels:,} pixels each, {self.H}×{self.W})")

        # Per-angle direction vectors (small, kept in RAM)
        theta_l = np.array([a[0] for a in self.angles], dtype=np.float64)
        phi_l   = np.array([a[1] for a in self.angles], dtype=np.float64)
        theta_v = np.array([a[2] for a in self.angles], dtype=np.float64)
        phi_v   = np.array([a[3] for a in self.angles], dtype=np.float64)
        self.wi_vecs = _sph2cart(theta_l, phi_l)  # (n_angles, 3)
        self.wo_vecs = _sph2cart(theta_v, phi_v)  # (n_angles, 3)

        # Preload all val images flat (n_angles, n_pixels, 3) — like train dataset
        print(f"Loading {self.n_angles} val images into memory...")
        self.rgbs_all = np.empty((self.n_angles, self.n_pixels, 3), dtype=np.float32)
        for i, a in enumerate(tqdm(self.angles, desc="Loading val BTF angles")):
            img = btf.angles_to_image(*a)  # BGR
            img = img[:, :, ::-1].copy()    # BGR → RGB
            np.clip(img, 0.0, None, out=img)
            self.rgbs_all[i] = img.reshape(self.n_pixels, 3)

        # Shared per-pixel arrays — built once, cloned per __getitem__ call
        self._point_ids_template = np.arange(self.n_pixels, dtype=np.int64)
        normal_template = np.zeros((self.n_pixels, 3), dtype=np.float32)
        normal_template[:, 2] = 1.0
        self._gt_normals_template = normal_template

        # Pre-format labels
        self.labels = [
            f"tl{a[0]:.0f}_pl{a[1]:.0f}_tv{a[2]:.0f}_pv{a[3]:.0f}"
            for a in self.angles
        ]

        del btf  # free decoder
        print(f"UBOBTFValDataset ready  ({self.n_angles} images, "
              f"{self.rgbs_all.nbytes / 1e9:.2f} GB)\n{'='*60}\n")

    # ------------------------------------------------------------------
    def __len__(self):
        return self.n_angles

    def __getitem__(self, idx):
        wi_vec = self.wi_vecs[idx]   # (3,)
        wo_vec = self.wo_vecs[idx]
        rgbs   = self.rgbs_all[idx]  # (n_pixels, 3)

        wi = np.broadcast_to(wi_vec[None, :], (self.n_pixels, 3)).copy()
        wo = np.broadcast_to(wo_vec[None, :], (self.n_pixels, 3)).copy()

        return {
            'wi':         torch.from_numpy(wi).float(),
            'wo':         torch.from_numpy(wo).float(),
            'rgbs':       torch.from_numpy(rgbs.copy()).float(),
            'point_ids':  torch.from_numpy(self._point_ids_template.copy()).long(),
            'gt_normals': torch.from_numpy(self._gt_normals_template.copy()).float(),
            'img_hw':     torch.tensor([self.H, self.W]),
            'label':      self.labels[idx],
        }
