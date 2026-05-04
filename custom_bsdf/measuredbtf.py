from pathlib import Path

import numpy as np
import mitsuba as mi
import drjit as dr

from .microfacet_sampling import MicrofacetSampling

from .btf_interpolator import BtfInterpolator
from .ubo2003 import Ubo2003
from .ubo import UBOBTFInterpolator


def _drjit_array_to_numpy(value, components: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != components:
            raise ValueError(f"Expected {components} components, got shape {arr.shape}")
        return arr[np.newaxis, :]

    if arr.shape[-1] == components:
        return arr.reshape(-1, components)
    if arr.shape[0] == components:
        return arr.T

    raise ValueError(f"Cannot convert Dr.Jit array with shape {arr.shape} to (*, {components})")


class MeasuredBTF(MicrofacetSampling):
    def __init__(self, props: mi.Properties) -> None:
        super().__init__(props)

        self.m_filename: str = props["filename"]  # Path to the BTF file
        self.m_scale: float = props.get("scale", 1.0)  # Scale factor for reflectance
        self.m_p: float = props.get("p", 4.0)  # Power parameter
        self.m_k: int = props.get("k", 4)  # Number of nearest neighbors
        self.m_gamma: float = props.get("gamma", 2.2)  # Gamma correction
        self.m_chunk_size: int = props.get("chunk_size", 8192)  # BTF lookup chunk size

        to_uv = props.get("to_uv", mi.ScalarTransform4f())
        self.m_transform = mi.Transform3f(to_uv.extract().matrix)

        if Path(self.m_filename).suffix.lower() == ".btf":
            self.btf_interp = UBOBTFInterpolator(
                self.m_filename,
                k=self.m_k,
                p=self.m_p,
                chunk_size=self.m_chunk_size,
            )
            self.m_color_space = self.btf_interp.color_space
        else:
            ubo = Ubo2003(self.m_filename)
            images = ubo.images
            angles = ubo.angles
            self.btf_interp = BtfInterpolator(images, angles, k=self.m_k, p=self.m_p)
            self.m_color_space = "srgb" if np.issubdtype(images.dtype, np.integer) else "linear"

    def eval(self, ctx: mi.BSDFContext, si: mi.SurfaceInteraction3f, wo: mi.Vector3f, active: mi.Mask) -> mi.Spectrum:
        cos_theta_i = mi.Frame3f.cos_theta(si.wi)
        cos_theta_o = mi.Frame3f.cos_theta(wo)
        active &= (cos_theta_i > 0.0) & (cos_theta_o > 0.0)

        if (dr.none(active)) or (not ctx.is_enabled(mi.BSDFFlags.GlossyReflection)):
            return 0.0

        uv = self.m_transform.transform_affine(si.uv)

        # Convert to numpy arrays for BTF lookup
        wl = _drjit_array_to_numpy(wo, 3)  # (N, 3)
        wv = _drjit_array_to_numpy(si.wi, 3)  # (N, 3)
        uv = _drjit_array_to_numpy(uv, 2)  # (N, 2)
        bgr = self.btf_interp(wl, wv, uv)

        bgr = bgr.astype(np.float32, copy=False)
        if self.m_color_space == "srgb":
            bgr = (bgr * (self.m_scale / 255.0)) ** self.m_gamma
        else:
            bgr = bgr * self.m_scale
        rgb = bgr[..., ::-1]  # BGR -> RGB

        value = mi.Color3f(rgb) * dr.inv_pi

        return mi.depolarizer(value) & active
