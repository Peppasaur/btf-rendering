from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.spatial import KDTree


BTF_MAX_CHANNEL_COUNT = 3


def _sphere_to_dir(theta: float, phi: float) -> tuple[float, float, float]:
    sin_theta = np.sin(theta)
    return (
        float(np.cos(phi) * sin_theta),
        float(np.sin(phi) * sin_theta),
        float(np.cos(theta)),
    )


def _cartesian_to_spherical_deg(xyz: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    theta = np.rad2deg(np.arccos(np.clip(xyz[:, 2], -1.0, 1.0)))
    phi = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360.0
    return np.array((theta, phi), dtype=np.float32).T.round(1)


def _decode_c_string(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("latin1", errors="replace")


def _dtype_from_scalar_size(size: int) -> np.dtype[Any]:
    if size == 2:
        return np.dtype("<f2")
    if size == 4:
        return np.dtype("<f4")
    if size == 8:
        return np.dtype("<f8")
    raise ValueError(f"Unsupported UBO2014 scalar size: {size}")


@dataclass(frozen=True)
class _ChannelFactors:
    u: npt.NDArray[Any]
    sxv: npt.NDArray[Any]
    component_count: int


class Ubo2014:
    """Reader/sampler for UBO2014 ``.btf`` files in DFMF08FC format.

    The UBO2014 files are stored as per-channel low-rank matrix factorizations.
    Expanding them into one image for every light/view pair would require tens
    of gigabytes, so this class evaluates only the requested texels.
    """

    color_space = "linear"
    channel_order = "BGR"

    def __init__(self, file_btf: str | Path, k: int = 4, p: float = 4.0, chunk_size: int = 8192) -> None:
        self.filepath = Path(file_btf)
        self.k = max(1, int(k))
        self.p = float(p)
        self.chunk_size = max(1, int(chunk_size))

        self._data = np.memmap(self.filepath, dtype=np.uint8, mode="r")
        self._parse()
        self._build_angle_tree()

    def _unpack_from(self, fmt: str, offset: int) -> tuple[Any, ...]:
        return struct.unpack_from("<" + fmt, self._data, offset)

    def _parse(self) -> None:
        offset = 0

        if bytes(self._data[offset : offset + 1]) != b"!":
            raise ValueError(f"{self.filepath} is not a BTF file")
        offset += 1

        signature = bytes(self._data[offset : offset + 4])
        offset += 4
        if signature != b"DFMF":
            raise ValueError(f"Unsupported BTF signature {signature!r}; expected DFMF")

        marker = bytes(self._data[offset : offset + 4])
        offset += 4
        if marker != b"08FC":
            raise ValueError(f"Unsupported DFMF marker {marker!r}; expected 08FC")

        rotations_included = False
        if bytes(self._data[offset : offset + 1]) == b"R":
            rotations_included = True
            offset += 1

        header_start = offset
        header_size, version = self._unpack_from("II", offset)
        offset += 8
        self.measurement_setup = _decode_c_string(bytes(self._data[offset : offset + 80]))
        offset += 80
        self.image_sensor = _decode_c_string(bytes(self._data[offset : offset + 80]))
        offset += 80
        self.light_source = _decode_c_string(bytes(self._data[offset : offset + 80]))
        offset += 80
        self.ppmm, rgb_x, rgb_y, rgb_z = self._unpack_from("ffff", offset)
        self.rgb = (rgb_x, rgb_y, rgb_z)
        offset += 16

        self.cosine_flag = 0
        if version > 1:
            (self.cosine_flag,) = self._unpack_from("I", offset)
            offset += 4

        self.xml_offset = offset
        self.xml_length = 0
        if version > 2:
            (self.xml_length,) = self._unpack_from("I", offset)
            offset += 4 + self.xml_length

        if version > 3:
            (self.channel_count,) = self._unpack_from("I", offset)
            offset += 4
            self.channels = []
            for _ in range(self.channel_count):
                (channel_name_size,) = self._unpack_from("I", offset)
                offset += 4
                channel_name = bytes(self._data[offset : offset + channel_name_size]).decode("latin1", errors="replace")
                offset += channel_name_size
                self.channels.append(channel_name)
        else:
            self.channel_count = 3
            self.channels = ["R", "G", "B"]

        if self.channel_count > BTF_MAX_CHANNEL_COUNT:
            raise ValueError(f"Unsupported channel count {self.channel_count}")

        expected_header_end = header_start + header_size
        if offset != expected_header_end:
            raise ValueError(
                f"Invalid BTF header size: read {offset - header_start} bytes, "
                f"header declares {header_size} bytes"
            )

        (self.view_count,) = self._unpack_from("I", offset)
        offset += 4

        views = np.empty((self.view_count, 3), dtype=np.float32)
        lights: npt.NDArray[np.float32] | None = None
        for view_idx in range(self.view_count):
            theta, phi = self._unpack_from("ff", offset)
            offset += 8
            views[view_idx] = _sphere_to_dir(theta, phi)

            (num_lights,) = self._unpack_from("I", offset)
            offset += 4
            if lights is None:
                lights = np.empty((num_lights, 3), dtype=np.float32)
                for light_idx in range(num_lights):
                    theta, phi = self._unpack_from("ff", offset)
                    offset += 8
                    lights[light_idx] = _sphere_to_dir(theta, phi)
            else:
                if len(lights) != num_lights:
                    raise ValueError("BTF file uses a varying light count per view, which is unsupported")
                offset += 8 * num_lights

        if lights is None:
            raise ValueError("BTF file does not contain any light directions")

        self.views = views
        self.lights = lights
        self.light_count = len(lights)
        self.light_angles = _cartesian_to_spherical_deg(self.lights)
        self.view_angles = _cartesian_to_spherical_deg(self.views)

        self.width, self.height = self._unpack_from("II", offset)
        offset += 8
        self.img_shape = (self.height, self.width, self.channel_count)

        self.rotations = None
        if rotations_included:
            (num_rotations,) = self._unpack_from("I", offset)
            offset += 4
            rotation_values = num_rotations * 9
            if rotation_values:
                self.rotations = np.ndarray((num_rotations, 3, 3), dtype=np.dtype("<f4"), buffer=self._data, offset=offset)
                offset += rotation_values * 4

        (self.num_components,) = self._unpack_from("I", offset)
        offset += 4
        (self.color_model,) = self._unpack_from("I", offset)
        offset += 4
        self.color_mean = np.array(self._unpack_from("fff", offset), dtype=np.float32)
        offset += 12
        self.color_transform = np.array(self._unpack_from("fffffffff", offset), dtype=np.float32).reshape(3, 3)
        offset += 36

        expected_row_count = self.light_count * self.view_count
        expected_column_count = self.width * self.height

        self._factors: list[_ChannelFactors] = []
        self.data_size = 0
        for channel_idx in range(self.channel_count):
            scalar_size = int(self._data[offset])
            offset += 1
            if self.data_size == 0:
                self.data_size = scalar_size
            elif self.data_size != scalar_size:
                raise ValueError("Mixed scalar sizes in one UBO2014 file are unsupported")

            (component_count,) = self._unpack_from("I", offset)
            offset += 4
            num_rows, num_columns = self._unpack_from("II", offset)
            offset += 8

            if num_rows != expected_row_count:
                raise ValueError(
                    f"Invalid row count for channel {channel_idx}: "
                    f"{num_rows}, expected {expected_row_count}"
                )
            if num_columns != expected_column_count:
                raise ValueError(
                    f"Invalid column count for channel {channel_idx}: "
                    f"{num_columns}, expected {expected_column_count}"
                )

            offset += component_count * scalar_size  # singular values; S is already folded into SxV

            dtype = _dtype_from_scalar_size(scalar_size)
            u_size = num_rows * component_count * scalar_size
            u = np.ndarray((num_rows, component_count), dtype=dtype, buffer=self._data, offset=offset)
            offset += u_size

            sxv_size = num_columns * component_count * scalar_size
            sxv = np.ndarray((num_columns, component_count), dtype=dtype, buffer=self._data, offset=offset)
            offset += sxv_size

            self._factors.append(_ChannelFactors(u=u, sxv=sxv, component_count=component_count))

        if offset != self._data.size:
            raise ValueError(f"Did not consume the full BTF file: ended at {offset}, file has {self._data.size} bytes")

    def _build_angle_tree(self) -> None:
        light_points = np.repeat(self.lights, self.view_count, axis=0)
        view_points = np.tile(self.views, (self.light_count, 1))
        points6 = np.concatenate([light_points, view_points], axis=1).astype(np.float32, copy=False)

        self._tree = KDTree(points6)
        self._point_light_indices = np.repeat(np.arange(self.light_count, dtype=np.uint32), self.view_count)
        self._point_view_indices = np.tile(np.arange(self.view_count, dtype=np.uint32), self.light_count)

        angle_pairs = np.concatenate(
            [
                np.repeat(self.light_angles, self.view_count, axis=0),
                np.tile(self.view_angles, (self.light_count, 1)),
            ],
            axis=1,
        )
        self.angles = [tuple(map(float, row)) for row in angle_pairs]
        self.angles_set = frozenset(self.angles)

    def _texel_indices(self, uv: npt.NDArray[np.float32]) -> npt.NDArray[np.uint32]:
        u = uv[..., 0]
        v = uv[..., 1]

        x = np.clip(np.mod(u * (self.width - 1), self.width).astype(np.uint32), 0, self.width - 1)
        y = np.clip(np.mod(v * (self.height - 1), self.height).astype(np.uint32), 0, self.height - 1)

        # The reference UBO2014 reader flips the image origin after loading. Keep
        # that convention without copying the SxV matrix.
        storage_y = self.height - 1 - y
        return storage_y * self.width + x

    def _fetch_rgb_neighbors(
        self,
        light_indices: npt.NDArray[np.uint32],
        view_indices: npt.NDArray[np.uint32],
        xy_indices: npt.NDArray[np.uint32],
    ) -> npt.NDArray[np.float32]:
        lv_indices = view_indices.astype(np.uint32, copy=False) * self.light_count + light_indices.astype(np.uint32, copy=False)
        values = np.empty((*lv_indices.shape, self.channel_count), dtype=np.float32)

        xy = xy_indices[..., np.newaxis]
        for channel_idx, factors in enumerate(self._factors):
            u = factors.u[lv_indices].astype(np.float32, copy=False)
            sxv = factors.sxv[xy].astype(np.float32, copy=False)
            values[..., channel_idx] = np.sum(u * sxv, axis=-1, dtype=np.float32)

        return self._to_rgb(values)

    def _to_rgb(self, values: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if self.color_model == 0:
            rgb = values
        elif self.color_model == 11:
            eps = np.float32(1e-5)
            y = np.exp(values[..., 0], dtype=np.float32) - eps
            u = values[..., 1] * y + eps
            v = values[..., 2] * y + eps

            rgb = np.empty_like(values, dtype=np.float32)
            rgb[..., 0] = y + np.float32(1.13983) * v
            rgb[..., 1] = y - np.float32(0.39465) * u - np.float32(0.5806) * v
            rgb[..., 2] = y + np.float32(2.03211) * u
            rgb = np.clip(rgb, 0.0, 1.0, out=rgb)
        else:
            raise ValueError(f"Unsupported UBO2014 color model: {self.color_model}")

        return rgb

    def _query_chunk(
        self,
        wi: npt.NDArray[np.float32],
        wr: npt.NDArray[np.float32],
        uv: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        points = np.concatenate([wi, wr], axis=-1)
        distances, point_indices = self._tree.query(points, k=self.k, p=2, workers=-1)

        distances = np.asarray(distances, dtype=np.float32)
        point_indices = np.asarray(point_indices)
        if self.k == 1:
            distances = distances[..., np.newaxis]
            point_indices = point_indices[..., np.newaxis]

        light_indices = self._point_light_indices[point_indices]
        view_indices = self._point_view_indices[point_indices]
        xy_indices = self._texel_indices(uv)

        rgb_neighbors = self._fetch_rgb_neighbors(light_indices, view_indices, xy_indices)
        if self.k == 1:
            rgb = rgb_neighbors[:, 0, :]
        else:
            exact = distances <= 1e-8
            has_exact = np.any(exact, axis=-1, keepdims=True)
            inverse = 1.0 / np.maximum(distances, 1e-8) ** self.p
            weights = np.where(has_exact, exact.astype(np.float32), inverse.astype(np.float32))
            rgb = np.sum(rgb_neighbors * weights[..., np.newaxis], axis=-2) / np.sum(weights, axis=-1, keepdims=True)

        return rgb[..., ::-1].astype(np.float32, copy=False)  # RGB -> BGR

    def __call__(self, wi: npt.ArrayLike, wr: npt.ArrayLike, uv: npt.ArrayLike) -> npt.NDArray[np.float32]:
        wi = np.asarray(wi, dtype=np.float32)
        wr = np.asarray(wr, dtype=np.float32)
        uv = np.asarray(uv, dtype=np.float32)

        if wi.ndim == 1:
            wi = wi[np.newaxis, :]
            wr = wr[np.newaxis, :]
            uv = uv[np.newaxis, :]

        result = np.empty((wi.shape[0], self.channel_count), dtype=np.float32)
        for begin in range(0, wi.shape[0], self.chunk_size):
            end = min(begin + self.chunk_size, wi.shape[0])
            result[begin:end] = self._query_chunk(wi[begin:end], wr[begin:end], uv[begin:end])
        return result

    def angles_to_image(self, tl: float, pl: float, tv: float, pv: float) -> npt.NDArray[np.float32]:
        key = (round(float(tl), 1), round(float(pl), 1), round(float(tv), 1), round(float(pv), 1))
        try:
            point_idx = self.angles.index(key)
        except ValueError as exc:
            raise ValueError(f"Condition {key} does not exist in '{self.filepath}'.") from exc

        light_idx = int(self._point_light_indices[point_idx])
        view_idx = int(self._point_view_indices[point_idx])
        x, y = np.meshgrid(np.arange(self.width, dtype=np.float32), np.arange(self.height, dtype=np.float32))
        uv = np.stack([x / max(self.width - 1, 1), y / max(self.height - 1, 1)], axis=-1).reshape(-1, 2)

        light = np.broadcast_to(self.lights[light_idx], (uv.shape[0], 3))
        view = np.broadcast_to(self.views[view_idx], (uv.shape[0], 3))
        return self(light, view, uv).reshape(self.height, self.width, self.channel_count)
