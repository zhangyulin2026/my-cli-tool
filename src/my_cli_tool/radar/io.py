"""雷达数据读写：原始基数据解码（可选 cinrad）与 netCDF 存取。"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np

from .volume import VolumeScan


def decode_radar_file(path: str | os.PathLike, drange: float = 230.0) -> VolumeScan:
    """读取 CINRAD 雷达基数据并转成 VolumeScan。

    需要可选依赖 `cinrad`（PyCINRAD）。未安装时给出明确的安装提示。

    Parameters
    ----------
    path : str or PathLike
        雷达基数据文件路径。
    drange : float
        读取的最大距离（km），默认 230。

    Returns
    -------
    VolumeScan
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"雷达文件不存在：{path}")

    try:
        import cinrad
        from cinrad.io import CinradReader, StandardData
    except ImportError as exc:
        raise RuntimeError(
            "读取原始雷达基数据需要 PyCINRAD：\n"
            "    pip install cinrad\n"
            "若暂无真实数据，可先用 `radar demo` 生成合成体扫体验完整流程。"
        ) from exc

    # 老格式用 CinradReader，新标准格式用 StandardData
    try:
        f = StandardData(str(path))
    except Exception:
        f = CinradReader(str(path))

    elevation = np.asarray(f.elevation, dtype=float)
    # 取每个仰角的 REF 数据
    try:
        tilts = list(f.iter_tilt(drange, "REF"))
    except Exception:
        tilts = [f.get_data(i, drange, "REF") for i in f.angleindex_r]

    # 统一到 (n_elev, n_range, n_azimuth)
    ref_stack = []
    for t in tilts:
        arr = t["REF"].values if hasattr(t, "values") or hasattr(t, "__getitem__") else t
        ref_stack.append(np.asarray(arr, dtype=float))
    ref = np.stack(ref_stack, axis=0)

    # 坐标信息：从第一段数据中提取
    first = tilts[0]
    try:
        distance = np.asarray(first["distance"].values, dtype=float)
        azimuth = np.asarray(first["azimuth"].values, dtype=float)
        azimuth = np.rad2deg(azimuth)  # cinrad 中方位角为弧度
    except Exception:
        n_range, n_az = ref.shape[1], ref.shape[2]
        distance = np.linspace(0.5, drange, n_range) * 1000.0
        azimuth = np.arange(n_az, dtype=float)

    lat = getattr(f, "latitude", 0.0) or 0.0
    lon = getattr(f, "longitude", 0.0) or 0.0
    scan_time = getattr(f, "scan_time", None) or datetime.now()

    return VolumeScan(
        reflectivity=ref,
        elevation=elevation[: ref.shape[0]],
        distance=distance[: ref.shape[1]],
        azimuth=azimuth[: ref.shape[2]],
        latitude=float(lat),
        longitude=float(lon),
        radar_height=0.0,
        scan_time=scan_time,
        name=path.name,
    )


def save_netcdf(
    vscan: VolumeScan,
    products: dict[str, np.ndarray],
    path: str | os.PathLike,
) -> Path:
    """把体扫与派生产品存成 netCDF 文件。

    Parameters
    ----------
    vscan : VolumeScan
        体扫数据。
    products : dict
        产品名 -> 二维数组，如 {"CR": ..., "ET": ..., "VIL": ...}。
    path : str or PathLike
        输出 .nc 路径。

    Returns
    -------
    Path
        实际输出路径。
    """
    import xarray as xr

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 产品二维坐标 (distance, azimuth)
    coords = {
        "distance": ("distance", vscan.distance, {"units": "m", "long_name": "距离库"}),
        "azimuth": ("azimuth", vscan.azimuth, {"units": "degree", "long_name": "方位角"}),
    }
    data_vars: dict = {}
    for name, arr in products.items():
        arr = np.asarray(arr)
        if arr.shape != (vscan.distance.size, vscan.azimuth.size):
            raise ValueError(f"产品 {name} 形状 {arr.shape} 与极坐标网格不符")
        data_vars[name] = (
            ("distance", "azimuth"),
            arr,
            {"long_name": {"CR": "组合反射率", "ET": "回波顶高", "VIL": "垂直积分液态水"}.get(name, name)},
        )

    # 原始反射率体扫
    data_vars["REF"] = (
        ("elevation", "distance", "azimuth"),
        vscan.reflectivity,
        {"units": "dBZ", "long_name": "反射率因子"},
    )

    ds = xr.Dataset(
        data_vars,
        coords={
            **coords,
            "elevation": ("elevation", vscan.elevation, {"units": "degree", "long_name": "仰角"}),
        },
        attrs={
            "title": "雷达体扫及派生产品（my-cli-tool 生成）",
            "source": vscan.name,
            "scan_time": vscan.scan_time.isoformat(),
            "latitude": vscan.latitude,
            "longitude": vscan.longitude,
            "radar_height_m": vscan.radar_height,
            "generated_by": "my-cli-tool radar",
        },
    )
    ds.to_netcdf(path, engine="netcdf4")
    return path


def load_netcdf(path: str | os.PathLike) -> tuple[VolumeScan, dict[str, np.ndarray]]:
    """读取由 save_netcdf 写出的文件，返回体扫与产品字典。"""
    import xarray as xr

    ds = xr.load_dataset(path)
    vscan = VolumeScan(
        reflectivity=ds["REF"].values,
        elevation=ds["elevation"].values,
        distance=ds["distance"].values,
        azimuth=ds["azimuth"].values,
        latitude=float(ds.attrs.get("latitude", 0.0)),
        longitude=float(ds.attrs.get("longitude", 0.0)),
        radar_height=float(ds.attrs.get("radar_height_m", 0.0)),
        scan_time=datetime.fromisoformat(ds.attrs["scan_time"]) if "scan_time" in ds.attrs else datetime.now(),
        name=ds.attrs.get("source", Path(path).name),
    )
    products = {}
    for name in ("CR", "ET", "VIL"):
        if name in ds:
            products[name] = ds[name].values
    return vscan, products
