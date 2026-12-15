"""雷达数据读写：原始基数据解码（可选 cinrad）与 netCDF 存取。"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np

from .volume import VolumeScan


def _first_valid(dataset, ds_names, reader, reader_names):
    """依次从 dataset 变量、reader 属性中取第一个存在的非空值。"""
    for n in ds_names:
        try:
            v = dataset[n].values
            val = float(np.asarray(v).flat[0])
            if np.isfinite(val):
                return val
        except Exception:
            pass
    for n in reader_names:
        v = getattr(reader, n, None)
        if v is not None:
            try:
                val = float(np.asarray(v).flat[0])
                if np.isfinite(val):
                    return val
            except Exception:
                pass
    return None


def _extract_elevation(reader, reader_kind: str, n_elev: int):
    """提取反射率各层的仰角（度）。

    老格式 CinradReader：reader.el 已是"度"（全部层），angleindex_r 给出反射率层索引。
    新格式 StandardData：get_elevation_angles() 返回弧度，需转度。
    """
    # 老格式：el 由 cinrad 源码 el=elevation×ANGLE_CONVERSION 算出，单位就是度
    el = getattr(reader, "el", None)
    if el is not None:
        el = np.asarray(el, dtype=float)
        idx = getattr(reader, "angleindex_r", None)
        if idx is not None and len(idx) >= n_elev:
            return el[np.asarray(idx, dtype=int)[:n_elev]]
        return el[:n_elev]

    # 新格式：尝试现成方法
    getter = getattr(reader, "get_elevation_angles", None)
    if getter is not None:
        try:
            elev = np.asarray(getter(), dtype=float)
            elev = np.rad2deg(elev) if np.nanmax(elev) <= 2 * np.pi else elev
            return elev[:n_elev]
        except Exception:
            pass
    elev = getattr(reader, "elevation", None)
    if elev is not None:
        return np.asarray(elev, dtype=float)[:n_elev]
    # 兜底：均匀分配
    return np.linspace(0.5, 4.5, n_elev)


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

    # 老格式(SA/SC/CC)用 CinradReader，新标准格式用 StandardData。
    # 两者的 iter_tilt / get_data 接口一致，但元数据属性名不同，下面统一兼容。
    try:
        f = StandardData(str(path))
        reader_kind = "standard"
    except Exception:
        f = CinradReader(str(path))
        reader_kind = "legacy"

    # 取每个仰角的 REF：iter_tilt 返回含 REF/distance/azimuth 的 xarray.Dataset
    tilts = list(f.iter_tilt(drange, "REF"))
    if not tilts:
        raise RuntimeError("未能从雷达文件中读出任何 REF 仰角层")

    # cinrad 的 REF 布局是 (azimuth, distance)，转置为本项目约定的 (distance, azimuth)
    # 最终堆叠成 (n_elev, n_range, n_azimuth)
    ref_stack = [np.asarray(t["REF"].values, dtype=float).T for t in tilts]
    ref = np.stack(ref_stack, axis=0)
    n_elev = ref.shape[0]

    # 距离库：cinrad 返回 km -> 转为 m；方位角：弧度 -> 度
    first = tilts[0]
    distance = np.asarray(first["distance"].values, dtype=float) * 1000.0
    azimuth = np.rad2deg(np.asarray(first["azimuth"].values, dtype=float))

    # 仰角（度）：从 reader 取全部层仰角（弧度），按反射率层索引配对。
    # 老格式 CinradReader 用 el(弧度)+angleindex_r；新格式 StandardData 直接给度。
    elevation = _extract_elevation(f, reader_kind, n_elev)

    # 站点元数据：优先从 tilt 的变量取，再退回 reader 属性（各版本命名不一）
    lat = _first_valid(first, ("latitude",), f, ("stationlat", "latitude"))
    lon = _first_valid(first, ("longitude",), f, ("stationlon", "longitude"))
    height = _first_valid(first, ("height",), f, ("radarheight", "antenna_height"))
    scan_time = (
        getattr(f, "scantime", None)
        or getattr(f, "scan_time", None)
        or datetime.now()
    )

    return VolumeScan(
        reflectivity=ref,
        elevation=elevation[:n_elev],
        distance=distance[: ref.shape[1]],
        azimuth=azimuth[: ref.shape[2]],
        latitude=float(lat or 0.0),
        longitude=float(lon or 0.0),
        radar_height=float(height or 0.0),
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
