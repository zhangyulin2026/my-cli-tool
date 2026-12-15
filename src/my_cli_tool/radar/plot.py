"""雷达产品可视化：极坐标 PPI 图（纯 matplotlib，无 cartopy 依赖）。"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .volume import VolumeScan

# 反射率配色（简化版 NWS 色阶）
_REF_LEVELS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70]
_REF_COLORS = [
    "#04e9e7", "#019ff4", "#0300f4", "#02fd02", "#01c501", "#008e00",
    "#fdf802", "#e5bc00", "#fd9500", "#fd0000", "#d40000", "#bc0000", "#f800fd",
]

# 方位角刻度标签
_DIRECTIONS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


@lru_cache(maxsize=1)
def _chinese_font() -> str | None:
    """探测系统可用的中文字体，返回字体名；找不到返回 None。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei", "SimHei", "KaiTi", "FangSong",
        "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def plot_ppi(
    field: np.ndarray,
    vscan: VolumeScan,
    path: str | os.PathLike,
    title: str = "PPI",
    max_range_km: float | None = None,
    cmap: str | None = None,
) -> Path:
    """绘制极坐标 PPI 图并保存为图片。

    Parameters
    ----------
    field : array, shape (n_range, n_azimuth)
        待绘制的二维场（CR / 某仰角 REF / VIL 等）。
    vscan : VolumeScan
        体扫（提供距离、方位角坐标）。
    path : str or PathLike
        输出图片路径（.png / .jpg / .pdf 等）。
    title : str
        图标题。
    max_range_km : float, optional
        显示的最大距离（km），默认全部。
    cmap : str, optional
        自定义 colormap 名称；默认对反射率用内置色阶。

    Returns
    -------
    Path
        输出路径。
    """
    import matplotlib

    matplotlib.use("Agg")  # 无界面后端
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 中文字体：有则设置，无则不显示中文（避免豆腐块）
    font = _chinese_font()
    if font:
        plt.rcParams["font.sans-serif"] = [font]
        plt.rcParams["axes.unicode_minus"] = False
        display_name = vscan.name
    else:
        display_name = "Radar Volume"

    field = np.ma.masked_invalid(np.asarray(field, dtype=float))

    # 距离（km）
    r_km = vscan.distance / 1000.0
    if max_range_km is not None:
        idx = r_km <= max_range_km
        r_km = r_km[idx]
        field = field[idx]

    n_range = r_km.size
    n_az = field.shape[1]

    # 方位角按单调递增排序（雷达数据可能乱序），同步重排数据列
    az_deg = np.asarray(vscan.azimuth, dtype=float) % 360.0
    order = np.argsort(az_deg)
    field = field[:, order]

    # 方位角边界：严格从 0 到 2π 均分成 n_az+1 个边界，首尾精确闭合，
    # 避免 polar 投影出现接缝。数据列已按方位角排序，假定均匀采样。
    theta_edges = np.linspace(0.0, 2.0 * np.pi, n_az + 1)

    # 距离边界：从 0 到最大距离均分，与数据行数匹配
    r_edges = np.linspace(0.0, r_km.max(), n_range + 1)

    R, Theta = np.meshgrid(r_edges, theta_edges, indexing="ij")

    fig = plt.figure(figsize=(9, 8), dpi=130)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")   # 0° 朝北
    ax.set_theta_direction(-1)        # 顺时针

    if cmap:
        pcm = ax.pcolormesh(Theta, R, field, cmap=cmap, shading="flat")
    elif title.startswith("REF") or title == "CR":
        # 反射率类：使用离散气象色阶
        cmap_ref = LinearSegmentedColormap.from_list(
            "ref", _REF_COLORS, N=len(_REF_LEVELS) - 1
        )
        norm = BoundaryNorm(_REF_LEVELS, cmap_ref.N)
        pcm = ax.pcolormesh(Theta, R, field, cmap=cmap_ref, norm=norm, shading="flat")
    else:
        # ET / VIL 等连续量：线性色阶 + 自适应范围
        finite = field.compressed() if np.ma.isMaskedArray(field) else field[np.isfinite(field)]
        vmax = float(np.nanmax(finite)) if finite.size else 1.0
        pcm = ax.pcolormesh(Theta, R, field, cmap="viridis", vmin=0, vmax=vmax, shading="flat")

    ax.set_rlim(0, r_km.max())
    ticks = np.linspace(0, r_km.max(), 5)[1:]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(v)}km" for v in ticks], fontsize=8)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
    ax.set_xticklabels(_DIRECTIONS)

    cb = fig.colorbar(pcm, ax=ax, pad=0.1, shrink=0.75)
    cb.set_label(title)
    fig.suptitle(
        f"{title}  |  {display_name}\n{vscan.scan_time:%Y-%m-%d %H:%M}",
        fontsize=11,
    )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
