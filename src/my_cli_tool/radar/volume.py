"""统一体扫数据模型与合成数据生成器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class VolumeScan:
    """雷达体扫的轻量数据容器。

    Attributes
    ----------
    reflectivity : array, shape (n_elev, n_range, n_azimuth)
        反射率因子 dBZ。
    elevation : array, shape (n_elev,)
        仰角（度）。
    distance : array, shape (n_range,)
        距离库（m）。
    azimuth : array, shape (n_azimuth,)
        方位角（度，0-360）。
    latitude, longitude : float
        雷达站经纬度。
    radar_height : float
        雷达站海拔（m）。
    scan_time : datetime
        扫描时刻。
    name : str
        数据源标识。
    """

    reflectivity: np.ndarray
    elevation: np.ndarray
    distance: np.ndarray
    azimuth: np.ndarray
    latitude: float = 0.0
    longitude: float = 0.0
    radar_height: float = 0.0
    scan_time: datetime = field(default_factory=datetime.now)
    name: str = "volume"

    def __post_init__(self) -> None:
        self.reflectivity = np.asarray(self.reflectivity, dtype=float)
        self.elevation = np.asarray(self.elevation, dtype=float)
        self.distance = np.asarray(self.distance, dtype=float)
        self.azimuth = np.asarray(self.azimuth, dtype=float)
        exp = (self.elevation.size, self.distance.size, self.azimuth.size)
        if self.reflectivity.shape != exp:
            raise ValueError(
                f"反射率形状 {self.reflectivity.shape} 与坐标不符，期望 {exp}"
            )

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.reflectivity.shape

    def summary(self) -> str:
        """返回人类可读的体扫概况。"""
        r = self.reflectivity
        return "\n".join(
            [
                f"数据源       : {self.name}",
                f"扫描时间     : {self.scan_time:%Y-%m-%d %H:%M:%S}",
                f"站址         : {self.latitude:.3f}°N, {self.longitude:.3f}°E, 海拔 {self.radar_height:.0f} m",
                f"体扫形状     : {r.shape[0]} 仰角 × {r.shape[1]} 距离库 × {r.shape[2]} 方位",
                f"仰角         : {np.round(self.elevation, 2).tolist()}",
                f"距离范围     : {self.distance.min()/1000:.1f} – {self.distance.max()/1000:.1f} km",
                f"反射率范围   : {np.nanmin(r):.1f} – {np.nanmax(r):.1f} dBZ",
            ]
        )


def synthesize_volume(
    n_elev: int = 5,
    n_range: int = 120,
    n_azimuth: int = 360,
    max_range_km: float = 230.0,
    seed: int = 20261215,
) -> VolumeScan:
    """生成一个含对流风暴结构的合成体扫，用于算法验证与演示。

    构造一个随高度倾斜、具有强回波核的三维高斯风暴，模拟真实对流回波。

    Parameters
    ----------
    n_elev, n_range, n_azimuth : int
        各维度大小。
    max_range_km : float
        最大探测距离（km）。
    seed : int
        随机种子，保证可复现。

    Returns
    -------
    VolumeScan
        合成体扫。
    """
    rng = np.random.default_rng(seed)

    elevation = np.linspace(0.5, 19.5, n_elev)
    distance = np.linspace(0.5, max_range_km, n_range) * 1000.0  # m
    azimuth = np.arange(n_azimuth, dtype=float)  # 度

    R, A = np.meshgrid(distance / 1000.0, azimuth, indexing="ij")  # (n_range, n_az)

    # 风暴核中心（随仰角倾斜，模拟回波倾斜结构）
    ref = np.zeros((n_elev, n_range, n_azimuth), dtype=float)
    for k in range(n_elev):
        # 中心距离随高度先增后减；方位随高度顺时针偏移
        center_r = 60.0 + 6.0 * k
        center_a = 120.0 + 4.0 * k
        # 方位角环形距离
        da = (A - center_a + 180.0) % 360.0 - 180.0
        sig_r, sig_a = 18.0, 12.0
        core = 58.0 * np.exp(
            -0.5 * (((R - center_r) / sig_r) ** 2 + (da / sig_a) ** 2)
        )
        # 次峰（层状降水区）
        da2 = (A - (center_a + 60.0) + 180.0) % 360.0 - 180.0
        strat = 28.0 * np.exp(
            -0.5 * (((R - (center_r + 40.0)) / 45.0) ** 2 + (da2 / 40.0) ** 2)
        )
        field = np.fmax(core, strat)
        field += rng.normal(0.0, 2.0, size=field.shape)
        field[field < 5.0] = 0.0  # 去掉噪声底
        ref[k] = np.clip(field, 0.0, 70.0)

    return VolumeScan(
        reflectivity=ref,
        elevation=elevation,
        distance=distance,
        azimuth=azimuth,
        latitude=38.48,   # 银川
        longitude=106.23,
        radar_height=1112.0,
        scan_time=datetime(2026, 12, 15, 19, 0, 0),
        name="SYNTHETIC-银川对流风暴",
    )
