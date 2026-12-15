"""雷达派生产品算法（纯 numpy 实现）。

算法移植自 PyCINRAD (https://github.com/CyanideCN/PyCINRAD)，
去除 metpy/cartopy 依赖，使其在没有气象专业库的环境下也能运行。

算法出处：
- ET / VIL：肖艳姣, 马中元, 李中华. 改进的雷达回波顶高、垂直积分
  液态水含量及其密度算法[J]. 暴雨灾害, 2009, 28(3):20-24.
- VIL 常数 VIL_CONST = 3.44e-6（与 PyCINRAD 一致）

数据约定
--------
体扫反射率数组 ``ref`` 的形状为 ``(n_elev, n_range, n_azimuth)``：
- n_elev   : 仰角层数
- n_range  : 距离库数（径向）
- n_azimuth: 方位角数
"""

from __future__ import annotations

import numpy as np

# VIL 积分常数 (kg/m^2 per dBZ-based Z)，与 PyCINRAD 保持一致
VIL_CONST = 3.44e-6

# 等效地球半径（4/3 真实地球半径），用于波束高度计算，单位 m
EARTH_RADIUS_EFF = 4.0 / 3.0 * 6371000.0


def r2z(reflectivity: np.ndarray) -> np.ndarray:
    """反射率因子 dBZ -> Z 值 (mm^6/m^3)。"""
    return np.power(10.0, np.asarray(reflectivity) / 10.0)


def beam_height(
    distance: np.ndarray,
    elevation: float | np.ndarray,
    radar_height: float = 0.0,
) -> np.ndarray:
    """计算雷达波束高度（含地球曲率 4/3 折射修正）。

    Parameters
    ----------
    distance : array, shape (n_range,)
        距离库，单位 m。
    elevation : float or array, shape (n_elev,)
        仰角，单位度。
    radar_height : float
        雷达站海拔，单位 m。

    Returns
    -------
    height : array, shape (n_elev, n_range)
        每个仰角、每个距离库上的波束高度，单位 m。
    """
    dist = np.atleast_1d(np.asarray(distance, dtype=float))
    elev_rad = np.deg2rad(np.atleast_1d(np.asarray(elevation, dtype=float)))
    # h = h0 + r*sin(elev) + r^2/(2*Re)  （标准大气折射近似）
    return (
        radar_height
        + dist[None, :] * np.sin(elev_rad)[:, None]
        + (dist[None, :] ** 2) / (2.0 * EARTH_RADIUS_EFF)
    )


def composite_reflectivity(ref: np.ndarray) -> np.ndarray:
    """组合反射率 CR：每个 (距离库, 方位角) 取所有仰角的最大值。

    Parameters
    ----------
    ref : array, shape (n_elev, n_range, n_azimuth)
        各仰角反射率 dBZ。

    Returns
    -------
    cr : array, shape (n_range, n_azimuth)
        组合反射率 dBZ。
    """
    ref = np.asarray(ref, dtype=float)
    if ref.ndim != 3:
        raise ValueError(f"ref 应为 3 维 (n_elev, n_range, n_azimuth)，实际 {ref.ndim} 维")
    if ref.shape[0] == 0:
        raise ValueError("至少需要 1 个仰角层")
    return np.fmax.reduce(ref, axis=0)


def echo_top(
    ref: np.ndarray,
    distance: np.ndarray,
    elevation: np.ndarray,
    radar_height: float = 0.0,
    threshold: float = 18.0,
) -> np.ndarray:
    """回波顶高 ET：每个径向柱上满足阈值的最高回波所在高度。

    Parameters
    ----------
    ref : array, shape (n_elev, n_range, n_azimuth)
        各仰角反射率 dBZ。
    distance : array, shape (n_range,)
        距离库，单位 m。
    elevation : array, shape (n_elev,)
        仰角，单位度（须与 ref 第 0 维一一对应）。
    radar_height : float
        雷达站海拔，单位 m。
    threshold : float
        回波顶判定阈值，默认 18 dBZ。

    Returns
    -------
    et : array, shape (n_range, n_azimuth)
        回波顶高，单位 m；无回波处为 0。
    """
    ref = np.asarray(ref, dtype=float)
    elevation = np.atleast_1d(np.asarray(elevation, dtype=float))
    if ref.shape[0] != elevation.shape[0]:
        raise ValueError("仰角个数与 ref 的仰角维不一致")
    if ref.ndim != 3:
        raise ValueError(f"ref 应为 3 维，实际 {ref.ndim} 维")
    if ref.shape[1] != np.size(distance):
        raise ValueError(f"距离库数不一致：ref 有 {ref.shape[1]} 个，distance 有 {np.size(distance)} 个")

    # 高度场 (n_elev, n_range)
    hght = beam_height(distance, elevation, radar_height)  # (n_elev, n_range)
    hght3 = hght[:, :, None]  # 广播到方位角
    valid = ref >= threshold
    masked = np.where(valid, hght3, -1.0)
    et = np.fmax.reduce(masked, axis=0)
    et[et < 0] = 0.0
    return et


def vertically_integrated_liquid(
    ref: np.ndarray,
    distance: np.ndarray,
    elevation: np.ndarray,
    radar_height: float = 0.0,
    threshold: float = 18.0,
    beam_width: float = 0.99,
) -> np.ndarray:
    """垂直积分液态水含量 VIL (kg/m^2)。

    在极坐标下逐层积分：VIL = Σ 3.44e-6 * Z^(4/7) * Δh，
    其中 Z = 10^(dBZ/10)，仅统计超过阈值的回波层。

    Parameters
    ----------
    ref : array, shape (n_elev, n_range, n_azimuth)
        各仰角反射率 dBZ。
    distance : array, shape (n_range,)
        距离库，单位 m。
    elevation : array, shape (n_elev,)
        仰角，单位度。
    radar_height : float
        雷达站海拔，单位 m。
    threshold : float
        参与积分的最小反射率，默认 18 dBZ。
    beam_width : float
        波束宽度（度），用于顶/底层半波束修正，默认 0.99。

    Returns
    -------
    vil : array, shape (n_range, n_azimuth)
        液态水含量 kg/m^2。
    """
    ref = np.asarray(ref, dtype=float)
    elevation = np.atleast_1d(np.asarray(elevation, dtype=float))
    dist = np.asarray(distance, dtype=float)
    if ref.shape[0] != elevation.shape[0]:
        raise ValueError("仰角个数与 ref 的仰角维不一致")
    if ref.ndim != 3:
        raise ValueError(f"ref 应为 3 维，实际 {ref.ndim} 维")
    if ref.shape[1] != dist.size:
        raise ValueError(f"距离库数不一致：ref 有 {ref.shape[1]} 个，distance 有 {dist.size} 个")
    n_elev = ref.shape[0]

    z = r2z(ref)  # (n_elev, n_range, n_azimuth)
    hght = beam_height(dist, elevation, radar_height)  # (n_elev, n_range)

    vil = np.zeros(ref.shape[1:], dtype=float)  # (n_range, n_azimuth)

    # 层间积分：相邻仰角之间按 Z 均值积分
    for level in range(n_elev - 1):
        z_mid = ((z[level] + z[level + 1]) / 2.0) ** (4.0 / 7.0)
        dh = np.abs(hght[level + 1] - hght[level])[:, None]  # (n_range, 1)
        # 只要相邻任一层超过阈值即计入
        valid = (ref[level] > threshold) | (ref[level + 1] > threshold)
        vil += np.where(valid, VIL_CONST * z_mid * dh, 0.0)

    # 顶、底层半波束修正
    beam_h = dist[:, None] * np.deg2rad(beam_width / 2.0)  # (n_range, 1)
    top_valid = ref[-1] > threshold
    bot_valid = ref[0] > threshold
    vil += np.where(top_valid, VIL_CONST * (z[-1] ** (4.0 / 7.0)) * beam_h, 0.0)
    vil += np.where(bot_valid, VIL_CONST * (z[0] ** (4.0 / 7.0)) * beam_h, 0.0)

    return vil
