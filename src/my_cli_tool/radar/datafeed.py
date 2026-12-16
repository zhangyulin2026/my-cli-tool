"""真实雷达数据接入契约：把外部数据规整成 ConvLSTM 外推可吃的归一化帧序列。

下游 ``nowcast.py`` 的硬性数据契约
-----------------------------------
* **单通道**反射率场，单位 dBZ（组合反射率 CR 或等效 2D 格点场）。
  ``ConvLSTMCell(1, hidden, ...)`` 固定 cin=1，多通道/多变量不受支持。
* **直角坐标等间距格点**，形状 ``(H, W)``，建议方阵（默认 32 或 64）。
* **归一化** ``[0, 1] = clip(dBZ / 70, 0, 1)``（与 ``dbz_to_norm`` 一致）。
  合成训练数据全非负；真实 CR 常带负的弱回波/噪声底（-10 dBZ 量级），
  归一化会被 clip 到 0，属预期行为（详见接口约定文档）。
* **训练**：``sequences`` 形状 ``(N, T, H, W)``，``T >= seq_in + 1``（默认 6）。
* **推理**：``seed_frames`` 形状 ``(seq_in, H, W)`` → ``(n_future, H, W)``。

本模块提供的适配层
------------------
1. ``polar_to_cartesian``  极坐标 (distance, azimuth) → 直角格点 (y, x)，纯 numpy 最近邻。
2. ``frame_from_product_nc``  从 my-cli-tool 的 products.nc 取单时次 CR 格点帧。
3. ``normalize_frame`` / ``denormalize``  dBZ ↔ [0,1]（复用 nowcast 单一真源）。
4. ``sequences_from_product_ncs``  一串按时间排序的 products.nc → (1,T,H,W) 训练序列。
5. ``validate_sequences``  契约校验：形状/维度/有限值/值域，破坏性问题直接抛清晰错误。

设计取舍：无 scipy（本机托管 venv 未装），格点化用纯 numpy 最近邻；
宁可显式报错也不静默吞掉 NaN/缺测，避免"能跑但算错"。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .nowcast import dbz_to_norm, norm_to_dbz

# 归一化尺度：与 nowcast.dbz_to_norm 的 scale 默认值保持一致（单一真源）
DBZ_SCALE = 70.0
# 推荐格点尺寸（方阵）；纯 numpy 卷积代价 ~ O(H*W*kh*kw)，不宜过大
RECOMMENDED_GRID = 32
# 默认输入帧数：与 ConvLSTMForecaster.seq_in 一致
DEFAULT_SEQ_IN = 5


# --------------------------------------------------------------------------- #
# 1. 极坐标 → 直角格点
# --------------------------------------------------------------------------- #
def polar_to_cartesian(
    field: np.ndarray,
    distance: np.ndarray,
    azimuth: np.ndarray,
    size: int = RECOMMENDED_GRID,
    max_range_km: float | None = None,
    fill_value: float = 0.0,
) -> np.ndarray:
    """极坐标 ``(n_range, n_az)`` 重采样成直角格点 ``(size, size)``。

    Parameters
    ----------
    field : (n_range, n_az)
        CR/反射率产品，dBZ。第一维距离库、第二维方位角（与 products.nc 一致）。
    distance : (n_range,)
        距离库坐标，单位 **米**（products.nc 的 distance 单位 m）。
    azimuth : (n_az,)
        方位角坐标，单位**度**，约定 0=正北、顺时针（气象雷达惯例）。
    size : int
        输出格点边长（方阵）。
    max_range_km : float | None
        格点覆盖半径（km）。None 时取 ``distance`` 最大值。
    fill_value : float
        超出探测半径/有效范围的格点填充值（默认 0，即"无回波"）。

    Returns
    -------
    (size, size) ndarray
        直角坐标格点场，X 向东、Y 向北，雷达站位于网格中心。
    """
    field = np.asarray(field, dtype=float)
    distance = np.asarray(distance, dtype=float)
    azimuth = np.asarray(azimuth, dtype=float)
    if field.ndim != 2 or field.shape != (distance.size, azimuth.size):
        raise ValueError(
            f"field 应为 (n_range, n_az)=({distance.size},{azimuth.size})，实际 {field.shape}"
        )
    if distance.size < 2 or azimuth.size < 2:
        raise ValueError("distance / azimuth 至少需要 2 个坐标点")
    if not (np.all(np.diff(distance) > 0) and np.all(np.diff(azimuth) > 0)):
        raise ValueError("distance / azimuth 必须严格单调递增")

    radius_m = distance[-1] if max_range_km is None else max_range_km * 1000.0
    if radius_m > distance[-1]:
        raise ValueError(
            f"max_range_km={max_range_km} 超出数据最大距离 {distance[-1]/1000:.1f} km"
        )

    # 目标直角网格：中心为雷达站，X 东、Y 北
    c = np.linspace(-radius_m, radius_m, size)
    X, Y = np.meshgrid(c, c)
    rr = np.sqrt(X**2 + Y**2)
    theta = (np.degrees(np.arctan2(X, Y)) + 360.0) % 360.0  # 0=北，顺时针

    # 最近邻索引
    d_step = distance[1] - distance[0]
    ri = np.clip(np.round((rr - distance[0]) / d_step).astype(int), 0, distance.size - 1)
    a_step = azimuth[1] - azimuth[0]
    ai = (np.round((theta - azimuth[0]) / a_step).astype(int) % azimuth.size)

    grid = field[ri, ai].copy()
    grid[rr > distance[-1]] = fill_value  # 超出探测圆
    return grid


# --------------------------------------------------------------------------- #
# 2. 从 products.nc 取单帧 / 归一化
# --------------------------------------------------------------------------- #
def frame_from_product_nc(
    path: str | Path,
    size: int = RECOMMENDED_GRID,
    field: str = "CR",
    max_range_km: float | None = None,
    fill_value: float = 0.0,
) -> np.ndarray:
    """读取 my-cli-tool ``radar products`` 写出的 netCDF，返回单时次 dBZ 格点帧。

    该 netCDF 是**极坐标**布局：``(distance, azimuth)`` 产品 + ``REF`` 体扫；
    本函数负责极坐标→直角格点转换。返回 **dBZ**（未归一化）。
    """
    import netCDF4

    with netCDF4.Dataset(str(path)) as ds:
        if field not in ds.variables:
            raise KeyError(f"{path} 中无变量 {field}，可用：{list(ds.variables)}")
        arr = np.asarray(ds.variables[field][:], dtype=float)
        dist = np.asarray(ds.variables["distance"][:], dtype=float)
        az = np.asarray(ds.variables["azimuth"][:], dtype=float)
        if getattr(ds.variables["distance"], "units", "m") != "m":
            raise ValueError("distance 坐标单位应为 m（products.nc 约定）")
    return polar_to_cartesian(arr, dist, az, size=size,
                              max_range_km=max_range_km, fill_value=fill_value)


def normalize_frame(frame_dbz: np.ndarray) -> np.ndarray:
    """dBZ 帧 → 归一化 [0,1]（复用 nowcast.dbz_to_norm，避免尺度漂移）。"""
    return dbz_to_norm(frame_dbz, scale=DBZ_SCALE)


def denormalize(frame_norm: np.ndarray) -> np.ndarray:
    """归一化 [0,1] → dBZ（复用 nowcast.norm_to_dbz）。"""
    return norm_to_dbz(frame_norm, scale=DBZ_SCALE)


# --------------------------------------------------------------------------- #
# 3. 时序堆叠 → 训练序列
# --------------------------------------------------------------------------- #
def frames_to_sequence(
    frames_dbz: Iterable[np.ndarray],
    size: int | None = None,
) -> np.ndarray:
    """一串**按时间先后排序**的 dBZ 帧 → 归一化序列 ``(T, H, W)``。

    frames_dbz 中每帧可以是：
      * 已是直角格点的 2D ``(H,W)``（直接归一化）；
      * 极坐标 2D 由调用方先经 ``polar_to_cartesian`` 转换。
    会校验各帧形状一致，避免时序里混入不同网格。
    """
    frames = [np.asarray(f, dtype=float) for f in frames_dbz]
    if not frames:
        raise ValueError("帧序列为空")
    for i, f in enumerate(frames):
        if f.ndim != 2:
            raise ValueError(f"第 {i} 帧应为 2D (H,W)，实际 {f.shape}")
    ref_shape = frames[0].shape
    for i, f in enumerate(frames):
        if f.shape != ref_shape:
            raise ValueError(f"第 {i} 帧形状 {f.shape} 与首帧 {ref_shape} 不一致")
    if size is not None and ref_shape != (size, size):
        raise ValueError(f"帧形状 {ref_shape} 与期望 ({size},{size}) 不符")
    return np.stack([normalize_frame(f) for f in frames], axis=0)


def sequences_from_product_ncs(
    paths: Sequence[str | Path],
    size: int = RECOMMENDED_GRID,
    field: str = "CR",
    max_range_km: float | None = None,
    seq_in: int = DEFAULT_SEQ_IN,
) -> np.ndarray:
    """一串**按时间排序**的 products.nc → 可直接喂 ``fit`` 的 ``(1, T, H, W)``。

    这是"真实数据接入"最短路径：把每个时次的 ``radar products`` 输出按时间
    列成列表传入，即得一条归一化训练序列；多条独立过程可再 ``np.concatenate``
    成 ``(N, T, H, W)``。返回前自动跑 ``validate_sequences``。
    """
    frames = [
        frame_from_product_nc(p, size=size, field=field, max_range_km=max_range_km)
        for p in paths
    ]
    seq = frames_to_sequence(frames, size=size)          # (T,H,W)
    sequences = seq[None, ...]                            # (1,T,H,W)
    validate_sequences(sequences, seq_in=seq_in)
    return sequences


# --------------------------------------------------------------------------- #
# 4. 契约校验
# --------------------------------------------------------------------------- #
def validate_sequences(
    sequences: np.ndarray,
    seq_in: int = DEFAULT_SEQ_IN,
    require_square: bool = False,
) -> dict:
    """校验训练序列是否满足 nowcast 契约，返回体检报告；破坏性问题抛 ValueError。

    破坏性（抛错）：ndim≠4、T<seq_in+1、含 NaN/Inf（会静默毁掉 loss）。
    提示性（写进报告）：值域越界、非方阵、格点尺寸偏大。
    """
    seqs = np.asarray(sequences, dtype=float)
    if seqs.ndim != 4:
        raise ValueError(f"sequences 应为 (N,T,H,W)，实际 {seqs.shape}")
    n, t, h, w = seqs.shape
    if t < seq_in + 1:
        raise ValueError(f"序列长度 T={t} 需 >= seq_in+1={seq_in+1}（fit 滑窗需要标签帧）")
    if not np.all(np.isfinite(seqs)):
        bad = int((~np.isfinite(seqs)).sum())
        raise ValueError(
            f"含 {bad} 个 NaN/Inf：fit 的 MSE 不做 NaN 剔除，会静默毁掉训练。"
            "请先把缺测/填充值处理成 0 或有效 dBZ 再归一化"
        )
    lo, hi = float(seqs.min()), float(seqs.max())
    if lo < -1e-6 or hi > 1.0 + 1e-6:
        raise ValueError(f"归一化值域应落在 [0,1]，实际 [{lo:.3f},{hi:.3f}]")
    report = {
        "shape": seqs.shape,
        "N": n, "T": t, "H": h, "W": w,
        "value_range": (lo, hi),
        "square": h == w,
        "samples_per_seq": t - seq_in,
    }
    warns = []
    if not report["square"]:
        msg = f"非方阵 ({h},{w})：模型技术上支持，但合成训练/测试都用方阵，建议统一"
        warns.append(msg)
        if require_square:
            raise ValueError(msg)
    if max(h, w) > 64:
        warns.append(f"格点 {h}x{w} 偏大：纯 numpy 卷积 O(H*W*kh*kw)，训练会很慢，建议 <=64")
    report["warnings"] = warns
    return report
