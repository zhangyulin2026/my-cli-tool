"""datafeed 数据契约测试。

自包含：用合成极坐标场构造内存数据验证核心逻辑；涉及真实 products.nc
的用例用 pytest.importorskip / 文件存在性判断自动跳过。
"""
from __future__ import annotations

import numpy as np
import pytest

from my_cli_tool.radar import datafeed as df


def _polar_field():
    """构造一个单调坐标的极坐标 CR 场 (n_range, n_az)。"""
    dist = np.linspace(1000.0, 230000.0, 230)   # 米
    az = np.arange(360.0)                       # 度，0=北顺时针
    r, a = np.meshgrid(dist, az, indexing="ij")
    field = 40.0 * np.exp(-((r - 100000.0) / 30000.0) ** 2) * (
        0.5 + 0.5 * np.cos(np.deg2rad(a))
    )
    return field, dist, az


def test_polar_to_cartesian_shape_and_range():
    f, d, a = _polar_field()
    g = df.polar_to_cartesian(f, d, a, size=32)
    assert g.shape == (32, 32)
    assert np.all(np.isfinite(g))
    assert g.min() >= f.min() - 1e-9 and g.max() <= f.max() + 1e-9
    # 超出探测圆的四角应被置为 fill_value
    assert g[0, 0] == 0.0


def test_polar_to_cartesian_bad_coords():
    f, d, a = _polar_field()
    with pytest.raises(ValueError, match="严格单调递增"):
        df.polar_to_cartesian(f, d[::-1], a, size=32)
    with pytest.raises(ValueError, match="超出数据最大距离"):
        df.polar_to_cartesian(f, d, a, size=32, max_range_km=999)
    with pytest.raises(ValueError):
        df.polar_to_cartesian(f[:, :10], d, a, size=32)


def test_normalize_denormalize_clip():
    # 真实数据常带负 dBZ，归一化应被 clip 到 0
    x = np.array([[-10.0, 0.0, 35.0, 70.0, 80.0]])
    n = df.normalize_frame(x)
    np.testing.assert_allclose(n, [[0.0, 0.0, 0.5, 1.0, 1.0]])
    back = df.denormalize(n)
    np.testing.assert_allclose(back, [[0.0, 0.0, 35.0, 70.0, 70.0]])


def test_frames_to_sequence_and_shape_check():
    a = np.ones((16, 16)) * 20
    b = np.ones((16, 16)) * 30
    seq = df.frames_to_sequence([a, b, a, b, a, b], size=16)
    assert seq.shape == (6, 16, 16)
    assert np.isclose(seq.max(), 30 / 70)
    with pytest.raises(ValueError, match="不一致"):
        df.frames_to_sequence([a, np.ones((8, 8))], size=16)
    with pytest.raises(ValueError, match="为空"):
        df.frames_to_sequence([])


def test_validate_sequences_ok_and_warnings():
    good = np.zeros((2, 8, 32, 32)) + 0.3
    rep = df.validate_sequences(good)
    assert rep["shape"] == (2, 8, 32, 32)
    assert rep["samples_per_seq"] == 3
    assert rep["warnings"] == []
    # 非方阵给 warning，require_square 时抛错
    ns = np.zeros((1, 6, 32, 24)) + 0.3
    assert df.validate_sequences(ns)["warnings"]
    with pytest.raises(ValueError, match="非方阵"):
        df.validate_sequences(ns, require_square=True)
    # 大格点 warning
    assert df.validate_sequences(np.zeros((1, 6, 96, 96)))["warnings"]


def test_validate_sequences_rejects_breaking():
    with pytest.raises(ValueError, match=r"\(N,T,H,W\)"):
        df.validate_sequences(np.zeros((6, 32, 32)))
    with pytest.raises(ValueError, match=r"seq_in\+1"):
        df.validate_sequences(np.zeros((1, 5, 32, 32)))
    bad = np.zeros((1, 6, 8, 8)); bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        df.validate_sequences(bad)
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        df.validate_sequences(np.zeros((1, 6, 8, 8)) + 2.0)


def test_real_product_nc_end_to_end():
    """有真实 products.nc 时，验证最短接入路径能喂进 fit/roll_out。"""
    import os
    nc = r"E:\WorkBuddy\2026-12-15-18-51-47\research\realdata\out\radar_products.nc"
    if not os.path.exists(nc):
        pytest.skip("无真实 products.nc，跳过端到端用例")
    g = df.frame_from_product_nc(nc, size=32)
    assert g.shape == (32, 32)
    seqs = df.sequences_from_product_ncs([nc] * 6, size=32)
    assert seqs.shape == (1, 6, 32, 32)
    from my_cli_tool.radar.nowcast import ConvLSTMForecaster
    m = ConvLSTMForecaster(seq_in=5, hidden=4, seed=0)
    losses = m.fit(seqs, epochs=1, batch_size=2, verbose=False)
    assert np.isfinite(losses[0])
    assert m.roll_out(seqs[0, :5], 3).shape == (3, 32, 32)
