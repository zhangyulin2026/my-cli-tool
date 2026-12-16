"""ConvLSTM 轻量外推的单元测试（无需 pytest，可用 shim 跑）。

覆盖：卷积原语、BPTT 梯度正确性、残差防归零、形状与持久化。
"""

from __future__ import annotations

import numpy as np

from my_cli_tool.radar.nowcast import (
    ConvLSTMForecaster,
    _conv2d_same,
    dbz_to_norm,
    norm_to_dbz,
    synthesize_sequence,
)


def test_conv2d_same_shape():
    x = np.random.default_rng(0).normal(size=(8, 8, 3))
    w = np.random.default_rng(1).normal(size=(3, 3, 3, 4))
    y = _conv2d_same(x, w)
    assert y.shape == (8, 8, 4), y.shape
    print("conv2d same 形状通过")


def test_gradient_check():
    """BPTT 数值梯度 vs 解析梯度，相对误差须 < 1e-3。"""
    s = dbz_to_norm(synthesize_sequence(6, 8, 1, seed=1))
    m = ConvLSTMForecaster(seq_in=5, hidden=4, kernel=3, seed=0)
    errs = m.gradient_check(s)
    for name, err in errs.items():
        assert err < 1e-3, f"{name} 梯度误差 {err:.2e}"
    print(f"梯度检查通过: " + ", ".join(f"{k}={v:.1e}" for k, v in errs.items()))


def test_roll_out_no_collapse():
    """残差学习保证外推不归零：20 帧后仍有显著回波，且面积不爆炸。"""
    s = dbz_to_norm(synthesize_sequence(25, 16, 2, seed=3))
    seqs = np.stack([dbz_to_norm(synthesize_sequence(25, 16, 2, seed=i)) for i in range(3)])
    m = ConvLSTMForecaster(seq_in=5, hidden=4, kernel=3, lr=0.01, seed=0)
    m.fit(seqs, epochs=8, batch_size=8, verbose=False)
    pred = norm_to_dbz(m.roll_out(s[:5], 20))
    assert pred.shape == (20, 16, 16)
    assert np.nanmax(pred) > 18, "外推场不应全部归零"
    # 残差门控应抑制面积爆炸（末帧超阈值格点数不应超过首帧的 10 倍）
    a0 = int((pred[0] > 18).sum())
    a1 = int((pred[-1] > 18).sum())
    assert a1 <= max(a0 * 10, 10), f"外推场面积爆炸: {a0} -> {a1}"
    print(f"外推不归零/不爆炸通过: 峰值={pred.max():.1f}dBZ, 面积 {a0}->{a1}")


def test_residual_gate_monotonic():
    """门控越大越接近 persistence：极端门控(1.0)应完全等于种子帧。"""
    s = dbz_to_norm(synthesize_sequence(25, 16, 2, seed=5))
    m = ConvLSTMForecaster(seq_in=5, hidden=4, kernel=3, seed=0, residual_gate=1.0)
    pred = m.roll_out(s[:5], 10)
    assert np.allclose(pred, s[4]), "gate=1.0 应退化为 persistence"
    print("残差门控退化性通过")


def test_save_load():
    import tempfile
    from pathlib import Path

    m = ConvLSTMForecaster(seq_in=5, hidden=6, kernel=3, seed=2)
    s = dbz_to_norm(synthesize_sequence(6, 8, 1, seed=0))
    pred1 = m.roll_out(s[:5], 4)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.npz"
        m.save(str(p))
        m2 = ConvLSTMForecaster.load(str(p))
        pred2 = m2.roll_out(s[:5], 4)
    assert np.allclose(pred1, pred2)
    print("模型存/载一致性通过")


if __name__ == "__main__":
    test_conv2d_same_shape()
    test_gradient_check()
    test_roll_out_no_collapse()
    test_residual_gate_monotonic()
    test_save_load()
    print("\n全部 nowcast 测试通过")
