"""气象评分算法的数值正确性测试。

运行：python -m pytest tests/ -q
"""

import numpy as np
import pytest

from my_cli_tool.radar.evaluate import (
    score_threshold,
    score_multiple,
    format_score_table,
)


def test_confusion_matrix_and_scores():
    """手算可验证的混淆矩阵与全部指标。"""
    f = np.array([35, 20, 40, 10, 32, 25], dtype=float)
    o = np.array([38, 28, 15, 12, 30, 27], dtype=float)
    s = score_threshold(f, o, 30)
    assert (s.hits, s.misses, s.false_alarms, s.correct_negatives) == (2, 0, 1, 3)
    assert np.isclose(s.csi, 2 / 3)
    assert np.isclose(s.pod, 1.0)
    assert np.isclose(s.far, 1 / 3)
    assert np.isclose(s.hss, 12 / 18)
    assert np.isclose(s.bias, 1.5)


def test_perfect_forecast():
    """预报=实况 时应满分。"""
    f = np.array([10, 20, 40, 50], dtype=float)
    s = score_threshold(f, f, 30)
    assert np.isclose(s.csi, 1.0) and np.isclose(s.pod, 1.0)
    assert np.isclose(s.far, 0.0) and np.isclose(s.hss, 1.0)


def test_nan_excluded():
    """NaN 点应从统计中剔除。"""
    f = np.array([35, 20, np.nan, 50], dtype=float)
    o = np.array([38, 28, 10, 55], dtype=float)
    s = score_threshold(f, o, 30)
    assert (s.hits, s.misses, s.false_alarms, s.correct_negatives) == (2, 0, 0, 1)


def test_no_event_yields_nan():
    """阈值内无事件时指标应为 NaN（而非 0 或 1）。"""
    s = score_threshold(np.array([1.0, 2.0]), np.array([1.0, 2.0]), 30)
    assert np.isnan(s.csi) and np.isnan(s.pod) and np.isnan(s.far)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        score_threshold(np.zeros(3), np.zeros(4), 30)


def test_multiple_and_table():
    f = np.array([35, 20, 40, 10, 32, 25], dtype=float)
    o = np.array([38, 28, 15, 12, 30, 27], dtype=float)
    scores = score_multiple(f, o, [18, 30, 45])
    assert len(scores) == 3
    assert [s.threshold for s in scores] == [18, 30, 45]
    table = format_score_table(scores)
    assert "CSI" in table and "HSS" in table
    assert len(table.splitlines()) == 5  # 表头 + 分隔 + 3 行
