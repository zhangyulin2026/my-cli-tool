"""CR/ET/VIL 算法的数值正确性测试。

运行：python -m pytest tests/ -q
"""

import numpy as np
import pytest

from my_cli_tool.radar.algorithms import (
    beam_height,
    composite_reflectivity,
    echo_top,
    vertically_integrated_liquid,
    EARTH_RADIUS_EFF,
)


def test_composite_reflectivity():
    ref = np.array([[[10, 20], [30, 40]], [[50, 5], [0, 60]]], dtype=float)
    expected = np.array([[50, 20], [30, 60]])
    np.testing.assert_allclose(composite_reflectivity(ref), expected)


def test_beam_height_analytic():
    """0° 仰角时高度应等于地球曲率项 r²/(2Re)。"""
    d = 100000.0
    h = beam_height(np.array([d]), 0.0, radar_height=0.0)
    np.testing.assert_allclose(h[0, 0], d**2 / (2 * EARTH_RADIUS_EFF), rtol=1e-6)


def test_echo_top_picks_correct_layer():
    ref = np.full((3, 1, 1), 10.0)
    ref[1, 0, 0] = 30.0
    dist = np.array([50000.0])
    elev = np.array([0.5, 2.0, 4.0])
    et = echo_top(ref, dist, elev, radar_height=0.0, threshold=18.0)
    np.testing.assert_allclose(et[0, 0], beam_height(dist, elev, 0.0)[1, 0], rtol=1e-6)


def test_vil_positive_and_reasonable():
    ref = np.full((3, 2, 2), 40.0)
    vil = vertically_integrated_liquid(
        ref, np.array([100000.0, 200000.0]), np.array([0.5, 2.0, 4.0])
    )
    assert np.all(vil > 0)
    assert 1 < vil[0, 0] < 100  # 典型量级 kg/m^2


def test_scalar_elevation():
    """单个标量仰角不应崩溃。"""
    h = beam_height(np.array([1000.0, 2000.0]), 1.0, 0.0)
    assert h.shape == (1, 2)


def test_dimension_mismatch_raises():
    ref = np.full((3, 2, 2), 20.0)
    with pytest.raises(ValueError, match="距离库数不一致"):
        echo_top(ref, np.array([1.0, 2.0, 3.0]), np.array([0.5, 2.0, 4.0]))
