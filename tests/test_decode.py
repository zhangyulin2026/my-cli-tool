"""CINRAD 原始基数据解码路径的回归测试。

这些测试覆盖 demo 分支走不到的真实解码路径，曾据此抓到并修复 4 个 bug：
1. CinradReader 无 elevation 属性（应为 el）
2. cinrad 的 distance 单位是 km（本工具约定 m）
3. REF 布局是 (azimuth, distance)，需转置
4. 老格式 el 单位是度（不是弧度）

运行：python -m pytest tests/ -q
未安装 cinrad 时自动跳过。
"""
import numpy as np
import pytest

cinrad = pytest.importorskip("cinrad", reason="需要 pip install cinrad 才能测解码路径")

from my_cli_tool.radar.io import decode_radar_file


# SA(SAB) 格式的常用常量
ANGLE_CONV = (180 / 4096) * 0.125
N_AZ = 360
GATE_R, GATE_V = 460, 920


def _make_sab(tmp_path, elevs=(0.5, 2.5, 4.5)):
    """按 cinrad 的 SAB_dtype 生成一个最小合法 SA 体扫文件。"""
    from cinrad.io._dtype import SAB_dtype

    n = len(elevs) * N_AZ
    data = np.zeros(n, dtype=SAB_dtype)
    data["day"][:] = 20000          # 任意合法天数
    data["time"][:] = 30600000      # 08:30:00
    data["gate_length_r"][:] = 1000
    data["gate_length_v"][:] = 1000
    data["gate_num_r"][:] = GATE_R
    data["gate_num_v"][:] = GATE_V
    data["v_reso"][:] = 2
    data["vcp_mode"][:] = 21
    data["nyquist_vel"][:] = 2500
    data["el_num"][:] = len(elevs)

    for ie, el in enumerate(elevs):
        b = data[ie * N_AZ:(ie + 1) * N_AZ]
        b["radial_num"][:] = np.arange(1, N_AZ + 1)
        b["elevation"][:] = np.round(el / ANGLE_CONV).astype(np.uint16)
        b["azimuth"][:] = np.round(
            (np.arange(N_AZ) * 360.0 / N_AZ) / ANGLE_CONV
        ).astype(np.uint16)
        # 反射率：编码 raw=(dBZ+32)*2+2，造一个 40dBZ 回波核
        raw = np.full(GATE_R, 2, dtype=np.uint8)
        raw[50:100] = np.round((40 + 32) * 2 + 2)
        b["r"][:, :GATE_R] = raw
        b["v"][:] = 2
        b["w"][:] = 2

    # 文件名需符合 CINRAD 规范，cinrad 靠它推断雷达类型（SA）
    p = tmp_path / "Z_RADR_I_Z9200_20240715083000_O_DOR_SA_CAP.BIN"
    data.tofile(str(p))
    return p


def test_decode_sab_basic(tmp_path):
    """真实 SAB 文件应被正确解码为 (n_elev, n_range, n_azimuth)。"""
    # 5 个仰角 -> cinrad angleindex_r=[0,2,4] -> 3 个反射率层 [0.5,2.5,4.5]
    p = _make_sab(tmp_path, elevs=(0.5, 1.5, 2.5, 3.5, 4.5))
    v = decode_radar_file(str(p), drange=230)

    assert v.reflectivity.shape[0] == 3          # 反射率层数
    assert v.reflectivity.shape[1] == 230        # 距离库数（230km / 1km）
    assert v.reflectivity.shape[2] == 360        # 方位角数
    np.testing.assert_allclose(v.elevation, [0.5, 2.5, 4.5], atol=0.02)
    # distance 必须是米（供算法使用），首个距离库约 1km
    assert 900 < v.distance[0] <= 1000
    # azimuth 必须是 0-360 度
    assert 0 <= v.azimuth.min() and v.azimuth.max() <= 360
    print(f"解码 OK: {v.reflectivity.shape}, 仰角 {v.elevation.tolist()}")
