"""雷达数据处理子包。

提供从 CINRAD 雷达基数据解码、派生产品计算（CR/ET/VIL）、
PPI 可视化到 netCDF 输出的一整套工具。

核心算法为纯 numpy 实现（移植自 PyCINRAD），只有当需要读取
原始雷达基数据时才依赖可选的 `cinrad` 库。
"""

from .algorithms import composite_reflectivity, echo_top, vertically_integrated_liquid
from .evaluate import Score, score_multiple, score_threshold
from .nowcast import ConvLSTMForecaster, synthesize_sequence
from .volume import VolumeScan

__all__ = [
    "VolumeScan",
    "composite_reflectivity",
    "echo_top",
    "vertically_integrated_liquid",
    "Score",
    "score_threshold",
    "score_multiple",
    "ConvLSTMForecaster",
    "synthesize_sequence",
]
