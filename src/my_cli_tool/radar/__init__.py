"""雷达数据处理子包。

提供从 CINRAD 雷达基数据解码、派生产品计算（CR/ET/VIL）、
PPI 可视化、netCDF 输出、预报评分与 ConvLSTM 回波外推的一整套工具。
`datafeed` 子模块固化了"真实数据接入"的归一化格点帧序列契约。

核心算法为纯 numpy 实现（移植自 PyCINRAD），只有当需要读取
原始雷达基数据时才依赖可选的 `cinrad` 库。
"""

from .algorithms import composite_reflectivity, echo_top, vertically_integrated_liquid
from .datafeed import (
    DBZ_SCALE,
    denormalize,
    frame_from_product_nc,
    frames_to_sequence,
    normalize_frame,
    polar_to_cartesian,
    sequences_from_product_ncs,
    validate_sequences,
)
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
    "DBZ_SCALE",
    "polar_to_cartesian",
    "frame_from_product_nc",
    "normalize_frame",
    "denormalize",
    "frames_to_sequence",
    "sequences_from_product_ncs",
    "validate_sequences",
]
