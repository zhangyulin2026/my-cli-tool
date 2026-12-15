"""气象预报评分算法（纯 numpy 实现）。

把"预报场"与"实况场"按阈值转成二分类（是否达到阈值），计算预警业务
常用的命中/虚警类评分。向量化支持一次算多个阈值。

指标定义（气象预报检验惯例）
----------------------------
对每个阈值，把每个格点归为四类：
    hits      (H) 预报=是, 实况=是
    misses    (M) 预报=否, 实况=是     （漏报）
    false_alarms (F) 预报=是, 实况=否  （空报/虚警）
    correct_negatives (C) 预报=否, 实况=否

由此导出：
    CSI / TS = H / (H + M + F)              临界成功指数（TS 评分）
    POD      = H / (H + M)                   命中率（命中 / 实况）
    FAR      = F / (H + F)                   虚警率（空报 / 预报）
    HSS      = 2(HC - MF) / [(H+M)(M+C) + (H+F)(F+C)]   海德克技巧评分
    bias     = (H + F) / (H + M)             频率偏差（>1 空报偏多，<1 漏报偏多）

约定
----
- 输入数组形状任意但须一致（如 (n_range, n_azimuth) 或时序 (n_t, ...)）。
- NaN / Inf 视为无效点，自动从分子分母中剔除（预报与实况任一无效即剔除）。
- 分母为 0 时该指标记为 NaN（而非 0），避免"没有事件却算满分/零分"的误读。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Score:
    """单个阈值下的评分结果。"""

    threshold: float
    hits: int
    misses: int
    false_alarms: int
    correct_negatives: int
    csi: float
    pod: float
    far: float
    hss: float
    bias: float

    def as_row(self) -> tuple:
        """返回用于制表的元组。"""
        return (
            f"{self.threshold:g}",
            self.hits, self.misses, self.false_alarms, self.correct_negatives,
            self.csi, self.pod, self.far, self.hss, self.bias,
        )


def _safe_div(num: float, den: float) -> float:
    """分母为 0 返回 NaN。"""
    return float(num) / float(den) if den != 0 else float("nan")


def score_threshold(
    forecast: np.ndarray,
    observed: np.ndarray,
    threshold: float,
) -> Score:
    """在单个阈值下计算二分类评分。

    Parameters
    ----------
    forecast, observed : array
        预报场与实况场，形状须一致。以 ``>= threshold`` 判为"是"。
    threshold : float
        判定阈值（如反射率 dBZ）。

    Returns
    -------
    Score
    """
    f = np.asarray(forecast, dtype=float)
    o = np.asarray(observed, dtype=float)
    if f.shape != o.shape:
        raise ValueError(f"预报与实况形状不一致：{f.shape} vs {o.shape}")

    valid = np.isfinite(f) & np.isfinite(o)
    fv, ov = f[valid], o[valid]
    fp = fv >= threshold      # 预报为是
    op = ov >= threshold      # 实况为是

    hits = int(np.count_nonzero(fp & op))
    misses = int(np.count_nonzero(~fp & op))
    false_alarms = int(np.count_nonzero(fp & ~op))
    correct_neg = int(np.count_nonzero(~fp & ~op))

    csi = _safe_div(hits, hits + misses + false_alarms)
    pod = _safe_div(hits, hits + misses)
    far = _safe_div(false_alarms, hits + false_alarms)
    hss_den = (hits + misses) * (misses + correct_neg) + (hits + false_alarms) * (
        false_alarms + correct_neg
    )
    hss = _safe_div(2 * (hits * correct_neg - misses * false_alarms), hss_den)
    bias = _safe_div(hits + false_alarms, hits + misses)

    return Score(
        threshold=float(threshold),
        hits=hits, misses=misses, false_alarms=false_alarms,
        correct_negatives=correct_neg,
        csi=csi, pod=pod, far=far, hss=hss, bias=bias,
    )


def score_multiple(
    forecast: np.ndarray,
    observed: np.ndarray,
    thresholds,
) -> list[Score]:
    """一次计算多个阈值的评分。

    Parameters
    ----------
    forecast, observed : array
        预报场与实况场，形状一致。
    thresholds : sequence of float
        阈值列表，如 [18, 30, 45, 60]。

    Returns
    -------
    list[Score]
        与 thresholds 顺序一致。
    """
    return [score_threshold(forecast, observed, t) for t in thresholds]


def format_score_table(scores: list[Score]) -> str:
    """把评分结果格式化成对齐的文本表格（供 CLI 输出）。"""
    header = (
        "阈值   命中  漏报  空报  正确   CSI    POD    FAR    HSS    BIAS"
    )
    lines = [header, "-" * len(header)]
    for s in scores:
        def fmt(v):
            return "  N/A" if not np.isfinite(v) else f"{v:5.2f}"
        lines.append(
            f"{s.threshold:>4g}  {s.hits:>4d}  {s.misses:>4d}  "
            f"{s.false_alarms:>4d}  {s.correct_negatives:>4d}  "
            f"{fmt(s.csi)}  {fmt(s.pod)}  {fmt(s.far)}  "
            f"{fmt(s.hss)}  {fmt(s.bias)}"
        )
    return "\n".join(lines)
