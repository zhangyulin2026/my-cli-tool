"""轻量雷达回波外推：纯 numpy ConvLSTM（CPU 可跑）。

设计取舍（见 STC-GS 研读报告的三层路径）：
- 不依赖 torch/CUDA。用 numpy 实现 ConvLSTM 单胞 + BPTT + Adam。
- 单步预测器：5 帧输入 -> 预测第 6 帧；推理时滚动自回归外推 20 帧。
- 数值梯度检查（gradient_check）验证反向传播正确，避免"能跑但算错"。

参考：Xingjian et al. 2015, "Convolutional LSTM Network: A Machine Learning
Approach for Precipitation Nowcasting".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


# --------------------------------------------------------------------------- #
# 卷积原语（same padding，NHWC 单样本 HWC）
# --------------------------------------------------------------------------- #
def _conv2d_same(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """x:(H,W,Cin), w:(kh,kw,Cin,Cout) -> (H,W,Cout)，same padding。"""
    kh, kw, cin, cout = w.shape
    ph, pw = kh // 2, kw // 2
    h, width = x.shape[:2]
    xp = np.pad(x, ((ph, ph), (pw, pw), (0, 0)), mode="constant")
    out = np.zeros((h, width, cout), dtype=float)
    for i in range(kh):
        for j in range(kw):
            out += xp[i : i + h, j : j + width, :] @ w[i, j]
    if b is not None:
        out += b
    return out


def _conv2d_same_backward(
    dy: np.ndarray, x: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 dx, dw, db。与 _conv2d_same 严格对应。"""
    kh, kw, cin, cout = w.shape
    ph, pw = kh // 2, kw // 2
    h, width = x.shape[:2]
    xp = np.pad(x, ((ph, ph), (pw, pw), (0, 0)), mode="constant")
    dxp = np.zeros_like(xp)
    dw = np.zeros_like(w)
    dyr = dy.reshape(-1, cout)
    for i in range(kh):
        for j in range(kw):
            patch = xp[i : i + h, j : j + width, :].reshape(-1, cin)
            dw[i, j] = patch.T @ dyr
            dxp[i : i + h, j : j + width, :] += (dy @ w[i, j].T)
    db = dy.sum(axis=(0, 1))
    dx = dxp[ph : ph + h, pw : pw + width, :]
    return dx, dw, db


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------------- #
# ConvLSTM 单胞
# --------------------------------------------------------------------------- #
@dataclass
class _CellCache:
    x: np.ndarray
    h_prev: np.ndarray
    c_prev: np.ndarray
    concat: np.ndarray
    sig_i: np.ndarray
    sig_f: np.ndarray
    sig_o: np.ndarray
    tanh_g: np.ndarray
    c: np.ndarray
    tanh_c: np.ndarray


class ConvLSTMCell:
    """一个 ConvLSTM 单元。门顺序 i, f, o, g。"""

    def __init__(self, cin: int, hidden: int, kernel: int = 3, seed: int = 0) -> None:
        self.cin = int(cin)
        self.hidden = int(hidden)
        self.kernel = int(kernel)
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (kernel * kernel * (cin + hidden)))
        self.w = rng.normal(0.0, scale, (kernel, kernel, cin + hidden, 4 * hidden))
        self.b = np.zeros(4 * hidden, dtype=float)
        self.cache: _CellCache | None = None

    def forward(
        self, x: np.ndarray, h_prev: np.ndarray, c_prev: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        concat = np.concatenate([x, h_prev], axis=-1)
        conv = _conv2d_same(concat, self.w, self.b)
        i, f, o, g = np.split(conv, 4, axis=-1)
        si, sf, so, tg = _sigmoid(i), _sigmoid(f), _sigmoid(o), np.tanh(g)
        c = sf * c_prev + si * tg
        tanh_c = np.tanh(c)
        h = so * tanh_c
        self.cache = _CellCache(x, h_prev, c_prev, concat, si, sf, so, tg, c, tanh_c)
        return h, c

    def backward(
        self, dh: np.ndarray, dc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k = self.cache
        if k is None:
            raise RuntimeError("必须先 forward 再 backward")
        so, sf, si, tg = k.sig_o, k.sig_f, k.sig_i, k.tanh_g
        tanh_c = k.tanh_c

        do = dh * tanh_c
        dc_total = dc + dh * so * (1.0 - tanh_c ** 2)
        df = dc_total * k.c_prev
        di = dc_total * tg
        dg = dc_total * si
        dc_prev = dc_total * sf

        di_pre = di * si * (1.0 - si)
        df_pre = df * sf * (1.0 - sf)
        do_pre = do * so * (1.0 - so)
        dg_pre = dg * (1.0 - tg ** 2)
        dconv = np.concatenate([di_pre, df_pre, do_pre, dg_pre], axis=-1)

        dconcat, dw, db = _conv2d_same_backward(dconv, k.concat, self.w)
        dx = dconcat[..., : self.cin]
        dh_prev = dconcat[..., self.cin :]
        return dx, dh_prev, dc_prev, dw, db

    def params(self) -> list[np.ndarray]:
        return [self.w, self.b]

    def zero_state(self, h: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        return (np.zeros((h, width, self.hidden)), np.zeros((h, width, self.hidden)))


# --------------------------------------------------------------------------- #
# 序列模型：5 帧进 -> 1 帧出（推理时滚动 20 步）
# --------------------------------------------------------------------------- #
class ConvLSTMForecaster:
    def __init__(
        self,
        seq_in: int = 5,
        hidden: int = 8,
        kernel: int = 3,
        lr: float = 0.01,
        seed: int = 0,
        residual_gate: float = 0.03,
    ) -> None:
        self.seq_in = int(seq_in)
        self.hidden = int(hidden)
        self.kernel = int(kernel)
        self.lr = float(lr)
        # 推理时残差门控：|delta| 小于该值(归一化dBZ)的部分置零，
        # 阻断自回归中微小残差反复累积导致的回波场"扩散蒸发"。
        self.residual_gate = float(residual_gate)
        self.cell = ConvLSTMCell(1, hidden, kernel, seed=seed)
        # 残差学习：输出层从 0 起步 → 初始预测 = persistence，再学改正量
        self.w_out = np.zeros(hidden)
        self.b_out = np.zeros(1)
        # Adam 状态
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._t = 0

    # ---- 前向 ---- #
    def _forward_one(self, frames: np.ndarray) -> tuple[np.ndarray, list[_CellCache], np.ndarray]:
        """frames:(T,H,W) 归一化帧；返回 (y_pred, caches, h_last)。"""
        h, c = self.cell.zero_state(frames.shape[1], frames.shape[2])
        caches: list[_CellCache] = []
        for t in range(frames.shape[0]):
            x = frames[t][:, :, None]  # (H,W,1)
            h, c = self.cell.forward(x, h, c)
            caches.append(self.cell.cache)  # type: ignore[arg-type]
        # 残差学习：预测"相对最后一帧的变化量"，再加回最后一帧。
        # 这样即使门控输出收敛到 0，也退回 persistence（不会把场抹成 0）。
        delta = h @ self.w_out + self.b_out  # (H,W)
        y = frames[-1] + delta
        return y, caches, h

    def predict_next(self, frames: np.ndarray) -> np.ndarray:
        return self._forward_step_infer(frames)

    def _forward_step_infer(self, frames: np.ndarray) -> np.ndarray:
        """推理单步：输出 = 最后一帧 + 门控后的残差。"""
        h, c = self.cell.zero_state(frames.shape[1], frames.shape[2])
        for t in range(frames.shape[0]):
            h, c = self.cell.forward(frames[t][:, :, None], h, c)
        delta = h @ self.w_out + self.b_out
        # 残差门控：抑制微小残差的反复累积（阻断场扩散）
        if self.residual_gate > 0:
            delta = np.where(np.abs(delta) < self.residual_gate, 0.0, delta)
        return np.clip(frames[-1] + delta, 0.0, 1.0)

    def roll_out(self, seed_frames: np.ndarray, n_future: int) -> np.ndarray:
        """自回归外推：seed_frames (seq_in,H,W) -> (n_future,H,W)。"""
        window = list(seed_frames)
        preds: list[np.ndarray] = []
        for _ in range(n_future):
            y = self._forward_step_infer(np.stack(window, axis=0))
            preds.append(y)
            window.append(y)
            window = window[-self.seq_in :]
        return np.stack(preds, axis=0)

    # ---- 反向 + 训练 ---- #
    def _backward_one(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        caches: list[_CellCache],
        h_last: np.ndarray,
        n_samples: int,
    ) -> dict[str, np.ndarray]:
        dy = 2.0 * (y_pred - y_true)[:, :, None] / max(y_pred.size * n_samples, 1)
        dw_out = (h_last.reshape(-1, h_last.shape[-1])).T @ dy.reshape(-1, 1)
        dw_out = dw_out[:, 0]
        db_out = dy.sum()
        dh = dy @ self.w_out[None, None, :]  # (H,W,hidden)
        dc = np.zeros_like(dh)
        dw = np.zeros_like(self.cell.w)
        db = np.zeros_like(self.cell.b)
        for t in reversed(range(len(caches))):
            # backward 读取 cell.cache，必须先切到 t 时刻的前向缓存
            self.cell.cache = caches[t]  # type: ignore[attr-defined]
            _, dh, dc, dwt, dbt = self.cell.backward(dh, dc)
            dw += dwt
            db += dbt
        return {"w": dw, "b": db, "w_out": dw_out, "b_out": db_out}

    def _adam_step(self, grads: dict[str, np.ndarray], lr: float, t: int) -> None:
        if not hasattr(self, "_m"):
            self._m = {k: np.zeros_like(v) for k, v in grads.items()}
            self._v = {k: np.zeros_like(v) for k, v in grads.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            if k not in self._m:
                self._m[k] = np.zeros_like(g)
                self._v[k] = np.zeros_like(g)
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * (g * g)
            mhat = self._m[k] / (1 - b1 ** t)
            vhat = self._v[k] / (1 - b2 ** t)
            step = lr * mhat / (np.sqrt(vhat) + eps)
            if k == "w":
                self.cell.w -= step
            elif k == "b":
                self.cell.b -= step
            elif k == "w_out":
                self.w_out -= step
            else:
                self.b_out -= step

    def fit(
        self,
        sequences: np.ndarray,
        epochs: int = 60,
        batch_size: int = 32,
        lr: float | None = None,
        verbose: bool = True,
    ) -> list[float]:
        """sequences:(N,T,H,W) 归一化帧序列，T>=seq_in+1。返回每轮损失。"""
        seqs = np.asarray(sequences, dtype=float)
        if seqs.ndim != 4:
            raise ValueError("sequences 应为 (N,T,H,W)")
        if seqs.shape[1] < self.seq_in + 1:
            raise ValueError(f"序列长度需 >= {self.seq_in + 1}")
        lr = self.lr if lr is None else lr
        samples = []
        for seq in seqs:
            for s in range(seq.shape[0] - self.seq_in):
                samples.append((seq[s : s + self.seq_in], seq[s + self.seq_in]))
        rng = np.random.default_rng(0)
        losses: list[float] = []
        step = 0
        for ep in range(epochs):
            rng.shuffle(samples)
            total = 0.0
            for start in range(0, len(samples), batch_size):
                batch = samples[start : start + batch_size]
                grads_acc: dict[str, np.ndarray] | None = None
                for x, y in batch:
                    yp, caches, h_last = self._forward_one(x)
                    g = self._backward_one(yp, y, caches, h_last, len(batch))
                    if grads_acc is None:
                        grads_acc = {k: np.array(v) for k, v in g.items()}
                    else:
                        for k in grads_acc:
                            grads_acc[k] += g[k]
                    total += float(np.mean((yp - y) ** 2))
                step += 1
                self._adam_step(grads_acc, lr, step)  # type: ignore[arg-type]
            losses.append(total / len(samples))
            if verbose and (ep + 1) % 10 == 0:
                print(f"  epoch {ep + 1:3d}/{epochs}  loss={losses[-1]:.5f}")
        return losses

    # ---- 梯度检查 ---- #
    def gradient_check(self, sample: np.ndarray, eps: float = 1e-4) -> dict[str, float]:
        """numerical vs analytical 梯度最大相对误差，均应 < 1e-3。"""
        if sample.ndim != 3 or sample.shape[0] != self.seq_in + 1:
            raise ValueError("sample 形状应为 (seq_in+1,H,W)")
        x, y = sample[: self.seq_in], sample[self.seq_in]
        yp, caches, h_last = self._forward_one(x)
        analytic = self._backward_one(yp, y, caches, h_last, 1)

        params = {
            "w": (self.cell, "w"),
            "b": (self.cell, "b"),
            "w_out": (self, "w_out"),
            "b_out": (self, "b_out"),
        }
        errors: dict[str, float] = {}
        for name, (obj, attr) in params.items():
            p = getattr(obj, attr)
            num = np.zeros_like(p)
            it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
            for _ in it:
                idx = it.multi_index
                orig = p[idx]
                p[idx] = orig + eps
                y1, c1, h1 = self._forward_one(x)
                l1 = float(np.mean((y1 - y) ** 2))
                p[idx] = orig - eps
                y2, c2, h2 = self._forward_one(x)
                l2 = float(np.mean((y2 - y) ** 2))
                p[idx] = orig
                num[idx] = (l1 - l2) / (2 * eps)
            denom = np.maximum(np.abs(analytic[name]) + np.abs(num), 1e-8)
            errors[name] = float(np.max(np.abs(analytic[name] - num) / denom))
        return errors

    # ---- 存 / 载 ---- #
    def save(self, path: str) -> None:
        np.savez(
            path,
            w=self.cell.w,
            b=self.cell.b,
            w_out=self.w_out,
            b_out=self.b_out,
            seq_in=self.seq_in,
            hidden=self.hidden,
            kernel=self.kernel,
        )

    @classmethod
    def load(cls, path: str) -> "ConvLSTMForecaster":
        d = np.load(path, allow_pickle=False)
        m = cls(
            seq_in=int(d["seq_in"]),
            hidden=int(d["hidden"]),
            kernel=int(d["kernel"]),
        )
        m.cell.w = d["w"]
        m.cell.b = d["b"]
        m.w_out = d["w_out"]
        m.b_out = d["b_out"]
        return m


# --------------------------------------------------------------------------- #
# 合成风暴序列（平移 + 生消，便于 CPU 训练/验证）
# --------------------------------------------------------------------------- #
def synthesize_sequence(
    n_frames: int = 25,
    size: int = 32,
    n_cells: int = 2,
    seed: int = 0,
    peak_dbz: float = 60.0,
) -> np.ndarray:
    """生成 (T,size,size) 的 CR-like dBZ 场：多个对流单体移动+生消。"""
    rng = np.random.default_rng(seed)
    seq = np.zeros((n_frames, size, size), dtype=float)
    grid_y, grid_x = np.mgrid[0:size, 0:size].astype(float)
    for _ in range(n_cells):
        cx0 = rng.uniform(0.2, 0.8) * size
        cy0 = rng.uniform(0.2, 0.8) * size
        vx = rng.uniform(-0.45, 0.45)
        vy = rng.uniform(-0.45, 0.45)
        amp = rng.uniform(0.6, 1.0) * peak_dbz
        sigma = rng.uniform(2.2, 4.5)
        phase = rng.uniform(0, 2 * np.pi)
        for t in range(n_frames):
            cx, cy = cx0 + vx * t, cy0 + vy * t
            a = amp * (0.75 + 0.25 * np.sin(phase + t * 0.25))
            s = sigma * (1.0 + 0.12 * np.sin(phase + t * 0.2))
            blob = a * np.exp(-((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (2 * s * s))
            seq[t] = np.maximum(seq[t], blob)
    return np.clip(seq, 0.0, 70.0)


def dbz_to_norm(field: np.ndarray, scale: float = 70.0) -> np.ndarray:
    return np.clip(np.asarray(field, dtype=float) / scale, 0.0, 1.0)


def norm_to_dbz(field: np.ndarray, scale: float = 70.0) -> np.ndarray:
    return np.clip(np.asarray(field, dtype=float) * scale, 0.0, scale)
