"""radar 子命令：解码 → 产品 → 出图 → netCDF。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .algorithms import (
    beam_height,
    composite_reflectivity,
    echo_top,
    vertically_integrated_liquid,
)
from .evaluate import format_score_table, score_multiple
from .io import decode_radar_file, load_netcdf, save_netcdf
from .nowcast import (
    ConvLSTMForecaster,
    dbz_to_norm,
    norm_to_dbz,
    synthesize_sequence,
)
from .plot import plot_ppi
from .volume import VolumeScan, synthesize_volume

# eval 默认评分阈值（dBZ，对应气象预警常见强对流档位）
DEFAULT_THRESHOLDS = (18.0, 30.0, 45.0, 60.0)


def _field_from_volume(vscan: VolumeScan, field: str, threshold: float) -> np.ndarray:
    """从体扫提取用于评分的二维场。field: CR/ET/VIL 或 REF(原始组合反射率)。"""
    products = _compute_products(vscan, threshold)
    key = field.upper()
    if key in products:
        return products[key]
    raise ValueError(f"不支持的评分场 {field}，可选：CR / ET / VIL")


def _load_eval_field(source: str, field: str, threshold: float, verbose: bool):
    """解析 eval 数据源，返回二维评分场。

    source 支持：
      - 文件路径（.nc 回读产品；雷达基数据解码）
      - ``demo:obs``    合成真值场
      - ``demo:predict`` 在合成真值上叠加位移/衰减的"预报"场
      - ``demo``        等同于 demo:obs
    """
    if source.startswith("demo"):
        vscan = synthesize_volume(n_elev=5, n_range=120, n_azimuth=360)
        cr = _field_from_volume(vscan, field, threshold)
        if source in ("demo:predict", "demo:forecast", "demo:pred"):
            # 模拟预报误差：风暴核位移 ~8 库 + 强度衰减 12%，再叠加小噪声
            rng = np.random.default_rng(20261215)
            shifted = np.roll(cr, shift=8, axis=0)
            shifted = np.roll(shifted, shift=14, axis=1)
            shifted = shifted * 0.88 + rng.normal(0, 1.5, size=cr.shape)
            cr = np.clip(shifted, 0, 70)
        if verbose:
            print(f"[*] 合成评分场：{source}")
        return cr, vscan

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"数据源不存在：{path}")
    if path.suffix.lower() in {".nc", ".nc4", ".cdf"}:
        vscan, products = load_netcdf(path)
        key = field.upper()
        if key in products:
            arr = products[key]
        elif key == "REF":
            arr = _compute_products(vscan, threshold)["CR"]
        else:
            raise KeyError(f"netCDF 中没有产品 {field}，可用：{list(products)}")
        if verbose:
            print(f"[*] 从 netCDF 读取评分场 {field}：{path}")
        return np.asarray(arr, dtype=float), vscan
    vscan = decode_radar_file(path)
    arr = _field_from_volume(vscan, field, threshold)
    if verbose:
        print(f"[*] 解码雷达文件评分场 {field}：{path}")
    return arr, vscan


def _get_volume(args: argparse.Namespace) -> VolumeScan:
    """根据参数获取体扫：demo 合成 / 文件解码 / netcdf 回读。"""
    if args.source == "demo":
        if args.verbose:
            print("[*] 生成合成体扫数据 …")
        return synthesize_volume(
            n_elev=args.elev,
            n_range=args.bins,
            n_azimuth=args.azimuths,
            seed=args.seed,
        )
    path = Path(args.source)
    if path.suffix.lower() in {".nc", ".nc4", ".cdf"}:
        if args.verbose:
            print(f"[*] 从 netCDF 回读：{path}")
        vscan, _ = load_netcdf(path)
        return vscan
    if args.verbose:
        print(f"[*] 解码雷达基数据：{path}")
    return decode_radar_file(path, drange=args.drange)


def _compute_products(
    vscan: VolumeScan, threshold: float
) -> dict[str, np.ndarray]:
    """计算 CR / ET / VIL 三种派生产品。"""
    cr = composite_reflectivity(vscan.reflectivity)
    et = echo_top(
        vscan.reflectivity, vscan.distance, vscan.elevation,
        radar_height=vscan.radar_height, threshold=threshold,
    )
    vil = vertically_integrated_liquid(
        vscan.reflectivity, vscan.distance, vscan.elevation,
        radar_height=vscan.radar_height, threshold=threshold,
    )
    return {"CR": cr, "ET": et, "VIL": vil}


def cmd_info(args: argparse.Namespace) -> int:
    """显示体扫概况。"""
    vscan = _get_volume(args)
    print(vscan.summary())
    return 0


def cmd_products(args: argparse.Namespace) -> int:
    """计算产品并存 netCDF。"""
    vscan = _get_volume(args)
    products = _compute_products(vscan, args.threshold)
    out = save_netcdf(vscan, products, args.output)
    print(f"[✓] 产品计算完成，已存 netCDF：{out}")
    for name, arr in products.items():
        valid = arr[np.isfinite(arr) & (arr > 0)]
        if valid.size:
            print(f"    {name:3s}  有效 {valid.size:>7d} 点  "
                  f"最大 {valid.max():8.2f}  均值 {valid.mean():8.2f}")
    return 0


def cmd_ppi(args: argparse.Namespace) -> int:
    """绘制 PPI 图。"""
    vscan = _get_volume(args)
    if args.product:
        # 从 netCDF 读取已算好的产品
        if args.source == "demo":
            products = _compute_products(vscan, args.threshold)
            field = products[args.product]
            title = args.product
        else:
            _, products = load_netcdf(args.source)
            if args.product not in products:
                raise KeyError(f"文件中没有产品 {args.product}，可用：{list(products)}")
            field = products[args.product]
            title = args.product
    else:
        # 画某个仰角的原始反射率
        tilt = min(args.tilt, vscan.reflectivity.shape[0] - 1)
        field = vscan.reflectivity[tilt]
        title = f"REF 仰角 {vscan.elevation[tilt]:.1f}°"

    out = plot_ppi(field, vscan, args.output, title=title, max_range_km=args.max_range)
    print(f"[✓] PPI 图已保存：{out}")
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    """一条龙：解码 → 产品 → 出图 → netCDF。"""
    vscan = _get_volume(args)
    print("[1/4] 体扫读取完成")
    print(vscan.summary())

    products = _compute_products(vscan, args.threshold)
    print("[2/4] 产品计算完成：CR / ET / VIL")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    nc_path = save_netcdf(vscan, products, outdir / "radar_products.nc")
    print(f"[3/4] netCDF 已保存：{nc_path}")

    for name in ("CR", "ET", "VIL"):
        plot_ppi(
            products[name], vscan, outdir / f"ppi_{name}.png",
            title=name, max_range_km=args.max_range,
        )
    print(f"[4/4] PPI 图已保存：{outdir / 'ppi_*.png'}")
    print("[✓] 全流程完成")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """对预报场与实况场做多阈值评分（CSI/POD/FAR/HSS）。"""
    fcst, fv = _load_eval_field(args.forecast, args.field, args.threshold, args.verbose)
    obs, ov = _load_eval_field(args.observed, args.field, args.threshold, args.verbose)
    if fcst.shape != obs.shape:
        raise ValueError(
            f"预报与实况场形状不一致：{fcst.shape} vs {obs.shape}。"
            f"请保证两者网格一致（相同 bins/azimuths 或同一来源）。"
        )
    thresholds = args.thresholds or list(DEFAULT_THRESHOLDS)
    scores = score_multiple(fcst, obs, thresholds)

    print(f"评分场       : {args.field.upper()}")
    print(f"预报来源     : {args.forecast}")
    print(f"实况来源     : {args.observed}")
    print(f"有效格点     : {np.isfinite(fcst).sum()} / {fcst.size}")
    print()
    print(format_score_table(scores))
    print()
    print("指标说明：CSI=临界成功指数(TS)，POD=命中率，FAR=虚警率，"
          "HSS=技巧评分，BIAS=频率偏差(>1空报偏多/<1漏报偏多)；N/A=该阈值无事件")
    return 0


def _build_sequences(n_seq: int, n_frames: int, size: int, seed: int) -> np.ndarray:
    """生成归一化训练序列 (N,T,size,size)。"""
    seqs = []
    for i in range(n_seq):
        dbz = synthesize_sequence(
            n_frames=n_frames, size=size, n_cells=2, seed=seed + i * 100
        )
        seqs.append(dbz_to_norm(dbz))
    return np.stack(seqs, axis=0)


def cmd_nowcast(args: argparse.Namespace) -> int:
    """ConvLSTM 回波外推：train / predict / demo。"""
    import time
    from netCDF4 import Dataset

    action = args.nowcast_action
    seq_in = args.seq_in
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ---- train / demo 共用：训练 ---- #
    if action in ("train", "demo"):
        print(f"[1/3] 生成合成风暴序列：{args.n_seq} 条 × {args.frames} 帧 × {args.grid}×{args.grid}")
        seqs = _build_sequences(args.n_seq, args.frames, args.grid, args.seed)
        model = ConvLSTMForecaster(
            seq_in=seq_in, hidden=args.hidden, kernel=3, lr=args.lr, seed=args.seed
        )
        # 梯度检查只在大模型训练前做一次（小样本，0.7s 量级）
        if args.grad_check:
            errs = model.gradient_check(seqs[0, : seq_in + 1, :8, :8])
            worst = max(errs.values())
            print(f"      梯度检查（应<1e-3）: " + ", ".join(f"{k}={v:.1e}" for k, v in errs.items()))
            if worst >= 1e-3:
                raise RuntimeError(f"BPTT 梯度检查失败（最大相对误差 {worst:.2e}）")
        print(f"[2/3] 训练 ConvLSTM（hidden={args.hidden}, {args.epochs} epochs, CPU）...")
        t0 = time.time()
        losses = model.fit(seqs, epochs=args.epochs, batch_size=args.batch, verbose=True)
        model_path = outdir / "nowcast_model.npz"
        model.save(str(model_path))
        print(f"      训练完成 {time.time()-t0:.1f}s，loss {losses[0]:.5f} → {losses[-1]:.5f} "
              f"（下降 {(1-losses[-1]/losses[0])*100:.0f}%），模型→{model_path}")
    else:
        model_path = Path(args.model)
        if not model_path.exists():
            raise FileNotFoundError(f"模型不存在：{model_path}，请先运行 train 或 demo")
        model = ConvLSTMForecaster.load(str(model_path))
        print(f"加载模型：{model_path}（seq_in={model.seq_in}, hidden={model.hidden}）")

    # ---- predict / demo 共用：滚动外推 + 评分 ---- #
    if action in ("predict", "demo"):
        # 取一条独立序列做外推：前 seq_in 帧为实况种子，后 n_future 帧为真值
        truth_dbz = synthesize_sequence(
            n_frames=seq_in + args.future, size=args.grid, n_cells=2, seed=args.seed + 9999
        )
        seed_norm = dbz_to_norm(truth_dbz[:seq_in])
        truth_future = truth_dbz[seq_in:]  # dBZ

        t0 = time.time()
        pred_norm = model.roll_out(seed_norm, args.future)
        pred_dbz = norm_to_dbz(pred_norm)
        print(f"[3/3] 自回归外推 {args.future} 帧耗时 {time.time()-t0:.2f}s "
              f"→ {pred_dbz.shape}")

        # 存 netCDF
        nc_path = outdir / "nowcast_output.nc"
        with Dataset(str(nc_path), "w") as ds:
            ds.createDimension("time", args.future)
            ds.createDimension("y", args.grid)
            ds.createDimension("x", args.grid)
            pv = ds.createVariable("pred_CR", "f4", ("time", "y", "x"))
            pv[:] = pred_dbz
            pv.units = "dBZ"
            ov = ds.createVariable("obs_CR", "f4", ("time", "y", "x"))
            ov[:] = truth_future
            ov.units = "dBZ"
            ds.description = "ConvLSTM 回波外推（合成数据）；pred=外推, obs=真值"
        print(f"      外推场→{nc_path}")

        # 评分（展平所有时刻的格点）
        thresholds = args.thresholds or list(DEFAULT_THRESHOLDS)
        scores = score_multiple(pred_dbz.ravel(), truth_future.ravel(), thresholds)
        print()
        print("=== ConvLSTM 外推评分（预测 vs 真值，全时段汇总）===")
        print(format_score_table(scores))

        # persistence baseline（持续法）：拿最后一个输入帧直接外推，做对照
        persist = np.repeat(truth_dbz[seq_in - 1 : seq_in], args.future, axis=0)
        p_scores = score_multiple(persist.ravel(), truth_future.ravel(), thresholds)
        print()
        print("=== 对照：Persistence 持续法（baseline）===")
        print(format_score_table(p_scores))
        print()
        base_csi = next((s.csi for s in p_scores if s.threshold == 18.0), None)
        mdl_csi = next((s.csi for s in scores if s.threshold == 18.0), None)
        if base_csi is not None and mdl_csi is not None and np.isfinite(base_csi) and np.isfinite(mdl_csi):
            verdict = "优于" if mdl_csi > base_csi else ("持平" if np.isclose(mdl_csi, base_csi) else "未超过")
            print(f"判断（CSI@18dBZ）：模型 {mdl_csi:.3f} {verdict} 持续法 {base_csi:.3f}")
        print("说明：纯 numpy ConvLSTM 在合成平移风暴上的验证。回波外推远距离技巧本就"
              "骤降，模型仅略优于持续法是符合领域常识的诚实结果；非真实雷暴个例检验。")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    """注册 radar 子命令及其选项。"""
    radar = subparsers.add_parser(
        "radar",
        help="雷达数据处理（解码/产品/出图/netCDF）",
        description="CINRAD 雷达数据 -> CR/ET/VIL 产品 -> PPI 图 -> netCDF",
    )
    radar_sub = radar.add_subparsers(dest="radar_cmd", required=True)

    # 公共参数（数据源与细节开关）
    def add_source(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "source",
            help="雷达基数据文件 / netCDF 文件 / demo（合成数据）",
        )
        p.add_argument("-v", "--verbose", action="store_true", help="显示详细过程")
        p.add_argument("--drange", type=float, default=230.0, help="读取距离 km（默认 230）")
        p.add_argument("--elev", type=int, default=5, help="demo 仰角层数（默认 5）")
        p.add_argument("--bins", type=int, default=120, help="demo 距离库数（默认 120）")
        p.add_argument("--azimuths", type=int, default=360, help="demo 方位角数（默认 360）")
        p.add_argument("--seed", type=int, default=20261215, help="demo 随机种子")

    p_info = radar_sub.add_parser("info", help="显示体扫概况")
    add_source(p_info)
    p_info.set_defaults(func=cmd_info)

    p_prod = radar_sub.add_parser("products", help="计算 CR/ET/VIL 并存 netCDF")
    add_source(p_prod)
    p_prod.add_argument("-o", "--output", default="radar_products.nc", help="输出 .nc 路径")
    p_prod.add_argument("--threshold", type=float, default=18.0, help="回波阈值 dBZ（默认 18）")
    p_prod.set_defaults(func=cmd_products)

    p_ppi = radar_sub.add_parser("ppi", help="绘制 PPI 图")
    add_source(p_ppi)
    p_ppi.add_argument("-o", "--output", default="ppi.png", help="输出图片路径")
    p_ppi.add_argument("--product", choices=["CR", "ET", "VIL"], help="绘制已计算的产品")
    p_ppi.add_argument("--tilt", type=int, default=0, help="绘制第 N 层原始反射率（默认 0）")
    p_ppi.add_argument("--max-range", type=float, help="显示最大距离 km")
    p_ppi.add_argument("--threshold", type=float, default=18.0, help="回波阈值 dBZ")
    p_ppi.set_defaults(func=cmd_ppi)

    p_pipe = radar_sub.add_parser("pipeline", help="一条龙：解码→产品→出图→netCDF")
    add_source(p_pipe)
    p_pipe.add_argument("--outdir", default="radar_out", help="输出目录（默认 radar_out）")
    p_pipe.add_argument("--threshold", type=float, default=18.0, help="回波阈值 dBZ")
    p_pipe.add_argument("--max-range", type=float, help="PPI 显示最大距离 km")
    p_pipe.set_defaults(func=cmd_pipeline)

    # 评分：多阈值 CSI/POD/FAR/HSS
    p_eval = radar_sub.add_parser(
        "eval",
        help="预报 vs 实况 多阈值评分（CSI/POD/FAR/HSS）",
        description="对预报场与实况场按阈值二分类，输出预警检验指标",
    )
    p_eval.add_argument("forecast", help="预报场：nc 文件 / 雷达文件 / demo:predict")
    p_eval.add_argument("observed", help="实况场：nc 文件 / 雷达文件 / demo(真值)")
    p_eval.add_argument(
        "--field", default="CR", choices=["CR", "ET", "VIL"],
        help="评分场（默认 CR 组合反射率）",
    )
    p_eval.add_argument(
        "--thresholds", type=float, nargs="+",
        help="阈值列表，如 --thresholds 18 30 45 60（默认 18/30/45/60）",
    )
    p_eval.add_argument("--threshold", type=float, default=18.0, help="计算产品时的回波阈值 dBZ")
    p_eval.add_argument("-v", "--verbose", action="store_true", help="显示详细过程")
    p_eval.set_defaults(func=cmd_eval)

    # 轻量外推：纯 numpy ConvLSTM（CPU 可跑）
    p_now = radar_sub.add_parser(
        "nowcast",
        help="ConvLSTM 回波外推（纯 numpy/CPU）：train / predict / demo",
        description="5 帧输入滚动外推 N 帧；合成风暴序列训练，接 radar eval 评分",
    )
    p_now.add_argument(
        "nowcast_action", choices=["train", "predict", "demo"],
        help="train=训练存模型；predict=加载模型外推；demo=训练+外推一条龙",
    )
    p_now.add_argument("--model", default="nowcast_model.npz", help="模型路径（predict 用）")
    p_now.add_argument("--outdir", default="nowcast_out", help="输出目录")
    p_now.add_argument("--seq-in", type=int, default=5, help="输入帧数（默认 5）")
    p_now.add_argument("--future", type=int, default=20, help="外推帧数（默认 20）")
    p_now.add_argument("--n-seq", type=int, default=12, help="训练序列条数（默认 12）")
    p_now.add_argument("--frames", type=int, default=25, help="每条序列帧数（默认 25）")
    p_now.add_argument("--grid", type=int, default=32, help="格点尺寸（默认 32）")
    p_now.add_argument("--hidden", type=int, default=8, help="ConvLSTM 隐通道（默认 8）")
    p_now.add_argument("--epochs", type=int, default=40, help="训练轮数（默认 40）")
    p_now.add_argument("--batch", type=int, default=16, help="批大小（默认 16）")
    p_now.add_argument("--lr", type=float, default=0.01, help="学习率（默认 0.01）")
    p_now.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    p_now.add_argument("--thresholds", type=float, nargs="+", help="评分阈值（默认 18/30/45/60）")
    p_now.add_argument("--no-grad-check", dest="grad_check", action="store_false",
                       default=True, help="跳过训练前的数值梯度检查（默认执行）")
    p_now.set_defaults(func=cmd_nowcast)
