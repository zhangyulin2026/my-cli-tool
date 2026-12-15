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
