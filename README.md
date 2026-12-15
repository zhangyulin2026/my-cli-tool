# my-cli-tool

一个气象雷达工具 CLI：CINRAD 基数据解码 → CR/ET/VIL 派生产品 → PPI 出图 → netCDF 输出。

v0.2.0 起内置 PyCINRAD 的核心产品算法（纯 numpy 实现，无需安装气象专业库即可算产品）。

## 项目结构

```
my-cli-tool/
├── pyproject.toml
├── src/
│   └── my_cli_tool/
│       ├── __init__.py          # 版本号
│       ├── __main__.py          # 命令行入口
│       └── radar/               # 雷达工具
│           ├── cli.py           #   子命令实现
│           ├── algorithms.py    #   CR/ET/VIL 算法（移植 PyCINRAD，纯 numpy）
│           ├── volume.py        #   体扫数据模型 + 合成数据生成器
│           ├── io.py            #   CINRAD 解码（可选 cinrad）+ netCDF 读写
│           └── plot.py          #   PPI 极坐标绘图（纯 matplotlib）
├── .gitignore
└── LICENSE
```

## 安装

```bash
git clone https://github.com/zhangyulin2026/my-cli-tool.git
cd my-cli-tool
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -e .
```

基础依赖：`numpy / xarray / netCDF4 / matplotlib`。

**可选**：要读取真实 CINRAD 原始基数据时，再装 `pip install cinrad`（PyCINRAD）。不装也能用 `demo` 合成数据跑通全流程。

## 快速上手：零数据体验完整流程

```bash
# 生成合成体扫，跑通 解码→产品→出图→netCDF 全链路
my-cli-tool radar pipeline demo --outdir out/

# 输出：
#   out/radar_products.nc   含 REF/CR/ET/VIL 的 netCDF
#   out/ppi_CR.png          组合反射率 PPI
#   out/ppi_ET.png          回波顶高 PPI
#   out/ppi_VIL.png         液态水含量 PPI
```

## 命令一览

```bash
my-cli-tool radar info demo                    # 查看体扫概况
my-cli-tool radar products demo -o prod.nc     # 计算 CR/ET/VIL 存 netCDF
my-cli-tool radar ppi demo --product CR -o p.png --max-range 200
my-cli-tool radar pipeline demo --outdir out/  # 一条龙

# 处理真实雷达文件（需 cinrad）
my-cli-tool radar info /path/Z_RADR1_I_....
my-cli-tool radar pipeline /path/radar.bin --outdir out/

# 回读 netCDF 再出图
my-cli-tool radar info out/radar_products.nc
my-cli-tool radar ppi out/radar_products.nc --product VIL -o vil.png

# 预报 vs 实况 多阈值评分（合成配对 demo）
my-cli-tool radar eval demo:predict demo --field CR
my-cli-tool radar eval demo:predict demo --field CR --thresholds 18 30 45 60
```

`source` 参数三选一：`demo`（合成数据）｜雷达基数据文件路径｜`*.nc` 文件。

> **真实数据解码已验证**：用符合 CINRAD SA(SAB) 二进制规范构建的体扫文件，经 PyCINRAD 的 `CinradReader` 真实解码后，`info / products / ppi / pipeline` 全链路跑通（3 反射率层 × 230 距离库 × 360 方位，仰角 0.5/2.5/4.5°）。解码路径覆盖了老格式属性名、距离 km→m、方位角/仰角单位、REF 转置等兼容性处理，`tests/test_decode.py` 已固化为回归测试。新标准格式（`StandardData`）同理兼容。

## 关于算法

CR / ET / VIL 移植自 [PyCINRAD](https://github.com/CyanideCN/PyCINRAD)（GPL-3.0），去掉了 metpy/cartopy 依赖，便于在无气象专业库的机器上计算与核对：

- **CR**：各仰角反射率逐径向取最大值
- **ET**：反射率 ≥ 阈值（默认 18 dBZ）的最高回波高度
- **VIL**：`Σ 3.44e-6 · Z^(4/7) · Δh`（Z = 10^(dBZ/10)），阈值以上累加

算法出处：肖艳姣, 马中元, 李中华. 改进的雷达回波顶高、垂直积分液态水含量及其密度算法[J]. 暴雨灾害, 2009, 28(3):20-24.

> 注：核心算法移植自 GPL 项目，**若用于闭源商业用途请自行评估许可证兼容性**；科研与内部使用无碍。

## 预报评分（radar eval）

预警检验工具：把预报场与实况场按阈值二分类，输出业务常用指标。纯 numpy，零 GPU 依赖。

```bash
# 合成配对：demo:predict 是叠加了位移+衰减的"预报"，demo 是"实况"真值
my-cli-tool radar eval demo:predict demo --field CR --thresholds 18 30 45 60

# 真实场景：两个 netCDF（各自含 CR/ET/VIL 产品），逐格点评分
my-cli-tool radar eval 预报.nc 实况.nc --field CR --thresholds 18 30 45 60
```

输出示例（合成配对）：
```
阈值   命中  漏报  空报  正确   CSI    POD    FAR    HSS    BIAS
  18  3805  1616   614  37165   0.63   0.70   0.14   0.74   0.82
  30   506   630   335  41729   0.34   0.45   0.40   0.50   0.74
```

指标含义：
- **CSI / TS** = H/(H+M+F)：临界成功指数，综合漏报与空报，主指标
- **POD** = H/(H+M)：命中率（占实况的比例）
- **FAR** = F/(H+F)：虚警率（占预报的比例）
- **HSS**：相对随机预报的技巧评分，0 为无技巧、1 为完美
- **BIAS** = (H+F)/(H+M)：>1 空报偏多，<1 漏报偏多

约定：预报与实况须同一网格；NaN/缺测自动剔除；某阈值无事件时指标记为 N/A。`ET` 场阈值单位是米（如 3000 6000 9000）。`tests/test_evaluate.py` 固化了 6 项数值正确性测试。

## License

MIT
