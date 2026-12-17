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
│           ├── plot.py          #   PPI 极坐标绘图（纯 matplotlib）
│           ├── evaluate.py      #   预报 vs 实况 评分（CSI/POD/FAR/HSS）
│           ├── nowcast.py       #   ConvLSTM 回波外推（纯 numpy）
│           └── datafeed.py      #   真实数据接入：极坐标产品 → 格点序列
├── tests/                       # pytest 测试（5 个文件）
├── docs/                        # 文档
│   └── 真实数据接入接口约定.md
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

# ConvLSTM 回波外推（纯 numpy/CPU，一条龙：训练+外推+评分）
my-cli-tool radar nowcast demo --outdir out/nowcast/
my-cli-tool radar nowcast train --epochs 40 --outdir out/nowcast/   # 只训练存模型
my-cli-tool radar nowcast predict --model out/nowcast/nowcast_model.npz --future 20
```

`source` 参数三选一：`demo`（合成数据）｜雷达基数据文件路径｜`*.nc` 文件。

> **数据提醒**：雷达原始基数据（如 `Z_RADR*`、`*.bin`）和输出目录 `out/` 已在 `.gitignore` 中忽略。本仓库是公开的，不要提交业务数据或大文件。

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

## 轻量回波外推（radar nowcast）

CPU 可跑的 ConvLSTM 外推器——**纯 numpy 实现**（无需 torch/CUDA），5 帧输入滚动外推 N 帧。这是 STC-GS 三层落地路径里的第二层：用轻量模型在格点场上做外推，替代需要 4 卡训练的高斯表示方案。

```bash
# 一条龙：合成风暴序列 → 训练 → 滚动外推 20 帧 → 评分（含 persistence 对照）
my-cli-tool radar nowcast demo --outdir out/nowcast/

# 分步：先训练，再加载模型外推
my-cli-tool radar nowcast train --n-seq 12 --frames 25 --grid 32 --hidden 8 --epochs 40
my-cli-tool radar nowcast predict --model out/nowcast/nowcast_model.npz --future 20
```

实现要点：
- **ConvLSTM 单胞**：卷积门控 i/f/o/g + BPTT + Adam，全部 numpy。训练前自动做**数值梯度检查**（相对误差 < 1e-3 才放行），`tests/test_nowcast.py` 固化了梯度正确性。
- **残差学习**：预测"相对最后一帧的变化量"而非绝对场，避免自回归时回波被抹成 0；配 `residual_gate`（默认 0.03）抑制微小残差累积导致的场扩散。
- **诚实的性能判断**：内置 persistence（持续法）baseline 对照。合成平移风暴上 CSI@18dBZ 模型约 0.23 vs 持续法 0.21——**仅略优**。这与领域常识一致（回波外推超过 30 分钟技巧骤降），不要把 demo 分数当成能上业务的能力。

> 这是方法验证与框架搭建，不是可业务部署的预报模型。真正落地需真实格点场训练数据 + 雷电个例校验。
>
> **接真实数据看这里**：[docs/真实数据接入接口约定.md](docs/真实数据接入接口约定.md)。
> 适配层 `my_cli_tool.radar.datafeed` 已把「极坐标 products.nc → 直角格点 → 归一化 → `(N,T,H,W)` 序列 → 契约校验」封装好并实测跑通，最短路径：
>
> ```python
> from my_cli_tool.radar.datafeed import sequences_from_product_ncs
> seqs = sequences_from_product_ncs(sorted_nc_paths, size=32)  # 按时间排序传入
> model.fit(seqs, epochs=40)   # 直接喂，不用改 CLI
> ```

## 开发与测试

先按「安装」一节完成 `pip install -e .`，再装测试依赖并运行：

```bash
pip install pytest
python -m pytest -q
```

`tests/test_decode.py` 需要可选的 `cinrad`，未安装时自动跳过；`tests/test_datafeed.py` 里依赖真实 `products.nc` 的用例在文件缺失时也会跳过。

## License

MIT
