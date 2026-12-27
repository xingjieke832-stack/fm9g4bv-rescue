<div align="center">

<img src="assets/project-hero.svg" alt="FM9G4B-V Grid · rescue grid detection and LoRA" width="100%" />

# FM9G4B-V 无人搜救栅格目标识别

**黑白栅格图 · 多模态 LoRA 微调 · 图像框推理与模型验证**

[实验成果](#实验成果)　·　[技术栈](#技术栈--tech-stack)　·　[项目架构](#项目架构)　·　[模型权重](#trained-artifact)

</div>

2026 无人系统具身智能算法挑战赛相关实验项目。基于 FM9G4B-V 研究黑白栅格图目标定位，完成数据筛查、LoRA 微调、固定集对比评估和模型产物校验。

**成果速览**

- **三轮 BF16 LoRA 训练**：保留 L40 训练日志、数据版本、默认及候选 adapter 权重和 SHA-256。
- **固定集平均 IoU 提升**：同一组新 11 张合成图由 0.3765 提升至 **0.5983**，旧 30 张回归图由 0.4709 提升至 **0.5867**。
- **可追溯的实际地图诊断**：保留独立预测结果、人工复核标框示意和接入验收条件。

[三轮数据与训练记录](docs/COMPETITION.md) · [同图对比报告](evaluation/round3/report.md) · [完整评估数据](evaluation/round3/comparison.json)

## 技术栈 · Tech stack

![FM9G4B-V](assets/badges/fm9g4b-v.svg) ![PyTorch](assets/badges/pytorch.svg) ![Transformers](assets/badges/transformers.svg) ![PEFT](assets/badges/peft.svg) ![LoRA](assets/badges/lora.svg) ![BF16](assets/badges/bf16.svg) ![CUDA](assets/badges/cuda.svg)

![Python](assets/badges/python.svg) ![Pillow](assets/badges/pillow.svg) ![JSON](assets/badges/json.svg) ![Bounding Box](assets/badges/bounding-box.svg) ![IoU](assets/badges/iou.svg) ![SHA-256](assets/badges/sha256.svg)

**比赛相关上下游技术**

![Occupancy Grid](assets/badges/occupancy-grid.svg) ![FAST-LIO](assets/badges/fast-lio.svg)

## 项目架构

<p align="center"><img src="assets/architecture.svg" alt="独立栅格实验架构：无框输入、标签检查、FM9G4B-V LoRA、adapter、JSON 推理、固定集评估与实际地图校验" width="100%" /></p>

在官方点云投影得到的二维地图上研究独立目标识别，用图片宽高整数百分比框表示一个 `tank` 和上下两个 `bunker`。比赛系统的坐标转换及控制接入流程见 [比赛流程与接口](docs/COMPETITION.md)。

## 实验成果

| 已完成成果 | 可核对记录 |
| --- | --- |
| **三轮 BF16 LoRA 实验** | L40 训练日志、数据统计与验证记录完整保留 |
| **固定集平均 IoU 持续提升** | 新 11 张由 0.3765 提高至 0.5983，旧 30 张由 0.4709 提高至 0.5867 |
| **模型产物校验** | 第 2 轮默认 adapter 和第 3 轮候选，各含 84,527,104 字节权重及 SHA-256 |
| **实际地图离线诊断** | 历史镜像原图、预测 JSON 与叠框验证记录 |

<p align="center"><img src="assets/experiment-results.svg" alt="两组保持不变的合成回归图上三轮模型平均 IoU 变化" width="100%" /></p>

### 栅格地图展示

<p align="center"><img src="assets/manual-map-annotation.png" alt="历史实际生成栅格地图：一个 tank 与上下两个 bunker 的人工复核标框" width="100%" /><br><sub>实际生成栅格地图 · 人工复核标注示意</sub></p>

[标框坐标和原图来源](assets/manual-map-annotation.json) · [完整历史镜像验证记录](evaluation/competition_map/README.md)

### 模型预测精选样本

<p align="center"><img src="assets/round3-sample-0096.png" alt="第三轮旧 30 张回归集精选样本 0096 的真实模型预测框，三框平均 IoU 0.723" width="100%" /><br><sub>第 3 轮 · 旧回归集精选样本 0096 · 使用原始预测坐标绘制</sub></p>

[样本评估记录](assets/round3-sample-0096.json) · [逐图预测](evaluation/round3/after_old30.jsonl) · [全量回归结果](evaluation/round3/comparison.json)

上述 IoU 指标来自相似生成图的固定实验集；实际镜像地图定位及 UAV/UGV 集成验收仍需独立评估。

### 工程复盘与技术决策

| 实践重点 | 实际处理与证据 |
| --- | --- |
| 数据质量 | 第 3 轮重新复核未使用候选，恢复 5 张符合目标几何条件的图片，原有测试划分保持固定。见 [数据复查](evaluation/round3/report.md#数据复查)。 |
| 公平比较 | 使用相同 11 张新留出图及 30 张旧回归图比较 adapter，保留逐图结果、IoU、中心误差及退步样本。见 [对比数据](evaluation/round3/comparison.json)。 |
| 模型选择 | 较长几何提示词虽改善单图位置，但同一 18 张验证图的 IoU 从 0.6076 降至 0.4714，因此保留原提示词和默认第 2 轮 adapter。见 [提示词验证](evaluation/round3/report.md#镜像地图与提示词验证)。 |

## 实验资料与模型复现

- [比赛流程与接口](docs/COMPETITION.md)
- [历史比赛镜像地图验证](evaluation/competition_map/README.md)
- [RGB 图像识别实验](https://github.com/xingjieke832-stack/fm9g4bv-rgb-training)

当前默认第 2 轮 adapter，第 3 轮作为候选。详细权重和复现信息见下方，实际地图使用须经过独立定位验收。

---

## Trained artifact

**可复现模型权重与训练环境**

| 产物 | 路径与校验 |
| --- | --- |
| 第 2 轮默认 adapter | [`adapter/`](adapter/)，权重 84,527,104 字节，SHA-256 `6132de990e7a1ca3e11c6e14f07384470e77873d8dee076d79a8d8d1c2d5e60b` |
| 第 3 轮候选 adapter | [`candidates/round3/`](candidates/round3/)，SHA-256 `d7b7d1a2043c3f7f60825b4b81ab6fab0e71a88211a62a816d309103d59eb9db` |
| 基础模型一致性 | [`base_model_sha256.json`](base_model_sha256.json) |
| 训练环境 | NVIDIA L40 · PyTorch 2.3.1+cu121 · Transformers 4.44.2 · PEFT 0.14.0 · BF16 |

第 1 轮使用 20 张原图和 80 张坦克平移衍生图，共 25 优化步。第 2 轮从第 1 轮 adapter 接续，在 91 张原图上完成 22 步。第 3 轮继续训练 96 张图，共 24 步。训练采用 rank 16、alpha 32、batch size 1、梯度累积 4，视觉主干与基础模型权重冻结。详细数据划分与训练配置见 [第 2 轮报告](evaluation/round2/report.md)、[第 3 轮报告](evaluation/round3/report.md)。

第 2 轮对 275 对新增图进行筛查，选入 95 张。完整数据池共 150 张原图，划分为 91 训练、18 验证、11 新留出及 30 旧回归。部分标签由彩色框自动转换，仍需独立人工核对。第 1 轮 adapter 可从 Git 提交 `3de383ee6994d507894a2a09852d3ed150d7f712` 追溯。

## 单图推理与复现

在兼容 CUDA 环境中准备同版本 FM9G4B-V 基础模型（仓库不随附 9 GB 基座），核对基座与 adapter 哈希后，使用保存的真实无框地图运行独立推理：

```bash
python infer.py --base /path/to/FM9G4B-V \
  --image evaluation/competition_map/new_best.pgm

python infer.py --base /path/to/FM9G4B-V \
  --adapter candidates/round3 \
  --image evaluation/competition_map/new_best.pgm
```

脚本加载基座和对应 adapter，输出三类目标的 JSON 图片百分比框。完整历史地图复现与记录导出见 [地图验证](evaluation/competition_map/README.md)。独立运行该脚本可查看真实输出，比赛车辆接入须进一步完成地图坐标标定与验收。

`training/` 保存独立训练代码、续训脚本与数据准备程序，`evaluation/` 保存逐图回复、训练日志和数据清单。训练镜像中成功结束的临时启动脚本按原运行约定清理，Git 仓库保留源文件以便复现。GPU 显存记录在训练进程结束后核对。

---

<p align="center"><sub><a href="https://github.com/xingjieke832-stack">xiaoxin · 项目作品集</a>　·　<a href="assets/badges/ATTRIBUTION.md">徽章来源</a></sub></p>
