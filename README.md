<div align="center">

<img src="assets/project-hero.svg" alt="FM9G4B-V Grid · rescue grid detection and LoRA" width="100%" />

# FM9G4B-V 无人搜救栅格目标识别

**黑白栅格图 · 多模态 LoRA 微调 · 图像框推理与模型验证**

[项目架构](#项目架构)　·　[实验成果](#实验成果)　·　[模型权重](#trained-artifact)　·　[比赛接口](docs/COMPETITION.md)

</div>

2026 无人系统具身智能算法挑战赛相关九格多模态 LoRA 训练、黑白栅格框识别与评估项目。保留训练入口、训练日志、权重、模型校验值和三轮实验记录。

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

## 实验资料与模型复现

- [比赛流程与接口](docs/COMPETITION.md)
- [历史比赛镜像地图验证](evaluation/competition_map/README.md)
- [RGB 图像识别实验](https://github.com/xingjieke832-stack/fm9g4bv-rgb-training)

当前默认第 2 轮 adapter，第三轮作为候选；两者均尚未达到比赛镜像实际栅格定位验收。以下原项目说明保留详细复现记录。

---

## FM9G4B-V rescue grid adapter

This repository stores a trained **LoRA adapter**, its training code, and evaluation evidence for locating one tank and two bunkers in monochrome grid images. It does **not** contain the 9 GB FM9G4B-V base model. The adapter alone cannot run.

## Trained artifact

- Current run: `20260917T163358Z_round2_train_36701`, continued from round one
- Adapter: `adapter/adapter_model.safetensors` (84,527,104 bytes) and `adapter/adapter_config.json`
- Adapter SHA-256: `6132de990e7a1ca3e11c6e14f07384470e77873d8dee076d79a8d8d1c2d5e60b`
- Base model hashes: `base_model_sha256.json`; verify these before using another mirror
- Training environment: NVIDIA L40, PyTorch 2.3.1+cu121, Transformers 4.44.2, PEFT 0.14.0, BF16
- Round one: 25 optimizer steps on 20 original training images plus 80 tank-shift variants. Round two: 22 optimizer steps, continued from the round-one adapter, on 91 original images (20 old + 71 newly screened). Both used batch size 1, gradient accumulation 4, LoRA rank 16 / alpha 32, and frozen vision backbone/base language weights.

Round two screened 275 newly numbered pairs and selected 95 through geometric and bunker-shape checks with visual spot checks. The 150-image pool was split into 91 train, 18 validation, 11 new evaluation, and 30 old regression images. The new labels are automatically derived from colored boxes and have not all received individual human review. Small dense-grid crops and invalid sample `0571` were excluded.

| Evaluation set | Round one adapter | Current round two adapter |
| --- | ---: | ---: |
| New 11-image mean box IoU | 0.3765 | **0.5653** |
| New 11-image mean center error, percentage points | 6.58 | **4.61** |
| Old 30-image mean box IoU | 0.4709 | **0.5527** |
| Old 30-image mean center error, percentage points | 4.62 | **3.44** |

All outputs parsed as JSON. Mean IoU improved for 9/11 new images and 25/30 old images; some individual images worsened. These results show improvement on similar synthetic images. Real competition images require a separate evaluation. See `evaluation/round2/` for the complete second-round report, metrics, dataset manifest, and logs. The round-one adapter remains available from Git commit `3de383ee6994d507894a2a09852d3ed150d7f712` and the local/mirror backup. No UAV or UGV application code is changed here.

## Third-round candidate (not the default adapter)

`candidates/round3/` contains the next LoRA adapter, SHA-256 `d7b7d1a2043c3f7f60825b4b81ab6fab0e71a88211a62a816d309103d59eb9db`. It continued from round two after five more left-position tank images passed image and label review. On unchanged synthetic sets, mean IoU rose from `0.5653` to `0.5983` (new 11) and from `0.5527` to `0.5867` (old 30).

**The candidate still missed the tank and bunkers on a map generated by the competition mirror.** It has not passed actual-map acceptance or UAV/UGV integration. The repository's default `adapter/` remains the round-two checkpoint for reproducibility and rollback; that checkpoint also did not pass the actual-map check. See `evaluation/round3/report.md` and `evaluation/round3/comparison.json`. No raw image dataset or base model is stored here.

To inspect the candidate separately:

```bash
python infer.py --base /home/ubuntu/PX4PSP/demo/FM9G4B-V --adapter candidates/round3 --image /path/to/unmarked_grid.png
```

## Use on another GPU mirror

1. Make the **same** FM9G4B-V base model available and compare its `config.json` and `pytorch_model.bin` SHA-256 values with `base_model_sha256.json`.
2. Use a CUDA environment with compatible PyTorch, Transformers, PEFT, Pillow, and the base model's custom code.
3. Copy or clone this repository to a separate directory on the target mirror. Keep the adapter files together.
4. Run:

```bash
python infer.py --base /home/ubuntu/PX4PSP/demo/FM9G4B-V --image /path/to/unmarked_grid.png
```

`infer.py` loads the base model and this adapter, then prints the three bounding boxes. Run it separately from the competition vehicle processes until integration has been tested. The trained adapter is a separate add-on; copying the training script alone does not transfer trained behavior.

`training/` contains the isolated training source, continuation script, and data-preparation code. Each training script deletes itself **on the training mirror** after a successful full run; this repository preserves source copies for reproducibility. GPU memory is checked only after the training worker exits.

---

<p align="center"><sub><a href="https://github.com/xingjieke832-stack">xiaoxin · 项目作品集</a>　·　<a href="assets/badges/ATTRIBUTION.md">徽章来源</a></sub></p>
