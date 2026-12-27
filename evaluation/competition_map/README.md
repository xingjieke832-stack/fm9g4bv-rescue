# 历史比赛镜像地图离线验证

输入 `new_best.pgm`（1017×616）由比赛镜像于 2026-09-16 写出。其 SHA-256 为 `d82f568c19d495f34ac56d11f88d491d68fc4007f2470166817c3ae585dc324f`。此目录为工作区 `validation_runs/20260918_competition_input` 的验证证据。

| Adapter | tank 框 | bunker1 框 | bunker2 框 | 耗时 |
| --- | --- | --- | --- | ---: |
| Round 1 | [68,43,87,64] | [59,16,74,39] | [59,69,74,92] | 6.02 s |
| Round 2 | [59,40,76,68] | [52,10,73,45] | [53,62,74,90] | 5.74 s |
| Round 3 | [59,40,76,62] | [53,10,73,44] | [53,64,73,93] | 5.66 s |

![原始栅格](new_best.pgm.png)
![第二轮预测叠框](round2_overlay.png)
![第三轮预测叠框](round3_baseline_overlay.png)

复现（需要同一 FM9G4B-V 基座和 CUDA 环境）：

```bash
python evaluation/competition_map/infer_real_grid.py \
  --base /path/to/FM9G4B-V --adapter adapter \
  --image evaluation/competition_map/new_best.pgm --output /tmp/round2.json
```

同图均有明显位置偏差，不能据此推断比赛总体识别率。第三轮扩展几何提示词在此图有所改善，但在 18 张验证原图的平均 IoU 从 0.6076 降至 0.4714，故仍使用原提示词。逐图结果和提示词见本目录以及 `../round3/`。
