# FM9G4B-V rescue grid adapter

This private repository stores a trained **LoRA adapter**, its training code, and evaluation evidence for locating one tank and two bunkers in monochrome grid images. It does **not** contain the 9 GB FM9G4B-V base model. The adapter alone cannot run.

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
