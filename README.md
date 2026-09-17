# FM9G4B-V rescue grid adapter

This private repository stores a trained **LoRA adapter**, its training code, and evaluation evidence for locating one tank and two bunkers in monochrome grid images. It does **not** contain the 9 GB FM9G4B-V base model. The adapter alone cannot run.

## Trained artifact

- Run: `20260917T152333Z_train_12213`
- Adapter: `adapter/adapter_model.safetensors` (84,527,104 bytes) and `adapter/adapter_config.json`
- Adapter SHA-256: `af51a35a02b636f9c5733aef1a28417d181d842fc5ed000285001dc0fe761250`
- Base model hashes: `base_model_sha256.json`; verify these before using another mirror
- Training environment: NVIDIA L40, PyTorch 2.3.1+cu121, Transformers 4.44.2, PEFT 0.14.0, BF16
- Training: 1 epoch, 25 optimizer steps, batch size 1, gradient accumulation 4, LoRA rank 16 / alpha 32, frozen vision backbone and base language weights

The dataset used 20 original training images plus 80 tank-shift variants, 5 validation images, and 30 held-out test images. The 100 training records are **not** 100 independent captures. Small dense-grid crops and invalid sample `0571` were excluded.

| Same 30 held-out synthetic images | Base model | With adapter |
| --- | ---: | ---: |
| Parseable JSON answers | 30/30 | 30/30 |
| Mean box IoU | 0.0259 | 0.4709 |
| Mean center error, percentage points | 34.38 | 4.62 |

These results show improvement on similar synthetic images. Real competition images require a separate evaluation. See `evaluation/` for metrics, dataset summary, and the training log. No UAV or UGV application code is changed here.

## Use on another GPU mirror

1. Make the **same** FM9G4B-V base model available and compare its `config.json` and `pytorch_model.bin` SHA-256 values with `base_model_sha256.json`.
2. Use a CUDA environment with compatible PyTorch, Transformers, PEFT, Pillow, and the base model's custom code.
3. Copy or clone this repository to a separate directory on the target mirror. Keep the adapter files together.
4. Run:

```bash
python infer.py --base /home/ubuntu/PX4PSP/demo/FM9G4B-V --image /path/to/unmarked_grid.png
```

`infer.py` loads the base model and this adapter, then prints the three bounding boxes. Run it separately from the competition vehicle processes until integration has been tested. The trained adapter is a separate add-on; copying the training script alone does not transfer trained behavior.

`training/` contains the isolated training source and preflight used for this run. The script deletes itself **on the training mirror** after a successful full run; this repository preserves a source copy for reproducibility.
