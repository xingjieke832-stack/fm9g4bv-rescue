# FM9G4B-V rescue-grid second training round (2026-09-18)

## Data audit

- Local source contained 570 unmarked/marked image pairs after sample 0571 was deleted. The new numbered block 0296-0570 contained 275 pairs at 465x286 pixels.
- A recorded automatic audit extracted the colored boxes, checked target order and overlap, and checked that each bunker retained a recognizable C shape. Visual spot checks were performed. **95** new images passed; **180** were excluded. The automatically derived boxes have not all been individually reviewed by a human.
- Together with 55 round-one original images, the second-round pool contains **150 distinct original images**. No tank-shift derivatives were added to the second-round data.
- Training: 91 images (20 old + 71 new). Validation: 18 (5 old + 13 new). New held-out evaluation: 11 (IDs 0509-0564). Old regression set: 30 (IDs 0068-0097).
- Splits were kept separate by numbered source ranges. The 11 new test images still look very similar to each other; the old 30-image set had already been inspected after round one. Neither set measures generalization to actual competition camera input.
- Reproducible local data: `dataset_work/fm9g4bv_rescue_v2/` (images, JSON records, manifest, summary). Excluded sample 0571 is absent.

## Training and memory

- Base model: `/home/ubuntu/PX4PSP/demo/FM9G4B-V`; GPU: NVIDIA L40.
- Started from the verified round-one adapter `20260917T152333Z_train_12213` (SHA-256 `af51a35a02b636f9c5733aef1a28417d181d842fc5ed000285001dc0fe761250`).
- Continued BF16 LoRA training of the language attention layers; vision backbone and base language weights remained frozen. Rank 16, alpha 32, batch 1, gradient accumulation 4, initial learning rate 5e-5.
- Three-step smoke passed. Formal run: `20260917T163358Z_round2_train_36701`, one epoch setting, **22 optimizer steps**, 62.5 seconds trainer runtime. The trainer reported epoch 0.967 (88 of 91 batch positions under gradient accumulation 4); three remaining positions did not contribute to an optimizer step. Training loss 0.6089; validation loss 0.5740 on the new validation set. This loss is not directly comparable with round one because the validation data changed.
- New adapter and evaluation results were verified. The mirror's second-round training script deleted itself after success. After the worker exited, GPU memory was 100 MiB used and 45,358 MiB free. No active training was interrupted or cleared mid-epoch.

## Same-image comparisons

| Evaluation set and metric | Round 1 adapter | Round 2 adapter |
| --- | ---: | ---: |
| New 11-image set: mean box IoU | 0.3765 | **0.5653** |
| New 11-image set: mean center error, percentage points | 6.58 | **4.61** |
| Old 30-image regression set: mean box IoU | 0.4709 | **0.5527** |
| Old 30-image regression set: mean center error, percentage points | 4.62 | **3.44** |

All 41 outputs remained parseable JSON. Mean IoU improved on 9/11 new images and 25/30 old images; 2 new and 5 old images worsened individually. Per-class IoU on the new set changed from tank 0.409 to 0.474, bunker1 0.330 to 0.645, and bunker2 0.391 to 0.576. The result is promising on synthetic grid images, but it is not an on-vehicle acceptance test.

## Artifact and status

- Mirror run: `/root/gpufree-data/fm9g4bv_train/runs/20260917T163358Z_round2_train_36701/`.
- Verified local backup: `model_transfer/20260917T163358Z_round2_train_36701/`.
- New adapter size: 84,527,104 bytes. SHA-256: `6132de990e7a1ca3e11c6e14f07384470e77873d8dee076d79a8d8d1c2d5e60b`.
- Private GitHub repository `https://github.com/xzj666467/fm9g4bv-rescue` was verified private and updated to commit `8567b78f92d8f13bc4d523afee8e88d48f2d0cff`. Its default `adapter/` now contains the round-two adapter. The round-one adapter remains in its original mirror directory, local backup, and Git commit `3de383ee6994d507894a2a09852d3ed150d7f712`.
- The round-two adapter is a candidate for deployment after compatibility checks in the target mirror and a real-input test. UAV/UGV application integration has not yet been changed.
