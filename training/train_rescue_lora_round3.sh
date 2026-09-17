#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/root/gpufree-data/fm9g4bv_train"
MODEL="/home/ubuntu/PX4PSP/demo/FM9G4B-V"
PYTHON="$ROOT/venv/bin/python"
TRAIN_JSON="${TRAIN_JSON:-$ROOT/data/rescue_v3/train.json}"
VAL_JSON="${VAL_JSON:-$ROOT/data/rescue_v3/val.json}"
PREVIOUS_ADAPTER="${PREVIOUS_ADAPTER:-$ROOT/runs/20260917T163358Z_round2_train_36701}"
MODE="${1:-status}"
export PYTHONUNBUFFERED=1
export HF_HOME="$ROOT/cache/huggingface"
export PIP_CACHE_DIR="$ROOT/cache/pip"

case "$MODE" in
  status)
    echo "Model: $MODEL"
    echo "Training environment: $PYTHON"
    echo "Training data: $TRAIN_JSON"
    echo "Validation data: $VAL_JSON"
    echo "Starting adapter: $PREVIOUS_ADAPTER"
    echo "Output directory: $ROOT/runs"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    df -h "$ROOT"
    "$PYTHON" -c 'import torch, transformers, peft; print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "BF16", torch.cuda.is_bf16_supported())'
    for file in "$TRAIN_JSON" "$VAL_JSON"; do
      if [[ -f "$file" ]]; then echo "Found $file"; else echo "Missing $file"; fi
    done
    exit 0
    ;;
  check|smoke|train) ;;
  *) echo "Usage: $0 {status|check|smoke|train}" >&2; exit 2 ;;
esac

"$PYTHON" "$ROOT/preflight.py" \
  --model "$MODEL" --train "$TRAIN_JSON" --val "$VAL_JSON" --workdir "$ROOT"
test -s "$PREVIOUS_ADAPTER/adapter_config.json"
test -s "$PREVIOUS_ADAPTER/adapter_model.safetensors"

if [[ "$MODE" == "check" ]]; then
  "$PYTHON" "$ROOT/code/finetune.py" --help >/dev/null
  echo "Training code imports OK. Ready to run smoke or train."
  exit 0
fi

RUN_DIR="$ROOT/runs/$(date -u +%Y%m%dT%H%M%SZ)_round3_${MODE}_$$"
mkdir -p "$RUN_DIR"
if [[ "$MODE" == "smoke" ]]; then
  STEPS=(--max_steps 3)
  SAVE=(--save_strategy no)
else
  STEPS=(--num_train_epochs "${EPOCHS:-1}")
  SAVE=(--save_strategy steps --save_steps "${SAVE_STEPS:-100}" --save_total_limit 2)
fi
echo "Starting $MODE; results: $RUN_DIR"

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=1 \
  "$ROOT/code/finetune.py" \
  --model_name_or_path "$MODEL" \
  --lora_weight_path "$PREVIOUS_ADAPTER" \
  --data_path "$TRAIN_JSON" --eval_data_path "$VAL_JSON" \
  --output_dir "$RUN_DIR" --logging_dir "$RUN_DIR/logs" \
  --remove_unused_columns false --label_names labels \
  --do_train true --do_eval true \
  --evaluation_strategy no --prediction_loss_only true \
  --bf16 true --bf16_full_eval true --fp16 false \
  --use_lora true --tune_vision false --tune_llm false --q_lora false \
  --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
  --lora_target_modules 'llm\..*layers\.\d+\.self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)' \
  --model_max_length 1024 --max_slice_nums 4 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 --gradient_checkpointing true \
  --learning_rate "${LEARNING_RATE:-2e-5}" --weight_decay 0.01 \
  --warmup_ratio 0.03 --lr_scheduler_type cosine \
  --logging_strategy steps --logging_steps 1 \
  --report_to none --save_safetensors true --seed 42 \
  "${STEPS[@]}" "${SAVE[@]}" 2>&1 | tee "$RUN_DIR/train.log"

if [[ ! -s "$RUN_DIR/adapter_config.json" || ! -s "$RUN_DIR/adapter_model.safetensors" || ! -s "$RUN_DIR/eval_results.json" ]]; then
  echo "Training finished, but adapter or evaluation result is missing in $RUN_DIR" >&2
  exit 1
fi
echo "Adapter and evaluation results verified: $RUN_DIR"
echo "GPU memory after training worker exit:"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true

if [[ "$MODE" == "train" ]]; then
  SCRIPT_PATH="$(realpath "$0")"
  if [[ "$SCRIPT_PATH" == "$ROOT/train_rescue_lora_round3.sh" ]]; then
    rm -- "$SCRIPT_PATH"
    echo "Removed completed training script: $SCRIPT_PATH"
  fi
fi
