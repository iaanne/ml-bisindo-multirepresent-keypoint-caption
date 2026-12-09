#!/usr/bin/env bash
# Run the full six-model benchmark: 3 distance folds x 3 seeds.
set -u
cd "$(dirname "$0")/.."

PY=.venv-fast/bin/python
CONFIG=configs/data.yaml
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

batch_size () {
  case "$1" in
    r3d_18) echo 4 ;;
    cnn_bilstm) echo 8 ;;
    video_swin) echo 1 ;;
    *) echo 16 ;;
  esac
}

epochs () {
  case "$1" in
    bilstm_ctc|stark|slgtformer) echo 60 ;;
    *) echo 30 ;;
  esac
}

learning_rate () {
  case "$1" in
    bilstm_ctc) echo 5e-3 ;;
    *) echo 1e-4 ;;
  esac
}

for model in bilstm_ctc stark slgtformer cnn_bilstm r3d_18 video_swin; do
  for fold in jauh dekat normal; do
    for seed in 42 123 777; do
      bs=$(batch_size "$model")
      ep=$(epochs "$model")
      lr=$(learning_rate "$model")
      echo "=== $model $fold seed=$seed epochs=$ep batch=$bs lr=$lr ==="
      "$PY" scripts/train.py --config "$CONFIG" --model "$model" \
        --fold "$fold" --seed "$seed" --epochs "$ep" \
        --batch-size "$bs" --lr "$lr" || exit 1
    done
  done
done

"$PY" scripts/aggregate.py --config "$CONFIG"
echo "BENCHMARK_SELESAI"
