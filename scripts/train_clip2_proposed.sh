#!/usr/bin/env bash
# Chạy tương đương các notebook Diving48_VideoMAE_{Small,Base,Large}_v8_clip2_OnlyProposed*.ipynb:
# 16 frame/clip, effective batch 48. Mặc định 2 clip, chỉ model proposed.
# Backbone timesformer (TimeSformer-Base, 8 frame/clip): xem scripts/train_timesformer_proposed.sh.
# Backbone vivit (ViViT-Base, 32 frame/clip): xem scripts/train_vivit.sh.
#
#   scripts/train_clip2_proposed.sh <backbone...> [-- ] [tham số thêm cho train.py]
#
#   scripts/train_clip2_proposed.sh base                    # một backbone
#   scripts/train_clip2_proposed.sh base small large        # lần lượt base -> small -> large
#   scripts/train_clip2_proposed.sh all --num-workers 12    # = base small large
#   NUM_CLIPS=4 scripts/train_clip2_proposed.sh all         # 4 clip (= scripts/train_clip4_proposed.sh all)
#
# Các backbone chạy tuần tự trên cùng GPU, mỗi backbone một tiến trình riêng (giải phóng hết GPU
# trước khi nạp model sau). Một backbone lỗi (ví dụ OOM) thì vẫn chạy tiếp các backbone còn lại,
# cuối cùng in tổng kết và trả mã lỗi 1. Chạy lại cùng lệnh: backbone đã xong chỉ nạp best checkpoint
# để export lại, backbone dở dang thì train tiếp từ checkpoint gần nhất. Backbone đang được một
# tiến trình khác train (cùng work-dir) sẽ bị bỏ qua để không ghi chồng checkpoint.
# Tham số thêm áp dụng cho mọi backbone; không truyền --batch-size thì batch tự chọn theo từng backbone.
#
# Nguồn dữ liệu (chọn một):
#   DATA_DIR=/path/to/Dataset   thư mục chứa 3 file JSON + Diving48_rgb.tar.gz
#   HF_REPO=user/dataset        dataset repo Hugging Face; repo private: export HF_TOKEN=hf_...
#                               (HF_SUBFOLDER=thu_muc nếu các file nằm trong thư mục con)
# Tuỳ chọn:
#   NUM_CLIPS=2    số clip mỗi video
#   MODEL=proposed proposed | baseline | both (both = baseline + proposed như notebook v8 gốc)
#   GPU=0          GPU dùng cho lần chạy này (CUDA_VISIBLE_DEVICES)
#   RUNS_DIR=./runs
#   VIDEOS_DIR=... video đã giải nén sẵn; mặc định giải nén một lần vào $RUNS_DIR/diving48_data
#                  và dùng chung cho mọi backbone, mọi số clip.
# Work-dir: $RUNS_DIR/diving48_v8_<backbone>_clip<NUM_CLIPS>_<MODEL>
set -euo pipefail

usage="Cách dùng: $0 <small|base|large|timesformer|vivit|all>... [tham số train.py...]"
backbones=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    small|base|large|timesformer|vivit) backbones+=("$1"); shift ;;
    all) backbones+=(base small large); shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done
if [[ ${#backbones[@]} -eq 0 ]]; then echo "$usage" >&2; exit 2; fi

num_clips="${NUM_CLIPS:-2}"
model="${MODEL:-proposed}"
if ! [[ "$num_clips" =~ ^[1-9][0-9]*$ ]]; then echo "NUM_CLIPS phải là số nguyên dương" >&2; exit 2; fi
case "$model" in proposed|baseline|both) ;; *) echo "MODEL phải là proposed, baseline hoặc both" >&2; exit 2 ;; esac

cd "$(dirname "$0")/.."

# Kiểm tra thư viện trước để không mất công giải nén rồi lỗi ở mọi backbone.
if ! python -c "import torch, transformers, accelerate, av, pandas, sklearn, matplotlib, safetensors" 2>/dev/null; then
  echo "Thiếu thư viện trong $(command -v python). Kích hoạt venv (source .venv/bin/activate)" \
       "rồi cài torch + requirements.txt theo README mục 1. Chi tiết:" >&2
  python -c "import torch, transformers, accelerate, av, pandas, sklearn, matplotlib, safetensors" || true
  exit 1
fi

runs="${RUNS_DIR:-./runs}"
shared="$runs/diving48_data"

if [[ -n "${HF_REPO:-}" ]]; then
  # Repo cần có Diving48_rgb.tar.gz; video dạng thư mục thì gọi train.py --hf-videos trực tiếp.
  source_args=(--hf-repo "$HF_REPO" --hf-subfolder "${HF_SUBFOLDER:-}")
  data_args=(--data-dir "$shared/hf_download/${HF_SUBFOLDER:-}")
elif [[ -n "${DATA_DIR:-}" ]]; then
  source_args=(--data-dir "$DATA_DIR")
  data_args=(--data-dir "$DATA_DIR")
else
  echo "Đặt DATA_DIR=/path/to/Dataset hoặc HF_REPO=user/dataset" >&2
  exit 2
fi

mkdir -p "$shared"

if [[ -z "${VIDEOS_DIR:-}" ]]; then
  # Tải / giải nén một lần; flock tránh hai lần chạy song song cùng giải nén.
  lock=()
  if command -v flock >/dev/null 2>&1; then lock=(flock "$shared/.prepare.lock"); fi
  ${lock[@]+"${lock[@]}"} python -u train.py "${source_args[@]}" --work-dir "$shared" --prepare-only
  VIDEOS_DIR="$shared/videos"
fi

echo "Cấu hình: ${backbones[*]} | $num_clips clip (16 frame VideoMAE, 8 frame TimeSformer, 32 frame ViViT) | model $model | GPU ${GPU:-0}"
results=()
failed=0
for backbone in "${backbones[@]}"; do
  work="$runs/diving48_v8_${backbone}_clip${num_clips}_${model}"
  mkdir -p "$work"
  if pgrep -f -- "train.py .*--work-dir $work " >/dev/null; then
    echo "===== $backbone: đang có tiến trình khác train $work — bỏ qua ====="
    results+=("$backbone: BỎ QUA (đang chạy ở tiến trình khác)")
    failed=1
    continue
  fi
  echo "===== [$(date '+%F %T')] $backbone — log: $work/train.log ====="
  start=$SECONDS
  if CUDA_VISIBLE_DEVICES="${GPU:-0}" python -u train.py "${data_args[@]}" --videos-dir "$VIDEOS_DIR" \
       --work-dir "$work" --backbone "$backbone" --num-clips "$num_clips" --model "$model" "$@" \
       2>&1 | tee -a "$work/train.log"; then
    status=OK
  else
    status="LỖI (xem $work/train.log)"
    failed=1
  fi
  results+=("$backbone: $status, $(( (SECONDS - start) / 60 )) phút")
done

echo "===== Tổng kết ($num_clips clip, $model) ====="
printf '  %s\n' "${results[@]}"
for backbone in "${backbones[@]}"; do
  csv="$runs/diving48_v8_${backbone}_clip${num_clips}_${model}/final_outputs/model_comparison.csv"
  if [[ -f "$csv" ]]; then echo "--- $backbone"; cat "$csv"; fi
done
exit "$failed"
