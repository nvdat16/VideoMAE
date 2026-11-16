#!/usr/bin/env bash
# Chạy tương đương các notebook Diving48_VideoMAE_{Small,Base,Large}_v8_clip2_OnlyProposed*.ipynb:
# 2 clip x 16 frame, chỉ model proposed, effective batch 48.
#
#   scripts/train_clip2_proposed.sh <backbone...> [-- ] [tham số thêm cho train.py]
#
#   scripts/train_clip2_proposed.sh base                    # một backbone
#   scripts/train_clip2_proposed.sh base small large        # lần lượt base -> small -> large
#   scripts/train_clip2_proposed.sh all --num-workers 8     # = base small large
#
# Các backbone chạy tuần tự trên cùng GPU, mỗi backbone một tiến trình riêng (giải phóng hết GPU
# trước khi nạp model sau). Một backbone lỗi (ví dụ OOM) thì vẫn chạy tiếp các backbone còn lại,
# cuối cùng in tổng kết và trả mã lỗi 1. Chạy lại cùng lệnh: backbone đã xong chỉ nạp best checkpoint
# để export lại, backbone dở dang thì train tiếp từ checkpoint gần nhất.
# Tham số thêm áp dụng cho mọi backbone; không truyền --batch-size thì batch tự chọn theo từng backbone.
#
# Nguồn dữ liệu (chọn một):
#   DATA_DIR=/path/to/Dataset   thư mục chứa 3 file JSON + Diving48_rgb.tar.gz
#   HF_REPO=user/dataset        dataset repo Hugging Face; repo private: export HF_TOKEN=hf_...
#                               (HF_SUBFOLDER=thu_muc nếu các file nằm trong thư mục con)
# Tuỳ chọn:
#   GPU=0          GPU dùng cho lần chạy này (CUDA_VISIBLE_DEVICES)
#   RUNS_DIR=./runs
#   VIDEOS_DIR=... video đã giải nén sẵn; mặc định giải nén một lần vào $RUNS_DIR/diving48_data
#                  và dùng chung cho mọi backbone.
set -euo pipefail

usage="Cách dùng: $0 <small|base|large|all>... [tham số train.py...]"
backbones=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    small|base|large) backbones+=("$1"); shift ;;
    all) backbones+=(base small large); shift ;;
    --) shift; break ;;
    *) break ;;
  esac
done
if [[ ${#backbones[@]} -eq 0 ]]; then echo "$usage" >&2; exit 2; fi

cd "$(dirname "$0")/.."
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

results=()
failed=0
for backbone in "${backbones[@]}"; do
  work="$runs/diving48_v8_${backbone}_clip2_proposed"
  mkdir -p "$work"
  echo "===== [$(date '+%F %T')] $backbone — log: $work/train.log ====="
  start=$SECONDS
  if CUDA_VISIBLE_DEVICES="${GPU:-0}" python -u train.py "${data_args[@]}" --videos-dir "$VIDEOS_DIR" \
       --work-dir "$work" --backbone "$backbone" --num-clips 2 --model proposed "$@" \
       2>&1 | tee -a "$work/train.log"; then
    status=OK
  else
    status="LỖI (xem $work/train.log)"
    failed=1
  fi
  results+=("$backbone: $status, $(( (SECONDS - start) / 60 )) phút")
done

echo "===== Tổng kết ====="
printf '  %s\n' "${results[@]}"
for backbone in "${backbones[@]}"; do
  csv="$runs/diving48_v8_${backbone}_clip2_proposed/final_outputs/model_comparison.csv"
  if [[ -f "$csv" ]]; then echo "--- $backbone"; cat "$csv"; fi
done
exit "$failed"
