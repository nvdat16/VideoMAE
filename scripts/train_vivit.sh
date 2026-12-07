#!/usr/bin/env bash
# Chạy tương đương Diving48_ViViT_Base_v8.ipynb: ViViT-Base (google/vivit-b-16x2-kinetics400),
# 32 frame/clip, mặc định 4 clip và train cả baseline (mean-pool) + proposed như notebook, effective batch 48.
# Nhiều số clip chạy tuần tự trên cùng GPU, mỗi số clip một tiến trình + work-dir riêng.
#
#   scripts/train_vivit.sh [số clip...] [--] [tham số thêm cho train.py]
#
#   DATA_DIR=/path/to/Dataset GPU=0 scripts/train_vivit.sh                       # = notebook: 4 clip, both
#   DATA_DIR=/path/to/Dataset GPU=0 scripts/train_vivit.sh 4 --num-workers 12
#   MODEL=proposed DATA_DIR=... GPU=0 scripts/train_vivit.sh 2 3 5               # chỉ proposed, 2/3/5 clip
#
# Biến môi trường (DATA_DIR / HF_REPO, GPU, RUNS_DIR, VIDEOS_DIR) giống train_clip2_proposed.sh;
# MODEL mặc định both. Work-dir: $RUNS_DIR/diving48_v8_vivit_clip<N>_<MODEL>. Chạy lại cùng lệnh: model đã
# xong chỉ nạp best checkpoint để export lại, model dở dang train tiếp từ checkpoint gần nhất.
set -uo pipefail

clips=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --) shift; break ;;
    *) if [[ "$1" =~ ^[1-9][0-9]*$ ]]; then clips+=("$1"); shift; else break; fi ;;
  esac
done
if [[ ${#clips[@]} -eq 0 ]]; then clips=(4); fi
export MODEL="${MODEL:-both}"

here="$(cd "$(dirname "$0")" && pwd)"
results=()
failed=0
for n in "${clips[@]}"; do
  echo "########## [$(date '+%F %T')] ViViT-Base, $n clip, $MODEL ##########"
  start=$SECONDS
  NUM_CLIPS="$n" "$here/train_clip2_proposed.sh" vivit -- "$@"
  rc=$?
  if [[ $rc -eq 2 ]]; then exit 2; fi  # sai cách dùng / thiếu DATA_DIR: dừng luôn
  if [[ $rc -eq 0 ]]; then status=OK; else status="LỖI (mã $rc)"; failed=1; fi
  results+=("clip$n: $status, $(( (SECONDS - start) / 60 )) phút")
done

echo "########## Tổng kết ViViT-Base ($MODEL) ##########"
printf '  %s\n' "${results[@]}"
exit "$failed"
