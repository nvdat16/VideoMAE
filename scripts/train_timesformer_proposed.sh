#!/usr/bin/env bash
# Chạy tương đương Diving48_TimeSformer_Base_v8_clip2_OnlyProposed_local.ipynb với nhiều số clip:
# TimeSformer-Base (facebook/timesformer-base-finetuned-k400), 8 frame/clip, chỉ model proposed,
# effective batch 48. Các số clip chạy tuần tự trên cùng GPU, mỗi số clip một tiến trình + work-dir riêng.
#
#   scripts/train_timesformer_proposed.sh [số clip...] [--] [tham số thêm cho train.py]
#
#   DATA_DIR=/path/to/Dataset GPU=0 scripts/train_timesformer_proposed.sh                    # = 2 3 5
#   DATA_DIR=/path/to/Dataset GPU=0 scripts/train_timesformer_proposed.sh 3                  # chỉ 3 clip
#   DATA_DIR=/path/to/Dataset GPU=0 nohup scripts/train_timesformer_proposed.sh 2 3 5 --num-workers 12 \
#     > run_timesformer.log 2>&1 &
#
# Biến môi trường (DATA_DIR / HF_REPO, GPU, RUNS_DIR, VIDEOS_DIR, MODEL) giống train_clip2_proposed.sh.
# Work-dir: $RUNS_DIR/diving48_v8_timesformer_clip<N>_<MODEL>. Chạy lại cùng lệnh: số clip đã xong chỉ
# nạp best checkpoint để export lại, số clip dở dang train tiếp từ checkpoint gần nhất.
# Một số clip lỗi (ví dụ OOM) không chặn các số clip sau; cuối cùng in tổng kết và trả mã lỗi 1.
set -uo pipefail

clips=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --) shift; break ;;
    *) if [[ "$1" =~ ^[1-9][0-9]*$ ]]; then clips+=("$1"); shift; else break; fi ;;
  esac
done
if [[ ${#clips[@]} -eq 0 ]]; then clips=(2 3 5); fi

here="$(cd "$(dirname "$0")" && pwd)"
results=()
failed=0
for n in "${clips[@]}"; do
  echo "########## [$(date '+%F %T')] TimeSformer-Base, $n clip ##########"
  start=$SECONDS
  NUM_CLIPS="$n" "$here/train_clip2_proposed.sh" timesformer -- "$@"
  rc=$?
  if [[ $rc -eq 2 ]]; then exit 2; fi  # sai cách dùng / thiếu DATA_DIR: dừng luôn
  if [[ $rc -eq 0 ]]; then status=OK; else status="LỖI (mã $rc)"; failed=1; fi
  results+=("clip$n: $status, $(( (SECONDS - start) / 60 )) phút")
done

echo "########## Tổng kết TimeSformer-Base (${MODEL:-proposed}) ##########"
printf '  %s\n' "${results[@]}"
exit "$failed"
