#!/usr/bin/env bash
# ViViT-Base (notebook Diving48_ViViT_Base_v8) trên Modal H100: 4 clip x 32 frame, baseline + proposed.
#
#   scripts/modal_train_vivit.sh                         # baseline và proposed song song, mỗi model 1 H100
#   MODEL=both scripts/modal_train_vivit.sh              # baseline -> proposed nối tiếp trên 1 H100 (như notebook)
#   MODEL=proposed CLIPS=2,4 scripts/modal_train_vivit.sh
#   MODAL_PROFILE=acc2 scripts/modal_train_vivit.sh      # chạy bằng tài khoản Modal khác
#   scripts/modal_train_vivit.sh --args "--num-workers 8"   # tham số thêm truyền cho modal_train.py
#
# Biến môi trường: CLIPS (mặc định 4), MODEL (baseline,proposed), HF_REPO (DatNguyen05/diving48), GPU (H100).
# Mỗi epoch ViViT 4 clip ước tính 35-50 phút trên H100; một container tối đa 24 giờ. Nếu job dừng giữa chừng,
# chạy lại đúng lệnh: train tiếp từ checkpoint epoch gần nhất trên volume.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v modal >/dev/null; then
  echo "Không thấy lệnh modal: uv tool install modal (hoặc pip install -U modal)" >&2
  exit 2
fi

clips="${CLIPS:-4}"
model="${MODEL:-baseline,proposed}"
hf_repo="${HF_REPO:-DatNguyen05/diving48}"
gpu="${GPU:-H100}"

echo "Modal profile: $(modal profile current)  |  ViViT clips=$clips model=$model gpu=$gpu"
# Giữ Mac thức tới khi các job train đã khởi động (bước prepare chạy trước); sau đó tắt máy cũng được.
caffeinate_cmd=()
command -v caffeinate >/dev/null && caffeinate_cmd=(caffeinate -i)
exec ${caffeinate_cmd[@]+"${caffeinate_cmd[@]}"} modal run --detach modal_train.py \
  --backbone vivit --clips "$clips" --model "$model" --hf-repo "$hf_repo" --gpu "$gpu" "$@"
