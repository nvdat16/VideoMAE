#!/usr/bin/env bash
# Tải checkpoint từ Modal Volume về máy này (ví dụ server GB10) để train tiếp bằng scripts/train_clip2_proposed.sh.
#
#   # ViViT chạy trên Modal với --model baseline,proposed -> gộp vào runs/diving48_v8_vivit_clip4_both
#   scripts/modal_pull.sh diving48_v8_vivit_clip4_baseline diving48_v8_vivit_clip4_proposed
#   DATA_DIR=/home/hieutb/NVDat/Dataset GPU=0 scripts/train_vivit.sh        # MODEL=both, tự resume
#
#   # Chỉ proposed -> runs/diving48_v8_vivit_clip4_proposed
#   MODEL=proposed scripts/modal_pull.sh diving48_v8_vivit_clip4_proposed
#   DATA_DIR=... GPU=0 MODEL=proposed scripts/train_vivit.sh
#
# Đối số: tên work-dir trên volume (xem: modal volume ls diving48 /runs).
# Env: MODEL (both) quyết định work-dir đích $RUNS_DIR/<backbone>_clip<N>_$MODEL, giống script train;
#      RUNS_DIR (./runs), VOLUME (diving48), MODAL_PROFILE (tài khoản Modal chứa volume), FORCE=1 (ghi đè).
# Không tải training_config.json (chứa đường dẫn video trên Modal); máy này tự tạo lại khi train.
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $# -ge 1 ]] || { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
command -v modal >/dev/null || { echo "Cài Modal CLI: pip install -U modal && modal token new" >&2; exit 2; }

volume="${VOLUME:-diving48}"
runs="${RUNS_DIR:-./runs}"
model="${MODEL:-both}"
prefix=""
for name in "$@"; do
  p="${name%_*}"  # bỏ hậu tố _baseline/_proposed/_both
  [[ -z "$prefix" || "$prefix" == "$p" ]] || { echo "Các work-dir phải cùng backbone/số clip: $prefix vs $p" >&2; exit 2; }
  prefix="$p"
done
dest="$runs/${prefix}_$model"
mkdir -p "$dest/checkpoints"
dest="$(cd "$dest" && pwd)"
echo "Modal profile: $(modal profile current) | volume $volume -> $dest"

# same_sizes <thư mục trên volume> <thư mục local>: mọi file của checkpoint-* có cùng kích thước hai bên.
same_sizes() {
  local ckpt bad=0
  for ckpt in "$2"/checkpoint-*; do
    [[ -d "$ckpt" ]] || continue
    modal volume ls --json "$volume" "$1/$(basename "$ckpt")" | python3 -c '
import json, os, sys
local = sys.argv[1]
for e in json.load(sys.stdin):
    e = {k.lower(): v for k, v in e.items()}
    if e.get("type") == "dir":
        continue
    path = os.path.join(local, os.path.basename(e["filename"]))
    size = os.path.getsize(path) if os.path.exists(path) else -1
    want = e["size"]
    if size != want:
        sys.exit(f"Lệch kích thước {path}: local {size}, volume {want}")' "$ckpt" || bad=1
  done
  return $bad
}

for name in "$@"; do
  remote="/runs/$name/checkpoints"
  run_names=$(modal volume ls --json "$volume" "$remote" | python3 -c '
import json, os, sys
for e in json.load(sys.stdin):
    e = {k.lower(): v for k, v in e.items()}  # key viết hoa hay thường tuỳ phiên bản Modal CLI
    if e.get("type") == "dir":
        print(os.path.basename(e["filename"].rstrip("/")))')
  [[ -n "$run_names" ]] || { echo "Không có checkpoint nào trong $volume:$remote" >&2; exit 1; }
  for run in $run_names; do
    target="$dest/checkpoints/$run"
    if compgen -G "$target/checkpoint-*" >/dev/null && [[ "${FORCE:-0}" != 1 ]]; then
      echo "Bỏ qua $run: $target đã có checkpoint (FORCE=1 để ghi đè)"
      continue
    fi
    tmp="$dest/.pull_tmp"
    ok=0
    for attempt in 1 2 3; do  # tải lại nếu file nào lệch kích thước so với volume (mạng đứt giữa chừng)
      rm -rf "$tmp" && mkdir -p "$tmp"
      echo "Tải $volume:$remote/$run (lần $attempt) ..."
      modal volume get "$volume" "$remote/$run" "$tmp/" || continue
      # Tuỳ phiên bản CLI, thư mục được đặt ở $tmp/$run hoặc nội dung nằm thẳng trong $tmp.
      src="$tmp/$run"; [[ -d "$src" ]] || src="$tmp"
      if same_sizes "$remote/$run" "$src"; then ok=1; break; fi
    done
    [[ $ok == 1 ]] || { echo "Tải $run lỗi 3 lần, file vẫn lệch kích thước so với volume" >&2; exit 1; }
    rm -rf "$target" && mv "$src" "$target" && rm -rf "$tmp"
  done
done

# best_model_checkpoint đang trỏ tới đường dẫn trên Modal: đổi sang đường dẫn máy này.
python3 - "$dest/checkpoints" <<'EOF'
import glob, json, os, sys, zipfile
root = sys.argv[1]
bad = False

def zip_ok(path):  # torch.save ghi zip; kiểm tra CRC từng phần (file cắt cụt / hỏng -> False)
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False

need = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth")
for run in sorted(glob.glob(os.path.join(root, "*"))):
    for state_file in sorted(glob.glob(os.path.join(run, "checkpoint-*", "trainer_state.json"))):
        state = json.load(open(state_file))
        best = state.get("best_model_checkpoint")
        if best:
            state["best_model_checkpoint"] = os.path.join(run, os.path.basename(best.rstrip("/")))
            json.dump(state, open(state_file, "w"), indent=2)
    for ckpt in sorted(glob.glob(os.path.join(run, "checkpoint-*"))):
        missing = [f for f in need if not os.path.exists(os.path.join(ckpt, f))]
        has_w = any(os.path.exists(os.path.join(ckpt, w)) for w in ("model.safetensors", "pytorch_model.bin"))
        broken = [f for f in sorted(os.listdir(ckpt)) if f.endswith((".pt", ".pth", ".bin")) and not zip_ok(os.path.join(ckpt, f))]
        status = "THIẾU " + str(missing) if missing or not has_w else "HỎNG " + str(broken) if broken else "OK"
        bad |= status != "OK"
        print(f"{os.path.relpath(ckpt, root)}: {status}")
    done = os.path.join(run, "TRAINING_DONE.json")
    print(f"{os.path.basename(run)}: {'đã train xong' if os.path.exists(done) else 'sẽ train tiếp'}")
if bad:
    sys.exit("Có checkpoint hỏng / thiếu: tải lại với FORCE=1. Train vẫn chạy được, sẽ lùi về checkpoint tốt gần nhất.")
EOF
echo "Xong. Train tiếp: DATA_DIR=... GPU=0 MODEL=$model scripts/train_clip2_proposed.sh <backbone>"
