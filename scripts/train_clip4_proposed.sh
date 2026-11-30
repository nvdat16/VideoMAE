#!/usr/bin/env bash
# 4 clip x 16 frame, chỉ model proposed. Cùng cách dùng và biến môi trường với train_clip2_proposed.sh:
#
#   DATA_DIR=/path/to/Dataset GPU=0 scripts/train_clip4_proposed.sh all --num-workers 12
#   MODEL=both ... scripts/train_clip4_proposed.sh base     # baseline + proposed như notebook v8 gốc
#
# Work-dir: runs/diving48_v8_<backbone>_clip4_<MODEL>
NUM_CLIPS=4 exec "$(dirname "$0")/train_clip2_proposed.sh" "$@"
