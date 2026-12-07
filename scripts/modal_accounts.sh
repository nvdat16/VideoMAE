#!/usr/bin/env bash
# Quản lý tài khoản (profile) Modal trong ~/.modal.toml.
#
#   scripts/modal_accounts.sh list                 # liệt kê, dấu • là tài khoản đang dùng
#   scripts/modal_accounts.sh current              # tài khoản đang dùng
#   scripts/modal_accounts.sh add <tên>            # thêm tài khoản (đăng nhập qua trình duyệt)
#   scripts/modal_accounts.sh use <tên>            # chuyển sang tài khoản
#   scripts/modal_accounts.sh rename <cũ> <mới>    # đổi tên profile
#   scripts/modal_accounts.sh remove <tên>         # xoá profile khỏi máy
#
# File cấu hình được sao lưu thành ~/.modal.toml.bak trước mỗi lần sửa.
# Xoá profile chỉ xoá token trên máy này; muốn thu hồi hẳn token thì vào modal.com → Settings → API Tokens.
set -euo pipefail

CONFIG="${MODAL_CONFIG_PATH:-$HOME/.modal.toml}"
if ! command -v modal >/dev/null && [[ -x "$HOME/.local/bin/modal" ]]; then
  PATH="$HOME/.local/bin:$PATH"  # uv tool install modal
fi

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

# Sửa các section [tên] của file TOML bằng Python chuẩn (không cần thư viện ngoài).
edit_config() {  # edit_config rename|remove <tên> [tên mới]
  cp "$CONFIG" "$CONFIG.bak"
  python3 - "$CONFIG" "$@" <<'EOF'
import re, sys
path, action, name = sys.argv[1:4]
new = sys.argv[4] if len(sys.argv) > 4 else None
sections, order = {}, []
current = None
for line in open(path).read().splitlines():
    m = re.fullmatch(r"\s*\[(.+?)\]\s*", line)
    if m:
        current = m.group(1)
        order.append(current)
        sections[current] = []
    elif current is not None and line.strip():
        sections[current].append(line)
if name not in sections:
    sys.exit(f"Không có profile '{name}'. Có: {', '.join(order) or '(trống)'}")
was_active = any(re.fullmatch(r"\s*active\s*=\s*true\s*", l) for l in sections[name])
if action == "rename":
    if new in sections:
        sys.exit(f"Profile '{new}' đã tồn tại")
    order[order.index(name)] = new
    sections[new] = sections.pop(name)
    print(f"Đã đổi '{name}' -> '{new}'")
else:
    order.remove(name)
    del sections[name]
    print(f"Đã xoá profile '{name}'")
    if was_active and order:
        sections[order[0]] = [l for l in sections[order[0]] if not l.strip().startswith("active")] + ["active = true"]
        print(f"Profile đang dùng bị xoá; chuyển sang '{order[0]}'")
with open(path, "w") as f:
    f.write("\n\n".join("\n".join([f"[{s}]", *sections[s]]) for s in order) + ("\n" if order else ""))
EOF
}

cmd="${1:-list}"
case "$cmd" in
  list)    modal profile list ;;
  current) modal profile current ;;
  add)
    [[ $# -eq 2 ]] || usage
    echo "Trình duyệt sẽ mở: hãy đăng nhập modal.com bằng ĐÚNG tài khoản muốn thêm (dùng cửa sổ ẩn danh nếu cần)."
    modal token new --profile "$2"
    modal profile list ;;
  use)
    [[ $# -eq 2 ]] || usage
    modal profile activate "$2"
    modal profile list ;;
  rename)
    [[ $# -eq 3 ]] || usage
    edit_config rename "$2" "$3" ;;
  remove)
    [[ $# -eq 2 ]] || usage
    read -r -p "Xoá profile '$2' khỏi $CONFIG? [y/N] " ok
    [[ "$ok" == [yY] ]] || { echo "Huỷ."; exit 0; }
    edit_config remove "$2" ;;
  -h|--help|help) usage ;;
  *) usage ;;
esac
