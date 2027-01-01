#!/usr/bin/env bash
set -euo pipefail

# Installs skydive-linux (native skydive_wl daemon + Python venv + desktop launcher).
# Usage:
#   ./scripts/install-linux.sh [--dry-run] [--prefix DIR] [--voice] [--hyprland-bind]

DRY_RUN=0
INSTALL_VOICE=0
HYPRLAND_BIND=0
PREFIX="${XDG_DATA_HOME:-$HOME/.local/share}/skydive"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --voice) INSTALL_VOICE=1; shift ;;
    --hyprland-bind) HYPRLAND_BIND=1; shift ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,6p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

echo "Checking build/runtime tools..."
missing=()
for tool in gcc make pkg-config python3; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if [[ "${#missing[@]}" -gt 0 ]]; then
  echo "Missing required tools: ${missing[*]}" >&2
  echo "Debian/Ubuntu: sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols libwayland-bin libxkbcommon-dev libturbojpeg0-dev python3-venv" >&2
  echo "Arch:          sudo pacman -S gcc make pkgconf wayland wayland-protocols libxkbcommon libjpeg-turbo python" >&2
  exit 1
fi

opt_missing=()
for tool in sway wl-clipboard secret-tool ffmpeg tesseract; do
  command -v "$tool" >/dev/null 2>&1 || opt_missing+=("$tool")
done
if [[ "${#opt_missing[@]}" -gt 0 ]]; then
  echo "Optional tools not found (features degrade cleanly): ${opt_missing[*]}"
fi

echo "Building native/skydive_wl..."
run make -C "$REPO_ROOT/native" -j4 all

echo "Setting up Python venv at $PREFIX/venv..."
run mkdir -p "$PREFIX" "$BIN_DIR" "$APP_DIR"
run python3 -m venv --system-site-packages "$PREFIX/venv"

extras="all"
if [[ "$INSTALL_VOICE" -eq 1 ]]; then
  extras="all,voice"
fi
run "$PREFIX/venv/bin/pip" install --upgrade pip
run "$PREFIX/venv/bin/pip" install -e "$REPO_ROOT[$extras]"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] ln -sf $REPO_ROOT/native/skydive_wl $BIN_DIR/skydive_wl"
  echo "[dry-run] ln -sf $PREFIX/venv/bin/skydive $BIN_DIR/skydive"
  echo "[dry-run] write $APP_DIR/skydive.desktop"
else
  ln -sf "$REPO_ROOT/native/skydive_wl" "$BIN_DIR/skydive_wl"
  ln -sf "$PREFIX/venv/bin/skydive" "$BIN_DIR/skydive"
  cat > "$APP_DIR/skydive.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Skydive
Comment=Wayland desktop automation and live control bar
Exec=$BIN_DIR/skydive desktop
Terminal=false
Categories=Utility;Development;
EOF
fi

if [[ "$HYPRLAND_BIND" -eq 1 ]]; then
  run "$PREFIX/venv/bin/skydive" install-hypr-binds --apply
fi

echo "Running readiness check..."
if [[ "$DRY_RUN" -eq 0 ]]; then
  "$BIN_DIR/skydive" doctor --json || true
else
  echo "[dry-run] $BIN_DIR/skydive doctor --json"
fi
echo "Done. Make sure $BIN_DIR is on PATH."
