#!/usr/bin/env bash
# Rehearse the source archive and wheel install from a supported Wayland session.
# Exports a clean git archive into /tmp/sky-clean-*, verifies zero pre-generated Wayland
# headers/binaries/.pyc exist, builds native/seatbox_wl (-Werror), builds & installs a
# PEP 517 wheel in an isolated /tmp/sky-venv-*, verifies outside-repo import/CLI/doctor,
# runs display-free unit tests + a private headless-Sway integration smoke test, and
# runs the negative missing-binary doctor check (exits 1, no fallback to host checkout).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USE_HEAD_ONLY=0
NEG_LOG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --head-only) USE_HEAD_ONLY=1; shift ;;
    --neg-log) NEG_LOG="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

CLEAN_DIR="$(mktemp -d /tmp/sky-clean-XXXXXX)"
VENV_DIR="$(mktemp -d /tmp/sky-venv-XXXXXX)"
WHEEL_DIR="$(mktemp -d /tmp/sky-wheel-XXXXXX)"
TMP_INDEX_DIR="$(mktemp -d /tmp/sky-index-XXXXXX)"
TMP_IDX="$TMP_INDEX_DIR/index"

cleanup() {
  rm -rf -- "${CLEAN_DIR:?}" "${VENV_DIR:?}" "${WHEEL_DIR:?}" "${TMP_INDEX_DIR:?}"
}
trap cleanup EXIT

echo "=== [1/6] Exporting clean git archive into $CLEAN_DIR ==="
if [[ "$USE_HEAD_ONLY" -eq 1 ]] || [[ -z "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
  ARCHIVE_REF="HEAD"
  echo "Using clean git HEAD: $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
else
  # Build a temporary git tree object of the current non-ignored working tree without touching .git/index
  GIT_INDEX_FILE="$TMP_IDX" git -C "$REPO_ROOT" read-tree HEAD
  GIT_INDEX_FILE="$TMP_IDX" git -C "$REPO_ROOT" add -A
  ARCHIVE_REF="$(GIT_INDEX_FILE="$TMP_IDX" git -C "$REPO_ROOT" write-tree)"
  echo "Using working-tree git archive snapshot: ${ARCHIVE_REF:0:12}"
fi

git -C "$REPO_ROOT" archive "$ARCHIVE_REF" | tar -x -C "$CLEAN_DIR"

echo "=== [2/6] Verifying archive contains zero pre-generated native/gen, seatbox_wl, or .pyc ==="
[[ ! -e "$CLEAN_DIR/native/gen" ]] || { echo "FAIL: native/gen present in archive!" >&2; exit 1; }
[[ ! -e "$CLEAN_DIR/native/seatbox_wl" ]] || { echo "FAIL: native/seatbox_wl present in archive!" >&2; exit 1; }
[[ ! -e "$CLEAN_DIR/native/seatbox_wl_asan" ]] || { echo "FAIL: native/seatbox_wl_asan present in archive!" >&2; exit 1; }
PYC_COUNT="$(find "$CLEAN_DIR" -name '*.pyc' | wc -l)"
[[ "$PYC_COUNT" -eq 0 ]] || { echo "FAIL: found $PYC_COUNT .pyc files in archive!" >&2; exit 1; }
echo "Clean archive verified: 0 pre-generated headers, 0 binaries, 0 .pyc files."

echo "=== [3/6] Building native/seatbox_wl (-O3 -Wall -Wextra -Werror) from clean archive ==="
make -C "$CLEAN_DIR/native" -j4 all
[[ -x "$CLEAN_DIR/native/seatbox_wl" ]] || { echo "FAIL: native/seatbox_wl missing after build!" >&2; exit 1; }

echo "=== [4/6] Building PEP 517 wheel and installing into isolated venv $VENV_DIR ==="
(
  cd "$CLEAN_DIR"
  python3 -c "from setuptools import build_meta; import sys; print(build_meta.build_wheel(sys.argv[1]))" "$WHEEL_DIR"
)
WHEEL_FILE="$(ls "$WHEEL_DIR"/seatbox_linux-*.whl | head -n1)"
[[ -f "$WHEEL_FILE" ]] || { echo "FAIL: wheel not created!" >&2; exit 1; }
echo "Built wheel: $(basename "$WHEEL_FILE")"

if command -v uv >/dev/null 2>&1; then
  uv venv --system-site-packages --python "$(command -v python3)" "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" --no-deps --no-build-isolation "$WHEEL_FILE"
else
  python3 -m venv --system-site-packages "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --no-deps --no-build-isolation "$WHEEL_FILE"
fi

echo "=== [5/6] Outside-repo verification from /tmp (zero PYTHONPATH) ==="
IMP_PATH="$(cd /tmp && env -u PYTHONPATH "$VENV_DIR/bin/python" -c 'import seatbox, pathlib; print(pathlib.Path(seatbox.__file__).resolve())')"
echo "Imported seatbox from: $IMP_PATH"
[[ "$IMP_PATH" == "$VENV_DIR"* ]] || { echo "FAIL: imported seatbox from outside isolated venv: $IMP_PATH" >&2; exit 1; }

(cd /tmp && env -u PYTHONPATH "$VENV_DIR/bin/seatbox" --help >/dev/null)
DOC_JSON="$(cd /tmp && env -u PYTHONPATH SEATBOX_WL_BIN="$CLEAN_DIR/native/seatbox_wl" "$VENV_DIR/bin/seatbox" doctor --json)"
echo "$DOC_JSON" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['ok'] is True, d; assert d['binary']['path'].startswith('$CLEAN_DIR'), d; print('doctor --json OK: mode=' + d['mode'] + ' binary=' + d['binary']['path'])"

echo "=== [5b/6] Negative missing-binary doctor check (must exit 1, zero host fallback) ==="
set +e
NEG_OUT="$(cd /tmp && env -u PYTHONPATH SEATBOX_WL_BIN=/tmp/does-not-exist WAYLAND_DISPLAY='' "$VENV_DIR/bin/seatbox" doctor --json 2>&1)"
NEG_RC=$?
set -e
echo "Negative check rc=$NEG_RC"
if [[ -n "$NEG_LOG" ]]; then
  mkdir -p "$(dirname "$NEG_LOG")"
  printf "rc=%d\n%s\n" "$NEG_RC" "$NEG_OUT" > "$NEG_LOG"
fi
[[ "$NEG_RC" -eq 1 ]] || { echo "FAIL: expected rc=1 for missing SEATBOX_WL_BIN, got $NEG_RC ($NEG_OUT)" >&2; exit 1; }
echo "$NEG_OUT" | python3 -c "import json,sys; d=json.load(sys.stdin); assert d['ok'] is False and d['mode']=='unavailable' and d.get('error')=='binary_missing', d; print('Negative doctor check PASSED: mode=unavailable error=binary_missing')"

echo "=== [6/6] Running display-free unit tests & private headless-Sway smoke from clean archive ==="
(
  cd "$CLEAN_DIR"
  env -u PYTHONPATH SEATBOX_WL_BIN="$CLEAN_DIR/native/seatbox_wl" \
    "$VENV_DIR/bin/python" -m pytest -q -m "not integration" \
    tests/test_doctor_v2.py tests/test_contract_v3.py tests/test_upgrade_migration.py tests/test_security_v2.py
  env -u PYTHONPATH SEATBOX_WL_BIN="$CLEAN_DIR/native/seatbox_wl" \
    "$VENV_DIR/bin/python" -m pytest -q -m integration tests/test_seat_manager.py
)

echo "=== CLEAN-ARCHIVE INSTALLATION REHEARSAL PASSED ==="
