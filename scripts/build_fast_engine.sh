#!/usr/bin/env bash
# Does not overwrite the user's installed OpenRCT2 app or pyrct2 configuration.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
WORK="$ROOT/.fast-engine-v080"
SRC="$WORK/OpenRCT2"
BUILD="$WORK/build"
PREFIX="$WORK/install"
mkdir -p "$WORK"
if [[ -d "$ROOT/.git" ]]; then
  mkdir -p "$ROOT/.git/info"
  grep -qxF '/.fast-engine-v080/' "$ROOT/.git/info/exclude" 2>/dev/null || printf '\n/.fast-engine-v080/\n' >> "$ROOT/.git/info/exclude"
fi
if [[ "$(uname -s)" == Darwin ]]; then xcode-select -p >/dev/null || { echo "Install Xcode Command Line Tools: xcode-select --install"; exit 1; }; fi
command -v cmake >/dev/null || { echo 'Install CMake and OpenRCT2 build dependencies (see docs/STRATEGIC_V080.md).'; exit 1; }
if [[ ! -d "$SRC/.git" ]]; then
  git clone --depth 1 --branch v0.5.6 --recurse-submodules https://github.com/OpenRCT2/OpenRCT2.git "$SRC"
fi
[[ "$(git -C "$SRC" describe --tags --exact-match HEAD)" == v0.5.6 ]] || { echo 'Expected pinned v0.5.6 source'; exit 1; }
"${PYTHON:-.venv/bin/python}" scripts/patch_fast_engine.py "$SRC"
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" -DENABLE_SCRIPTING=ON -DWITH_TESTS=OFF ${CMAKE_EXTRA_ARGS:-}
# Limit compile parallelism on a memory-constrained MacBook Air.
cmake --build "$BUILD" --config Release --parallel "${BUILD_JOBS:-3}"
cmake --install "$BUILD" --config Release
BIN=""
for candidate in "$PREFIX/bin/openrct2" "$BUILD/openrct2" "$PREFIX/OpenRCT2.app/Contents/MacOS/OpenRCT2" "$PREFIX/OpenRCT2.app/Contents/MacOS/openrct2" "$BUILD/OpenRCT2.app/Contents/MacOS/OpenRCT2" "$BUILD/openrct2.app/Contents/MacOS/openrct2"; do
  if [[ -x "$candidate" ]]; then BIN="$candidate"; break; fi
done
if [[ -z "$BIN" ]]; then
  while IFS= read -r candidate; do
    if [[ -x "$candidate" ]]; then BIN="$candidate"; break; fi
  done < <(find "$PREFIX" "$BUILD" -type f \( -name openrct2 -o -name OpenRCT2 \) 2>/dev/null)
fi
if [[ -z "$BIN" ]]; then echo 'Native build finished but executable location is unknown. Locate the executable and set OPENRCT2_RL_FAST_BINARY.'; exit 1; fi
# Use installed native data; no RCT2 proprietary data is downloaded.
DATA=""
for candidate in "$PREFIX/share/openrct2" "$BUILD/data" "$SRC/data"; do
  if [[ -d "$candidate" ]]; then DATA="$candidate"; break; fi
done
if [[ -n "$DATA" && ! -e "$BUILD/data" ]]; then ln -s "$DATA" "$BUILD/data"; fi
printf '#!/usr/bin/env bash\ncd %q\nexec %q "$@"\n' "$BUILD" "$BIN" > "$WORK/openrct2-fast"
chmod +x "$WORK/openrct2-fast"
"$WORK/openrct2-fast" --version
printf "1000\n" > "$WORK/target-tps"
printf '\nLocal fast engine wrapper: %s\n' "$WORK/openrct2-fast"
