#!/usr/bin/env bash
# Campaign UP-3 Pillar UP3-P10 — Static Compile-Only Verification for Patched W0-UP3-H4
# ZERO GPU / ZERO ANE / ZERO 40L execution (DEV-03)!
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${TMPDIR:-/tmp}/w0_up3_h4_verify"
mkdir -p "$OUT"
trap 'rm -rf "$OUT"' EXIT

echo "=== W0-UP3-H4 STATIC COMPILE VERIFICATION (ZERO GPU/ANE/40L EXECUTION) ==="
date -u +"UTC: %Y-%m-%dT%H:%M:%SZ"
echo "SDK: $(xcrun --sdk macosx --show-sdk-path)"
echo

echo "--- [1/4] w0_h4_slc_sweep.metal -> LLVM AIR (-std=metal4.1 -O3 -fmetal-math-mode=safe -Wall -Wextra -Werror) ---"
xcrun -sdk macosx metal -std=metal4.1 -O3 -fmetal-math-mode=safe -Wall -Wextra -Werror -S -emit-llvm \
  "$DIR/w0_h4_slc_sweep.metal" -o "$OUT/w0_h4_slc_sweep.ll"
echo "EXIT=0"
grep -n -E "define void @|simd_sum|wg\.barrier|addrspace\(3\)" "$OUT/w0_h4_slc_sweep.ll" | head -n 40
echo

echo "--- [2/4] w0_h4_dual_ane_fixed.mm (-Wall -Wextra -Werror -c) ---"
clang++ -target arm64-apple-macos27.2 -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Werror -c \
  "$DIR/w0_h4_dual_ane_fixed.mm" -o "$OUT/w0_h4_dual_ane_fixed.o"
echo "EXIT=0"
echo

echo "--- [3/4] w0_h4_uma_sync_clpc_fixed.mm (-Wall -Wextra -Werror -c) ---"
clang++ -target arm64-apple-macos27.2 -O3 -std=c++20 -fobjc-arc -Wall -Wextra -Werror -c \
  "$DIR/w0_h4_uma_sync_clpc_fixed.mm" -o "$OUT/w0_h4_uma_sync_clpc_fixed.o"
echo "EXIT=0"
echo

echo "--- [4/4] w0_h4_async_ssd_kv_engram_fixed.cpp (-Wall -Wextra -Werror -c) ---"
clang++ -target arm64-apple-macos27.2 -O3 -std=c++20 -Wall -Wextra -Werror -c \
  "$DIR/w0_h4_async_ssd_kv_engram_fixed.cpp" -o "$OUT/w0_h4_async_ssd_kv_engram_fixed.o"
echo "EXIT=0"
echo

echo "=== ALL 4/4 PATCHED W0-UP3-H4 SOURCES PASSED STRICT -Wall -Wextra -Werror STATIC COMPILE ==="
