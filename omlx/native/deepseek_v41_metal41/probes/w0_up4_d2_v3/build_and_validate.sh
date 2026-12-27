#!/usr/bin/env bash
# Compile-only verification script for W0-UP4-D2 v3 (DEV-03 compliant: ZERO GPU runs!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METAL_BIN="${METAL_BIN:-/Library/Developer/CommandLineTools/usr/bin/metal}"
if [[ ! -x "$METAL_BIN" ]]; then
    METAL_BIN="$(xcrun --find metal)"
fi

echo "[W0-UP4-D2-v3] Compiling Metal 4.1 shader (-std=metal4.1 -fmetal-math-mode=safe -Werror)..."
"$METAL_BIN" -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror \
    -c "$SCRIPT_DIR/w0_up4_d2_v3_probe.metal" \
    -o /tmp/w0_up4_d2_v3_probe.air

echo "[W0-UP4-D2-v3] Syntax-checking ObjC++ host probe (-std=c++20 -fobjc-arc -Werror)..."
clang++ -std=c++20 -O2 -fobjc-arc -Wall -Wextra -Werror -fsyntax-only \
    "$SCRIPT_DIR/w0_up4_d2_v3_probe.mm"

echo "[W0-UP4-D2-v3] COMPILE CHECK PASS (GPU execution reserved strictly for exclusive FIFO slot)."
