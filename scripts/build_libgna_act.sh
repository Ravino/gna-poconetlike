#!/bin/sh
# Builds a copy of the gna35 libgna with patches/libgna-cnn2d-activation-segments.patch applied into build/libgna-act/
# (gna35 itself is not modified). Use: LD_LIBRARY_PATH=build/libgna-act  for fused bias+activation tests.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd); SRC=${GNA35:-$ROOT/../gna35}/libgna; OUT=$ROOT/build/libgna-act-src
rm -rf "$OUT" && mkdir -p "$OUT" && cp -r "$SRC/CMakeLists.txt" "$SRC/src" "$SRC/build" "$SRC/LICENSE" "$OUT/"
cd "$OUT" && patch -p2 -s < "$ROOT/patches/libgna-cnn2d-activation-segments.patch"
cmake -S . -B bld -DCMAKE_BUILD_TYPE=LNX_RELEASE -DGNA_BUILD_WITH_HW_MODULE_ENABLED=ON >/dev/null
cmake --build bld -j"$(nproc)" >/dev/null
mkdir -p "$ROOT/build/libgna-act" && cp -a bin/gna-lib/LNX-RELEASE/x64/libgna.so* "$ROOT/build/libgna-act/"
ls -la "$ROOT/build/libgna-act"
