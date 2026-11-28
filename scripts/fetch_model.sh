#!/bin/sh
# Downloads the Intel noise-suppression-poconetlike-0001 IR (FP16, Apache-2.0, Open Model Zoo) into data/model/.
set -e
cd "$(dirname "$0")/.." && mkdir -p data/model
B=https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/noise-suppression-poconetlike-0001/FP16/noise-suppression-poconetlike-0001
for e in xml bin; do curl -fsS ${PROXY:+-x "$PROXY"} -o data/model/m.$e "$B.$e"; done
ls -la data/model
