#!/bin/sh
# Downloads the Silero VAD model (MIT, https://github.com/snakers4/silero-vad) used by nsfilter --vad into models/.
set -e
cd "$(dirname "$0")/.." && mkdir -p models
curl -fsS ${PROXY:+-x "$PROXY"} -o models/silero_vad.onnx https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx
ls -la models/silero_vad.onnx
