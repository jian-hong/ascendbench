#!/usr/bin/env bash
# Record docs/images/quickstart.gif from a real cpu-stub CLI run.
# Requires asciinema (pip) and agg (https://github.com/asciinema/agg).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CAST="$ROOT/docs/images/quickstart.cast"
GIF="$ROOT/docs/images/quickstart.gif"
export PATH="$HOME/.local/bin:$PATH"
cd "$ROOT"
rm -rf /tmp/ascendbench-gif-out
# asciinema records the exact CLI used in the README quickstart.
asciinema rec --overwrite --quiet --idle-time-limit 1 \
  --command "python -m ascendbench run configs/qwen-tiny.yaml -o /tmp/ascendbench-gif-out" \
  "$CAST"
agg --font-size 16 --fps-cap 30 --speed 1.2 --theme github-dark \
  --last-frame-duration 4 "$CAST" "$GIF"
echo "Wrote $CAST and $GIF"
