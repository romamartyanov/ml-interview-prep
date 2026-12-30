#!/bin/sh
# Headless screenshots of a running site (npx astro preview --port 4329).
# usage: preview/shot.sh <name> "<path?query>" [width] [height] [scale]
#   e.g. preview/shot.sh attn-dark "/c/llm/self-attention/?theme=dark&depth=lead" 1360 3000
# Port: PORT=4331 preview/shot.sh ...   Chrome: CHROME=/path/to/chrome preview/shot.sh ...
# Crop: preview/crop.py in.png out.png <x> <y> <w> <h>
cd "$(dirname "$0")"
C="${CHROME:-}"
if [ -z "$C" ]; then
  for c in "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
           google-chrome google-chrome-stable chromium chromium-browser; do
    if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then C="$c"; break; fi
  done
fi
[ -z "$C" ] && { echo "Chrome not found; set CHROME=/path/to/chrome" >&2; exit 1; }
PROFILE=$(mktemp -d)
"$C" --headless=new --disable-gpu --hide-scrollbars --user-data-dir="$PROFILE" \
  --force-device-scale-factor=${5:-1} --window-size=${3:-1360},${4:-2400} --virtual-time-budget=8000 \
  --screenshot="$PWD/$1.png" "http://localhost:${PORT:-4329}$2" 2>/dev/null
rm -rf "$PROFILE"
echo "$PWD/$1.png"
