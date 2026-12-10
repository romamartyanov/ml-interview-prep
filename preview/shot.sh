#!/bin/sh
# Headless screenshots of a running site (npx astro preview --port 4329).
# usage: preview/shot.sh <name> "<path?query>" [width] [height]
#   e.g. preview/shot.sh attn-dark "/c/llm/self-attention/?theme=dark&depth=lead" 1360 3000
cd "$(dirname "$0")"
C="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROFILE=$(mktemp -d)
"$C" --headless=new --disable-gpu --hide-scrollbars --user-data-dir="$PROFILE" \
  --force-device-scale-factor=1 --window-size=${3:-1360},${4:-2400} --virtual-time-budget=8000 \
  --screenshot="$PWD/$1.png" "http://localhost:4329$2" 2>/dev/null
rm -rf "$PROFILE"
echo "$PWD/$1.png"
