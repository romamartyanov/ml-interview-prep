#!/usr/bin/env python3
"""Crop a screenshot (works on macOS and Linux; replaces `sips -c`).

usage: uv run --with pillow python preview/crop.py in.png out.png <x> <y> <w> <h>
"""
import sys

from PIL import Image

src, dst, x, y, w, h = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7])
Image.open(src).crop((x, y, x + w, y + h)).save(dst)
print(dst)
