#!/usr/bin/env python
import math
import sys
from PIL import Image

src = sys.argv[1] if len(sys.argv) > 1 else "anagram.png"
dst = sys.argv[2] if len(sys.argv) > 2 else "anagram.gif"
steps, frame_ms, pause_ms = 24, 40, 2000  # about 1 s of rotation, 1 s of pause

image = Image.open(src).convert("RGB")
margin = math.ceil(image.width * (math.sqrt(2) - 1) / 2)  # room for the corners while turning
side = image.width + 2 * margin
canvas = Image.new("RGB", (side, side), "white")
canvas.paste(image, (margin, margin))
palette = canvas.quantize(256)  # one shared palette, so colors don't flicker

angles = [45 * (1 - math.cos(math.pi * i / steps)) for i in range(steps + 1)]  # 0 to 90, eased
angles += angles[-2:0:-1]  # and back
frames = [canvas.rotate(-a, Image.BICUBIC, fillcolor="white").quantize(palette=palette) for a in angles]
durations = [pause_ms if a in (angles[0], angles[steps]) else frame_ms for a in angles]

frames[0].save(dst, save_all=True, append_images=frames[1:], duration=durations, loop=0)