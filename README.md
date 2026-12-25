# Visual anagrams with PyTorch hooks

A visual anagram is a single image that shows a different subject once it is transformed. Here, the image shows one thing upright and another when rotated 90° clockwise.

This is a minimal implementation of the method from [Visual Anagrams](https://dangeng.github.io/visual_anagrams/) (Geng et al., CVPR 2024), using two PyTorch hooks around an unmodified `diffusers` pipeline.

Visit my [blog](https://blog.gillesrochefort.com/blog/2026-12-23-visual-anagram/) for more examples and explanation.

![horse](examples/horse.gif) ![duck](examples/duck.gif)

## How it works

At each denoising step:

1. A **pre-hook** makes one copy of the noisy image per view (as is, and rotated) and pairs each with its own prompt.
2. The model makes a prediction for each copy.
3. A **forward hook** undoes the rotation and averages the predictions.

The result is one image that has to satisfy both prompts. The model is [PRX Pixel](https://huggingface.co/Photoroom/prxpixel-t2i), which works directly on pixels: latent models produce artifacts under rotations and flips.

## Usage

Requires [uv](https://docs.astral.sh/uv/) and an Apple Silicon Mac or an NVIDIA GPU. The first run downloads the model weights (more than 14 GB).

```bash
uv sync
uv run anagram.py      # writes anagram.png and anagram_rotated.png
uv run make_anim.py    # optional: writes anagram.gif
```

Edit the prompts, seed, size and guidance scale in `anagram.py`.

## Tips

- 256px blends the two subjects better than 1024px.
- A higher guidance scale makes both subjects more recognizable, but less well blended.
- Not every seed works, so try several.

## Reference

Daniel Geng, Inbum Park, Andrew Owens. *Visual Anagrams: Generating Multi-View Optical Illusions with Diffusion Models*. CVPR 2024. [arXiv:2311.17919](https://arxiv.org/abs/2311.17919)
