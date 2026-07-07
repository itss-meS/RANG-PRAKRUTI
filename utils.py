"""
utils.py
--------
Image plumbing for the RangPrakruti app:

1. Preprocessing between the Streamlit canvas, PIL, and PyTorch tensors.
2. Loading a trained Pix2Pix checkpoint, if one exists in models/.
3. A classical computer-vision "Quick Demo" renderer. This is NOT the GAN —
   it is an OpenCV-based stylizer (region fill + edge-preserving smoothing)
   that turns a line sketch into a colourful painterly image instantly,
   with zero training required. It exists so the app is genuinely usable
   the moment you install it, and so the difference between "a real
   conditional GAN" and "a classical heuristic" is explicit and honest
   rather than silently faked.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from model import build_generator

MODELS_DIR = Path(__file__).parent / "models"
CHECKPOINT_PATH = MODELS_DIR / "pix2pix_generator.pth"

IMG_MEAN = 0.5
IMG_STD = 0.5


# ---------------------------------------------------------------------------
# Tensor <-> Image conversions
# ---------------------------------------------------------------------------
def pil_to_tensor(img: Image.Image, size: int = 256) -> torch.Tensor:
    """PIL RGB image -> normalized float tensor in [-1, 1], shape (1, 3, H, W)."""
    img = img.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = (arr - IMG_MEAN) / IMG_STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Model output in [-1, 1], shape (1, 3, H, W) -> PIL RGB image."""
    arr = tensor.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    arr = (arr * IMG_STD + IMG_MEAN).clip(0, 1)
    arr = (arr * 255).astype(np.uint8)
    return Image.fromarray(arr)


def canvas_data_to_pil(image_data: np.ndarray) -> Image.Image:
    """streamlit-drawable-canvas returns an RGBA numpy array. Flatten it onto
    a white background and return a clean RGB PIL image.
    """
    rgba = Image.fromarray(image_data.astype(np.uint8), mode="RGBA")
    bg = Image.new("RGB", rgba.size, (255, 255, 255))
    bg.paste(rgba, mask=rgba.split()[3])
    return bg


def is_canvas_blank(image_data: np.ndarray, threshold: int = 8) -> bool:
    """Heuristic: a canvas is 'blank' if almost no pixels have alpha (ink)."""
    if image_data is None:
        return True
    alpha = image_data[:, :, 3]
    drawn_pixels = int((alpha > 0).sum())
    return drawn_pixels < threshold


# ---------------------------------------------------------------------------
# GAN model loading
# ---------------------------------------------------------------------------
def checkpoint_available() -> bool:
    return CHECKPOINT_PATH.exists()


def load_generator(device: str = "cpu"):
    """Load a trained Pix2Pix generator if a checkpoint exists. Returns None
    (rather than a randomly-initialized network) when no checkpoint is
    present, since an untrained GAN would only output noise — the caller
    should fall back to `quick_demo_render` in that case.
    """
    if not checkpoint_available():
        return None
    net = build_generator(device=device)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    net.load_state_dict(state_dict)
    net.eval()
    return net


@torch.no_grad()
def run_generator(net, sketch_img: Image.Image, size: int = 256) -> Image.Image:
    tensor = pil_to_tensor(sketch_img, size=size)
    device = next(net.parameters()).device
    output = net(tensor.to(device))
    return tensor_to_pil(output)


# ---------------------------------------------------------------------------
# Classical "Quick Demo" renderer (no neural network, no training needed)
# ---------------------------------------------------------------------------
_PALETTE = [
    (255, 138, 101),  # coral
    (129, 199, 212),  # teal
    (255, 209, 102),  # gold
    (149, 175, 192),  # slate blue
    (190, 149, 219),  # lavender
    (168, 213, 150),  # sage green
    (244, 162, 178),  # blush
]


def quick_demo_render(sketch_img: Image.Image, size: int = 256, seed: int | None = None) -> Image.Image:
    """Turn a line sketch into a painterly, colourised image using classical
    OpenCV operations: flood-fill enclosed regions with colour, recombine
    with the original line art, then apply edge-preserving smoothing for a
    "painted" finish. This is a stand-in renderer for when no trained
    Pix2Pix checkpoint is available yet — see README.md to train the real
    GAN on your own sketch/photo dataset.
    """
    rng = random.Random(seed)

    rgb = np.array(sketch_img.convert("RGB").resize((size, size), Image.BICUBIC))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Binary ink mask: dark pixels are "lines"
    _, ink_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    ink_mask = cv2.dilate(ink_mask, np.ones((2, 2), np.uint8), iterations=1)

    # A slightly thicker version closes small 1-2px gaps so hand-drawn lines
    # that don't perfectly meet still seal off separate regions for the
    # flood-fill step below. The thinner `ink_mask` (above) is kept for
    # re-drawing crisp lines afterwards.
    seal_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    seal_mask = cv2.dilate(seal_mask, np.ones((2, 2), np.uint8), iterations=1)

    # Start from a soft paper-white canvas and flood-fill enclosed regions
    canvas = np.full_like(rgb, 250)
    fill_target = cv2.bitwise_not(seal_mask)  # 255 where there is NO ink

    num_labels, labels = cv2.connectedComponents(fill_target, connectivity=4)
    for label in range(1, num_labels):
        region = labels == label
        area = int(region.sum())
        if area < 25:  # skip tiny noise specks
            continue
        color = _PALETTE[rng.randrange(len(_PALETTE))]
        canvas[region] = color

    # Re-draw the original ink lines on top so structure stays crisp
    canvas[ink_mask > 0] = (35, 32, 30)

    # Painterly smoothing pass
    stylized = cv2.edgePreservingFilter(canvas, flags=cv2.RECURS_FILTER, sigma_s=60, sigma_r=0.4)
    stylized = cv2.detailEnhance(stylized, sigma_s=12, sigma_r=0.15)

    return Image.fromarray(stylized)


def make_sample_sketch(size: int = 256) -> Image.Image:
    """Generate a simple built-in sample sketch (a house + sun + tree) so the
    app has something to demo even before the user draws anything.
    """
    from PIL import ImageDraw

    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    s = size / 256.0  # scale factor if size != 256

    def L(coords, width=3):
        draw.line([(x * s, y * s) for x, y in coords], fill=(20, 20, 20), width=max(1, int(width * s)))

    # sun
    draw.ellipse([170 * s, 20 * s, 210 * s, 60 * s], outline=(20, 20, 20), width=max(1, int(3 * s)))
    # house body
    L([(60, 180), (60, 240), (160, 240), (160, 180)])
    # roof
    L([(50, 180), (110, 130), (170, 180)])
    # door
    L([(100, 240), (100, 200), (120, 200), (120, 240)])
    # window
    L([(70, 195), (90, 195), (90, 215), (70, 215), (70, 195)])
    # tree trunk
    L([(190, 240), (190, 200)])
    # tree leaves
    draw.ellipse([175 * s, 160 * s, 215 * s, 200 * s], outline=(20, 20, 20), width=max(1, int(3 * s)))
    # ground
    L([(20, 240), (236, 240)])

    return img
