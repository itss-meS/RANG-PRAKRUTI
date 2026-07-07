"""
train.py
--------
Training loop for the Pix2Pix conditional GAN defined in model.py.

This script is meant to be run on YOUR machine (with a GPU, ideally) once
you have a paired dataset of sketches and corresponding real images. It is
not run automatically by the Streamlit app — see README.md for the full
walkthrough.

Two dataset layouts are supported:

  1. "split" (default) — two folders of same-named files:
        data/sketches/0001.png   data/photos/0001.png
        data/sketches/0002.png   data/photos/0002.png
        ...

  2. "combined" — classic pix2pix "AB" images, where each file is a sketch
     and photo placed side-by-side in one image (the format used by
     datasets such as edges2shoes / facades):
        data/train/0001.png   (width = 2 * height, sketch left, photo right)

Usage:
    python train.py --data_dir data --mode split --epochs 100
    python train.py --data_dir data/train --mode combined --epochs 100

Checkpoints are written to models/pix2pix_generator.pth (loaded
automatically by app.py) plus periodic epoch snapshots.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from model import build_generator, build_discriminator, init_weights


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class PairedImageDataset(Dataset):
    def __init__(self, data_dir: str, mode: str = "split", image_size: int = 256):
        self.mode = mode
        self.image_size = image_size
        data_dir = Path(data_dir)

        if mode == "split":
            self.sketch_dir = data_dir / "sketches"
            self.photo_dir = data_dir / "photos"
            self.files = sorted(p.name for p in self.sketch_dir.glob("*"))
            if not self.files:
                raise FileNotFoundError(
                    f"No files found in {self.sketch_dir}. Expected matching "
                    f"filenames in 'sketches/' and 'photos/' subfolders."
                )
        elif mode == "combined":
            self.combined_dir = data_dir
            self.files = sorted(p.name for p in self.combined_dir.glob("*"))
            if not self.files:
                raise FileNotFoundError(f"No files found in {self.combined_dir}.")
        else:
            raise ValueError("mode must be 'split' or 'combined'")

        # Light augmentation as in the original pix2pix paper: resize a bit
        # larger than the target, random-crop back down, random flip.
        self.resize = transforms.Resize((int(image_size * 1.12), int(image_size * 1.12)), Image.BICUBIC)
        self.crop = transforms.RandomCrop(image_size)
        self.flip = transforms.RandomHorizontalFlip()

    def __len__(self):
        return len(self.files)

    def _to_tensor(self, img: Image.Image) -> torch.Tensor:
        import numpy as np
        arr = (np.asarray(img).astype("float32") / 255.0 - 0.5) / 0.5
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx):
        fname = self.files[idx]

        if self.mode == "split":
            sketch = Image.open(self.sketch_dir / fname).convert("RGB")
            photo = Image.open(self.photo_dir / fname).convert("RGB")
        else:
            combined = Image.open(self.combined_dir / fname).convert("RGB")
            w, h = combined.size
            sketch = combined.crop((0, 0, w // 2, h))
            photo = combined.crop((w // 2, 0, w, h))

        sketch = self.resize(sketch)
        photo = self.resize(photo)

        # apply the SAME random crop/flip to both images
        import torchvision.transforms.functional as F
        i, j, th, tw = transforms.RandomCrop.get_params(sketch, (self.image_size, self.image_size))
        sketch = F.crop(sketch, i, j, th, tw)
        photo = F.crop(photo, i, j, th, tw)
        if torch.rand(1).item() < 0.5:
            sketch = F.hflip(sketch)
            photo = F.hflip(photo)

        return self._to_tensor(sketch), self._to_tensor(photo)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    dataset = PairedImageDataset(args.data_dir, mode=args.mode, image_size=args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    print(f"Loaded {len(dataset)} paired images.")

    G = init_weights(build_generator(device))
    D = init_weights(build_discriminator(device))

    gan_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()
    lambda_l1 = args.lambda_l1

    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    out_dir = Path(args.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        running_g, running_d = 0.0, 0.0

        for sketch, real_photo in loader:
            sketch, real_photo = sketch.to(device), real_photo.to(device)

            # ---- Train Discriminator ----
            with torch.no_grad():
                fake_photo = G(sketch)

            opt_D.zero_grad()
            pred_real = D(sketch, real_photo)
            pred_fake = D(sketch, fake_photo.detach())
            loss_d_real = gan_loss(pred_real, torch.ones_like(pred_real))
            loss_d_fake = gan_loss(pred_fake, torch.zeros_like(pred_fake))
            loss_d = 0.5 * (loss_d_real + loss_d_fake)
            loss_d.backward()
            opt_D.step()

            # ---- Train Generator ----
            opt_G.zero_grad()
            fake_photo = G(sketch)
            pred_fake_for_g = D(sketch, fake_photo)
            loss_g_gan = gan_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
            loss_g_l1 = l1_loss(fake_photo, real_photo) * lambda_l1
            loss_g = loss_g_gan + loss_g_l1
            loss_g.backward()
            opt_G.step()

            running_g += loss_g.item()
            running_d += loss_d.item()

        print(
            f"Epoch {epoch}/{args.epochs}  "
            f"G_loss={running_g / len(loader):.4f}  D_loss={running_d / len(loader):.4f}"
        )

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(G.state_dict(), out_dir / "pix2pix_generator.pth")
            torch.save(G.state_dict(), out_dir / f"pix2pix_generator_epoch{epoch}.pth")
            print(f"  Saved checkpoint at epoch {epoch} -> {out_dir / 'pix2pix_generator.pth'}")

    print("Training complete. Drop the saved checkpoint into models/ and relaunch the Streamlit app.")


def parse_args():
    p = argparse.ArgumentParser(description="Train a Pix2Pix sketch-to-art generator.")
    p.add_argument("--data_dir", type=str, required=True, help="Path to dataset root.")
    p.add_argument("--mode", type=str, choices=["split", "combined"], default="split")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lambda_l1", type=float, default=100.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--checkpoint_dir", type=str, default="models")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
