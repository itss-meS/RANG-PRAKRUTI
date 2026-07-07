# RangPrakruti

Draw a rough doodle, and watch RangPrakruti turn it into a colourised
image live in your browser.

| | |
|---|---|
| **AI concept** | Generative Adversarial Networks (conditional GAN / Pix2Pix) |
| **Tool** | Streamlit + PyTorch + OpenCV |
| **Interface** | Drawable canvas, light-mode UI on a 60:30:10 colour system |

---

## What's in this project

```
sketch-to-art/
├── app.py            Streamlit UI — canvas, controls, live inference
├── model.py           Pix2Pix architecture: U-Net Generator + PatchGAN Discriminator
├── train.py            Training loop for your own sketch/photo dataset
├── utils.py             Pre/post-processing + the classical "Quick Demo" renderer
├── assets/style.css   The 60:30:10 light theme
├── models/             Drop a trained pix2pix_generator.pth here
└── requirements.txt
```

## Two rendering engines, one app

A genuine Pix2Pix GAN only produces good images **after** it has been
trained on a paired dataset of sketches and matching real photos — an
untrained network just outputs noise. Rather than fake that, this project
ships two engines and is honest about which one is active:

- **Quick Demo (classical CV)** — works the moment you install the app,
  no training or GPU required. It thresholds your ink lines, flood-fills
  the enclosed regions with colour, and runs an edge-preserving "painterly"
  filter over the result. This is what gives the live wow-factor out of
  the box.
- **Pix2Pix GAN (trained model)** — the real conditional GAN described in
  the brief. Train it yourself with `train.py` (see below) and the app
  automatically detects the checkpoint and switches engines.

The sidebar always shows which engine is actually running.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL Streamlit prints, draw on the left canvas, and the
right panel updates as you draw (toggle "Auto-generate while drawing" in
the sidebar, or click Generate manually). Click "Load a sample sketch" if
you'd rather not draw freehand.

## Training the real GAN

1. Collect a **paired** dataset — for each sketch, a corresponding real
   image of the same scene. Public options include the *edges2shoes* and
   *facades* datasets used in the original pix2pix paper, or your own
   sketch/photo pairs.
2. Arrange the data in one of two layouts:
   - **split**: `data/sketches/0001.png` + `data/photos/0001.png` (same
     filename, two folders)
   - **combined**: `data/train/0001.png`, a single image with the sketch
     on the left half and the photo on the right half (the classic
     pix2pix "AB" format)
3. Run:
   ```bash
   python train.py --data_dir data --mode split --epochs 100 --batch_size 4
   ```
   A GPU is strongly recommended — this is the same U-Net + PatchGAN setup
   from the original Pix2Pix paper, so expect dozens to hundreds of epochs
   for sharp results, depending on dataset size.
4. The script saves `models/pix2pix_generator.pth` automatically. Restart
   the Streamlit app (or just rerun it) and switch the sidebar engine to
   "Pix2Pix GAN" — it will be selected automatically once a checkpoint is
   found.

## How the GAN works, briefly

Pix2Pix is a **conditional** GAN: instead of generating images from
random noise, the Generator is conditioned on an input image (your
sketch) and learns to translate it into a realistic output. It's a U-Net
— an encoder that compresses the sketch down to a small bottleneck, then
a decoder that rebuilds an image, with skip connections carrying fine
detail (edges, proportions) straight across from encoder to decoder.

The Discriminator looks at *patches* of the (sketch, image) pair — not
the whole image at once — and predicts whether each patch is real or
generated. This "PatchGAN" design pushes the Generator toward sharp,
locally convincing texture rather than a blurry average, which is what
a plain pixel-wise loss alone tends to produce. Training combines that
adversarial signal with a direct L1 (pixel-difference) loss against the
real target image, so the network is pushed to be both *realistic* and
*accurate* to the input sketch.

## UI design notes (60:30:10 light theme)

- **60% — paper background** (`#F4F5F7`): a cool, light neutral rather
  than the more common warm-cream look, to read as a sketchbook/blueprint
  surface rather than a generic "AI app."
- **30% — panels & sidebar** (`#EAECF0` / `#DDE1E8`): cards, the control
  rail, and borders.
- **10% — accent** (`#4361EE` → `#D6336C` gradient): buttons, the active
  engine status dot, and the "transform rail" between the sketch and the
  result — the one deliberately bold element, used sparingly everywhere
  else.

Typefaces: **Space Grotesk** for headings (geometric, technical feel),
**Inter** for UI text, and **IBM Plex Mono** for small status/eyebrow
labels — reinforcing the "ML tool" register without leaning on default
dashboard styling.

## Troubleshooting

- *"streamlit-drawable-canvas is not installed"* — run
  `pip install streamlit-drawable-canvas`.
- *Inference feels slow* — Quick Demo mode is CPU-light and should be
  near-instant; the GAN engine on CPU can take a second or two per
  redraw on larger canvas sizes — drop the canvas size slider if needed.
- *GAN output looks like noise* — the checkpoint likely hasn't trained
  long enough yet, or wasn't produced by `train.py` in this repo (the
  state dict must match `model.py`'s `UnetGenerator` exactly).
