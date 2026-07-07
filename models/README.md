Drop a trained checkpoint here as `pix2pix_generator.pth`.

It is produced automatically by running:

    python train.py --data_dir <your_dataset> --mode split --epochs 100

See the main README.md for the full dataset format and training guide.
This folder is intentionally empty in the shipped project — without a
checkpoint, the app runs in "Quick Demo" mode using a classical
OpenCV renderer instead of the trained GAN.
