"""
model.py
--------
Pix2Pix (Conditional GAN) architecture, implemented from scratch in PyTorch.

Pix2Pix learns a mapping from an input image (here: a hand-drawn sketch) to an
output image (a realistic rendering), using a conditional GAN:

    Generator (G):      sketch  ->  fake "realistic" image
    Discriminator (D):  (sketch, real_or_fake_image)  ->  real / fake decision (per patch)

The Generator is a U-Net (encoder-decoder with skip connections) so fine
spatial detail from the sketch (edges, proportions) is preserved in the
output. The Discriminator is a "PatchGAN" that classifies overlapping image
patches as real or fake rather than the whole image at once, which encourages
sharp, locally-consistent texture instead of blurry averages.

This file only defines the network modules used by app.py (inference) and
train.py (training). It contains no pretrained weights.
"""

import functools
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Generator: U-Net with skip connections
# ---------------------------------------------------------------------------
class UnetSkipConnectionBlock(nn.Module):
    """One recursive U-Net block: a down-conv, an optional inner submodule,
    and an up-conv, with the input concatenated to the output (skip
    connection) except at the outermost block.
    """

    def __init__(
        self,
        outer_nc,
        inner_nc,
        input_nc=None,
        submodule=None,
        outermost=False,
        innermost=False,
        norm_layer=nn.BatchNorm2d,
        use_dropout=False,
    ):
        super().__init__()
        self.outermost = outermost
        if input_nc is None:
            input_nc = outer_nc

        use_bias = norm_layer == nn.InstanceNorm2d
        downconv = nn.Conv2d(
            input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
        )
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1
            )
            down = [downconv]
            up = [uprelu, upconv, nn.Tanh()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(
                inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        # skip connection: concatenate input with the (cropped) output
        return torch.cat([x, self.model(x)], dim=1)


class UnetGenerator(nn.Module):
    """Full U-Net generator built by recursively nesting UnetSkipConnectionBlock.

    num_downs=8 with a 256x256 input gives an innermost feature map of 1x1,
    matching the architecture used in the original pix2pix paper.
    """

    def __init__(
        self,
        input_nc=3,
        output_nc=3,
        num_downs=8,
        ngf=64,
        norm_layer=nn.BatchNorm2d,
        use_dropout=True,
    ):
        super().__init__()

        # innermost block
        unet_block = UnetSkipConnectionBlock(
            ngf * 8, ngf * 8, input_nc=None, submodule=None,
            norm_layer=norm_layer, innermost=True,
        )
        # middle blocks (with dropout, as in the paper)
        for _ in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(
                ngf * 8, ngf * 8, input_nc=None, submodule=unet_block,
                norm_layer=norm_layer, use_dropout=use_dropout,
            )
        # gradually reduce channel count going outward
        unet_block = UnetSkipConnectionBlock(
            ngf * 4, ngf * 8, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf * 2, ngf * 4, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UnetSkipConnectionBlock(
            ngf, ngf * 2, input_nc=None, submodule=unet_block, norm_layer=norm_layer
        )
        # outermost block
        self.model = UnetSkipConnectionBlock(
            output_nc, ngf, input_nc=input_nc, submodule=unet_block, outermost=True,
            norm_layer=norm_layer,
        )

    def forward(self, x):
        return self.model(x)


# ---------------------------------------------------------------------------
# Discriminator: PatchGAN
# ---------------------------------------------------------------------------
class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator. Classifies NxN patches of the (sketch, image)
    pair as real or fake, producing a small spatial map of logits rather
    than a single scalar.
    """

    def __init__(self, input_nc=6, ndf=64, n_layers=3, norm_layer=nn.BatchNorm2d):
        super().__init__()
        use_bias = norm_layer == nn.InstanceNorm2d
        kw, padw = 4, 1

        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True),
        ]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            sequence += [
                nn.Conv2d(
                    ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2,
                    padding=padw, bias=use_bias,
                ),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        sequence += [
            nn.Conv2d(
                ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1,
                padding=padw, bias=use_bias,
            ),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]
        # final layer -> 1 channel patch map of real/fake logits
        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]

        self.model = nn.Sequential(*sequence)

    def forward(self, sketch, image):
        x = torch.cat([sketch, image], dim=1)
        return self.model(x)


def build_generator(device="cpu"):
    """Convenience factory used by app.py / train.py."""
    net = UnetGenerator(input_nc=3, output_nc=3, num_downs=8, ngf=64, use_dropout=True)
    return net.to(device)


def build_discriminator(device="cpu"):
    net = NLayerDiscriminator(input_nc=6, ndf=64, n_layers=3)
    return net.to(device)


def init_weights(net, mean=0.0, std=0.02):
    """Standard pix2pix weight init (Gaussian) for Conv / BatchNorm layers."""

    def _init(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and ("Conv" in classname):
            nn.init.normal_(m.weight.data, mean, std)
        elif "BatchNorm2d" in classname:
            nn.init.normal_(m.weight.data, 1.0, std)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(_init)
    return net


if __name__ == "__main__":
    # Quick self-test: verify tensor shapes flow correctly end to end.
    g = build_generator()
    d = build_discriminator()
    dummy_sketch = torch.randn(2, 3, 256, 256)
    fake = g(dummy_sketch)
    assert fake.shape == (2, 3, 256, 256), f"Generator output shape wrong: {fake.shape}"
    patch_out = d(dummy_sketch, fake)
    print("Generator output:", fake.shape)
    print("Discriminator patch output:", patch_out.shape)
    print("Self-test passed.")
