r"""
Codes that can be cut: a nested VAE of handwritten digits
=========================================================

A variational autoencoder (VAE) compresses each image into a code :math:`z` of
:math:`d` numbers, from which its decoder gives a distribution over the pixels. How many
numbers to keep per image is often decided later, when the codes are stored or sent:
a plain VAE then has to be retrained for each size, because cutting its code to its
first :math:`m` numbers removes information that the decoder needs and spreads over
every coordinate.

:class:`kleros.layers.MatryoshkaLinear` as the first layer of the decoder trains the
prefixes :math:`z_{1:m}` of one code, for a few sizes :math:`m` fixed in advance, to be
codes of their own: each prefix gets a decoder of its own in that layer, and the
negative ELBO of every size is minimised at once. Here a code of 16 numbers is trained
for the sizes 2, 4, 8 and 16 on MNIST, and compared with a plain VAE cut to each size
and with a plain VAE trained at each size alone.

The example needs ``torchvision``, which the ``[docs]`` extra installs, and downloads
MNIST (11 MB) on its first run.
"""

# %%
# Digits as binary images
# -----------------------
# The pixels are binarised by a draw from a Bernoulli distribution at every step, so
# the decoder ends in :class:`kleros.layers.IndependentBernoulli`. The encoder ends in
# :class:`kleros.layers.IndependentNormal`, whose ``rsample`` gives reparameterised
# codes and ``kl_divergence`` the KL term against the standard normal prior, per
# coordinate.
import copy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision

import kleros

torch.manual_seed(0)
root = Path.home() / ".cache" / "kleros"
x_train = torchvision.datasets.MNIST(root, train=True, download=True).data.flatten(1) / 255
x_test = torchvision.datasets.MNIST(root, train=False, download=True).data.flatten(1) / 255
test_pixels = torch.bernoulli(x_test, generator=torch.Generator().manual_seed(1))

CODE_SIZE = 16
SIZES = (2, 4, 8, 16)
HIDDEN = 256


# %%
# The VAE
# -------
# The decoder of the nested VAE starts with ``MatryoshkaLinear``: its output has one
# row per size, ``[B, 4, 256]``, and the layers after it, the head included, treat the
# rows as one more batch dim. Row :math:`i` is decoded from the first :math:`m_i`
# coordinates of the code, so its negative ELBO adds the KL of those coordinates
# only: the ``cumsum`` of the per-coordinate KL. The loss is the mean over the sizes.
class VAE(nn.Module):
    """An encoder and a decoder; the decoder is nested when ``sizes`` is given."""

    def __init__(self, code_size: int, sizes: tuple[int, ...] | None = None) -> None:
        super().__init__()
        self.sizes = sizes
        self.latent = kleros.layers.IndependentNormal(event_shape=code_size)
        self.encoder = nn.Sequential(
            nn.Linear(784, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, self.latent.input_size),
            self.latent,
        )
        if sizes is None:
            first = nn.Linear(code_size, HIDDEN)
        else:
            first = kleros.layers.MatryoshkaLinear(
                in_features=code_size, out_features=HIDDEN, nested_sizes=sizes
            )
        self.pixels = kleros.layers.IndependentBernoulli(event_shape=784)
        self.decoder = nn.Sequential(
            first,
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, self.pixels.input_size),
            self.pixels,
        )

    def negative_elbo(self, x: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """Return the negative ELBO per image, ``[B, len(sizes)]`` or ``[B]``.

        ``keep`` (bool, one per coordinate) cuts a plain VAE: the other coordinates are
        set to the prior mean, 0, and leave the KL.
        """
        q = self.encoder(x)
        prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
        z = self.latent.rsample(q)
        kl = self.latent.kl_divergence(q, prior)
        if keep is not None:
            z, kl = z * keep, kl * keep
        if self.sizes is None:
            return self.pixels.nll(self.decoder(z), x) + kl.sum(-1)
        g = len(self.sizes)
        reconstruction = self.pixels.nll(self.decoder(z), x[:, None].expand(-1, g, -1))
        return reconstruction + kl.cumsum(-1)[:, [m - 1 for m in self.sizes]]


def train(vae: VAE, epochs: int = 8) -> VAE:
    """Minimise the mean negative ELBO with Adam, on fresh binary draws."""
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(x_train)).split(128):
            loss = vae.negative_elbo(torch.bernoulli(x_train[batch])).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return vae.eval()


@torch.no_grad()
def test_negative_elbo(vae: VAE, keep: torch.Tensor | None = None) -> torch.Tensor:
    """The negative ELBO on the test images, in nats per image, over 4 codes each."""
    return torch.stack([vae.negative_elbo(test_pixels, keep).mean(0) for _ in range(4)]).mean(0)


nested = train(VAE(CODE_SIZE, SIZES))
alone = {m: train(VAE(m)) for m in SIZES}  # a plain VAE for each size

# %%
# Cutting the plain VAE
# ---------------------
# The fairest cut of the plain VAE with 16 numbers keeps, for each size, the
# coordinates that carry the most information: those with the largest mean KL on the
# training images. The others are set to the prior mean. This is a valid ELBO of a VAE
# with :math:`m` numbers per code, as are the other two.
plain = alone[CODE_SIZE]
with torch.no_grad():
    q = plain.encoder(x_train[:10_000])
    prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
    order = plain.latent.kl_divergence(q, prior).mean(0).argsort(descending=True)


def keep_first(m: int) -> torch.Tensor:
    """The ``m`` coordinates of the plain code with the largest KL, as a mask."""
    keep = torch.zeros(CODE_SIZE, dtype=torch.bool)
    keep[order[:m]] = True
    return keep


results = {
    "nested, one model": test_negative_elbo(nested).tolist(),
    "plain, cut": [float(test_negative_elbo(plain, keep_first(m))) for m in SIZES],
    "plain, one model per size": [float(test_negative_elbo(alone[m])) for m in SIZES],
}
for name, values in results.items():
    print(f"{name:26s}", "  ".join(f"{v:6.1f}" for v in values))

fig, ax = plt.subplots(figsize=(6, 4))
for (name, values), marker in zip(results.items(), "osd", strict=True):
    ax.plot(SIZES, values, marker=marker, label=name)
ax.set_xscale("log", base=2)
ax.set_xticks(SIZES, [str(m) for m in SIZES])
ax.set_xlabel("numbers kept per image")
ax.set_ylabel("test negative ELBO (nats per image)")
ax.legend()
fig.tight_layout()

# %%
# With 2 or 4 numbers the nested VAE is far ahead of the plain one cut: the plain
# decoder never saw a code with coordinates at the prior mean. From 8 numbers on, the
# cut costs the plain VAE little: the KL term has already pushed most of its 16
# coordinates to the prior, so the 8 that carry information are nearly its whole code.
# The nested VAE is one model whose every prefix is a code, a few nats per image behind
# a model trained at each size alone, and about 7 behind at the full size: the price of
# sharing one encoder and most of the decoder between the sizes, after a short training
# of 8 epochs. Its gain is at the sizes well below the number of coordinates that a
# plain VAE uses.
#
# What the decoders draw
# ----------------------
# The mean of the Bernoulli distribution of each pixel, for six test digits, from
# codes of 2, 4, 8 and 16 numbers.
with torch.no_grad():
    digits = test_pixels[:6]
    images = {
        "nested": nested.pixels.mean(nested.decoder(nested.encoder(digits)["loc"])),
        "plain, cut": torch.stack(
            [
                plain.pixels.mean(plain.decoder(plain.encoder(digits)["loc"] * keep_first(m)))
                for m in SIZES
            ],
            1,
        ),
    }

fig, axes = plt.subplots(2 * len(SIZES) + 1, 6, figsize=(6, 9.5))
rows = [("data", digits)]
for name, decoded in images.items():
    rows += [(f"{name}, m={m}", decoded[:, i]) for i, m in enumerate(SIZES)]
for row, (label, values) in zip(axes, rows, strict=True):
    for ax, image in zip(row, values, strict=True):
        ax.imshow(image.reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
    row[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
fig.tight_layout()

# %%
# With 2 and 4 numbers the cut plain decoder draws sharp digits that are often the
# wrong ones, for example a 9 for the 7. The nested decoder draws the right digit more
# often, and blurs the ones that its short code cannot tell apart, as a likelihood
# rewards. From 8 numbers on, both draw the digits.
#
# Serving one size
# ----------------
# To store 4 numbers per image, keep the first 4 coordinates of the code, and reduce
# the decoder to that size with ``select_size_``: it drops the weights of the other
# sizes and the nested dim, and takes the 4 stored numbers directly. The decoder then
# exports with :func:`kleros.serving.export_onnx` like any other model.
decoder = copy.deepcopy(nested.decoder)
first = decoder[0]
first.select_size_(4)
with torch.no_grad():
    stored = nested.encoder(test_pixels[:3])["loc"][:, :4]  # what is kept: [3, 4]
    params = decoder(stored)
print(stored.shape, params["logits"].shape)
