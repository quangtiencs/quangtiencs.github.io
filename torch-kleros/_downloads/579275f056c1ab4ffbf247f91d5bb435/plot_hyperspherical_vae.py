r"""
Embeddings on the sphere: a hyperspherical variational autoencoder
==================================================================

A variational autoencoder (VAE) learns an embedding: the encoder maps each image to a
distribution over a code :math:`z`. The usual code lives in :math:`\mathbb{R}^d` with a
normal prior. Data with a periodic structure, such as the angle of a rotated object,
has no natural place in it: a code on a line must cut the circle of angles open
somewhere, and images on either side of the cut get distant codes. A hyperspherical
VAE puts the code on the sphere instead: the encoder ends in
:class:`kleros.layers.PowerSpherical`, whose ``rsample`` gives reparameterised codes,
and :meth:`~kleros.layers.PowerSpherical.kl_divergence_uniform` is the KL term against
the uniform prior on the sphere, in closed form. Here the images are the ankle boots of
Fashion-MNIST, each rotated by a random angle, and a code on the circle :math:`S^1` is
compared with a normal code on the line: both have one degree of freedom.

The example needs ``torchvision``, which the ``[docs]`` extra installs, and downloads
Fashion-MNIST (30 MB) on its first run.
"""

# %%
# Rotated ankle boots
# -------------------
# Each training batch is rotated by fresh random angles. The pixels are binarised by a
# draw from a Bernoulli distribution at every step, so the decoder ends in
# :class:`kleros.layers.IndependentBernoulli`.
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import kleros

torch.manual_seed(0)
root = Path.home() / ".cache" / "kleros"
train = torchvision.datasets.FashionMNIST(root, train=True, download=True)
test = torchvision.datasets.FashionMNIST(root, train=False, download=True)
BOOT = train.classes.index("Ankle boot")
x_train = train.data[train.targets == BOOT].float() / 255  # (6000, 28, 28)
x_test = test.data[test.targets == BOOT].float() / 255  # (1000, 28, 28)


def rotate(images: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate each image by its angle, in radians, and flatten it."""
    cos, sin, zero = torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)
    theta = torch.stack([torch.stack([cos, -sin, zero], -1), torch.stack([sin, cos, zero], -1)], 1)
    grid = F.affine_grid(theta, [len(images), 1, 28, 28], align_corners=False)
    return F.grid_sample(images[:, None], grid, align_corners=False).flatten(1)


def random_angles(n: int) -> torch.Tensor:
    return 2 * math.pi * torch.rand(n)


test_angles = random_angles(len(x_test))
test_images = rotate(x_test, test_angles)
test_pixels = torch.bernoulli(test_images)


# %%
# Encoder, decoder and the negative ELBO
# --------------------------------------
# The two latent heads differ only in their KL term: the normal posterior is compared
# with the prior :math:`N(0, 1)` by
# :meth:`~kleros.layers.DistributionHead.kl_divergence`, the power spherical one with
# the uniform distribution on the circle by ``kl_divergence_uniform``. The latent head
# has no observed target, so it takes no ``estimate_target_stats_``.
def mlp(n_in: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, n_out)
    )


class VAE(nn.Module):
    def __init__(self, latent: kleros.layers.DistributionHead) -> None:
        super().__init__()
        self.latent = latent
        self.pixels = kleros.layers.IndependentBernoulli(event_shape=784)
        self.encoder = nn.Sequential(mlp(784, latent.input_size), latent)
        code_size = latent.event_shape[-1]
        self.decoder = nn.Sequential(mlp(code_size, self.pixels.input_size), self.pixels)

    def kl(self, q: dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(self.latent, kleros.layers.PowerSpherical):
            return self.latent.kl_divergence_uniform(q)
        prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
        return self.latent.kl_divergence(q, prior).sum(-1)

    def negative_elbo(self, x: torch.Tensor) -> torch.Tensor:
        q = self.encoder(x)
        z = self.latent.rsample(q)
        log_lik = self.pixels.log_prob(self.decoder(z), x).sum(-1)
        return (self.kl(q) - log_lik).mean()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Return the probability of each pixel, as images."""
        return self.pixels.mean(self.decoder(z)).reshape(-1, 28, 28)


def fit(vae: VAE, steps: int = 3000) -> VAE:
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        batch = x_train[torch.randint(0, len(x_train), (128,))]
        pixels = torch.bernoulli(rotate(batch, random_angles(128)))
        optimizer.zero_grad()
        vae.negative_elbo(pixels).backward()
        optimizer.step()
        schedule.step()
    return vae.eval()


line = fit(VAE(kleros.layers.IndependentNormal(event_shape=1)))
circle = fit(VAE(kleros.layers.PowerSpherical(event_shape=2)))

# %%
# Test ELBO
# ---------
# The negative ELBO of the test images, averaged over 5 draws of the code (lower is
# better).
with torch.no_grad():
    torch.manual_seed(1)
    for name, vae in (("normal on the line", line), ("power spherical on S^1", circle)):
        loss = sum(vae.negative_elbo(test_pixels) for _ in range(5)) / 5
        print(f"{name:24} test -ELBO {loss:6.1f}")

# %%
# The code on the circle has the better bound, by about 5 nats per image. Both codes
# hold the angle and little else; the line pays for the cut, where the encoder must
# send boots rotated by nearly the same angle to distant codes.

# %%
# Walking around the circle
# -------------------------
# Decoding 12 codes evenly spaced on the circle turns the boot once around and comes
# back to the start: the embedding has learned the angle.
with torch.no_grad():
    turn = torch.linspace(0, 2 * math.pi, 13)[:-1]
    walk = circle.decode(torch.stack([turn.cos(), turn.sin()], -1))
fig, axes = plt.subplots(1, 12, figsize=(9, 1.0))
for ax, image in zip(axes, walk, strict=True):
    ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
    ax.set_axis_off()
fig.tight_layout()
plt.show()

# %%
# Codes against the rotation angle
# --------------------------------
# The posterior's ``loc`` of each test image against the angle by which it was rotated.
# On the circle the code's angle follows the rotation all the way round, up to a shift
# that the VAE cannot know; its step at 180 degrees is no cut, because -180 and 180
# degrees are the same point of the circle. On the line the code jumps, here twice:
# boots rotated by nearly the same angle, on either side of a jump, get distant codes.
with torch.no_grad():
    code_line = line.encoder(test_images)["loc"][:, 0]
    loc = circle.encoder(test_images)["loc"]
    code_circle = torch.atan2(loc[:, 1], loc[:, 0])
degrees = torch.rad2deg(test_angles)
fig, (ax_line, ax_circle) = plt.subplots(1, 2, figsize=(8, 3.2))
ax_line.scatter(degrees, code_line, s=3)
ax_line.set_title("normal on the line", fontsize=9)
ax_line.set_ylabel("code")
ax_circle.scatter(degrees, torch.rad2deg(code_circle), s=3)
ax_circle.set_title("power spherical on S^1", fontsize=9)
ax_circle.set_ylabel("angle of the code (degrees)")
for ax in (ax_line, ax_circle):
    ax.set_xlabel("rotation of the image (degrees)")
fig.tight_layout()
plt.show()
