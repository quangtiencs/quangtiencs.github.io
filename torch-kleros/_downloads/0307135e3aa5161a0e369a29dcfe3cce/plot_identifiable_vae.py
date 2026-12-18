r"""
Identifiable VAE: recovering the true factors with an auxiliary variable
========================================================================

A variational autoencoder (VAE) learns a code :math:`z` for each sample :math:`x`, but
not *the* code: with the prior :math:`N(0, I)`, any rotation of the code, followed by a
decoder that undoes it, fits the data equally well. The coordinates of the code are
then mixtures of the factors that generated the data, and no amount of data fixes
this.

The identifiable VAE (iVAE) of Khemakhem, Kingma, Monti and Hyvärinen [1]_ adds an
observed **auxiliary variable** :math:`u`, such as the segment of a recording, the
room a picture was taken in, or a window of time, and makes the prior depend on it:

.. math::

    p(z \mid u) = \prod_{i=1}^{n} N\bigl(z_i;\, \mu_i(u),\, \sigma_i^2(u)\bigr).

The factors stay independent given :math:`u`, but their means and variances change
with :math:`u`. When they change in enough different ways (at least :math:`2n + 1`
values of :math:`u` for means and variances), the code that maximises the likelihood
is the true one up to a permutation and a transformation of each coordinate: nonlinear
independent component analysis becomes possible. This holds for the likelihood
itself, in the limit of infinite data. The ELBO is guaranteed to give the same result
when the family of the posterior contains the true posterior (Theorem 4 of the paper,
a sufficient condition); a Gaussian posterior, as here, only approximates it, so the
guarantee does not carry over exactly.

In Kleros every part is a head. The encoder :math:`q(z \mid x, u)` ends in
:class:`kleros.layers.MultivariateNormalTriL`, the conditional prior is an
:class:`kleros.layers.IndependentNormal` head on a learned embedding of :math:`u`, and
:meth:`~kleros.layers.DistributionHead.kl_divergence` gives the KL term between the
two in closed form. The same model with the prior :math:`N(0, I)` and an encoder that
does not see :math:`u` is the plain VAE it is compared with, on three problems: toy
data in the setting of the paper, a ball in small images, and two voices recorded by
two microphones.

The score is the **mean correlation coefficient** (MCC) of the paper: the absolute
correlation between each true factor and the coordinate of the code matched to it,
averaged over the factors, after the matching that maximises it. It is 1 when each
coordinate is an affine function of one factor; a coordinate that is a nonlinear
function of its factor, which the identification above allows, scores below 1.
"""

# %%
# The model and the score
# -----------------------
# The prior's head turns a learned vector per value of :math:`u` into a mean and a
# scale per coordinate. Its scale becomes the diagonal of ``scale_tril``, so that the
# posterior and the prior are distribution parameters of the same head.
#
# Two choices matter. The posterior has a full covariance: with a diagonal one, the
# ELBO also rewards a decoder whose directions are orthogonal [2]_, which can pull the
# code away from factors that are mixed at an angle. In runs not shown here, on the toy
# data below with the model seeded 0, 1 and 2, a diagonal posterior reached an MCC of
# about 0.85 to 0.92, depending on how the variant is built, and a full one 0.98 to
# 0.99. The decoder's noise is fixed at the noise of the data, as in the paper; the
# decoder's head is used only for its ``log_prob``. With a learned scale, one of the
# same three seeds scored about 0.5 on the toy data, the other two about 0.99.
import itertools
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

import kleros

HIDDEN, STEPS = 128, 10_000


def mlp(n_in: int, n_out: int) -> list[nn.Module]:
    return [
        nn.Linear(n_in, HIDDEN),
        nn.LeakyReLU(0.2),
        nn.Linear(HIDDEN, HIDDEN),
        nn.LeakyReLU(0.2),
        nn.Linear(HIDDEN, n_out),
    ]


class IdentifiableVAE(nn.Module):
    """An iVAE when ``conditional`` is true, otherwise a VAE with the prior N(0, I)."""

    def __init__(
        self, data_size: int, code_size: int, n_values: int, noise: float, conditional: bool
    ) -> None:
        super().__init__()
        self.n_values, self.noise, self.conditional = n_values, noise, conditional
        self.latent = kleros.layers.MultivariateNormalTriL(event_shape=code_size)
        n_in = data_size + (n_values if conditional else 0)
        self.encoder = nn.Sequential(*mlp(n_in, self.latent.input_size), self.latent)
        prior_head = kleros.layers.IndependentNormal(event_shape=code_size)
        self.prior = nn.Sequential(nn.Embedding(n_values, prior_head.input_size), prior_head)
        self.decoder = nn.Sequential(*mlp(code_size, data_size))
        self.data_head = kleros.layers.IndependentNormal(event_shape=data_size)

    def posterior(self, x: torch.Tensor, u: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.conditional:
            x = torch.cat([x, F.one_hot(u, self.n_values).float()], -1)
        return self.encoder(x)

    def prior_params(self, u: torch.Tensor, like: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.conditional:
            p = self.prior(u)
            loc, scale = p["loc"], p["scale"]
        else:
            loc, scale = torch.zeros_like(like), torch.ones_like(like)
        return {"loc": loc, "scale_tril": torch.diag_embed(scale)}

    def negative_elbo(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        q = self.posterior(x, u)
        z = self.latent.rsample(q)
        loc = self.decoder(z)
        likelihood = {"loc": loc, "scale": torch.full_like(loc, self.noise)}
        nll = kleros.losses.NLLLoss(self.data_head)(likelihood, x)
        kl = self.latent.kl_divergence(q, self.prior_params(u, q["loc"]))
        return nll + kl.mean()


def fit(x: torch.Tensor, u: torch.Tensor, code_size: int, noise: float, conditional: bool):
    torch.manual_seed(0)
    model = IdentifiableVAE(x.shape[1], code_size, int(u.max()) + 1, noise, conditional)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS)
    for _ in range(STEPS):
        idx = torch.randint(0, len(x), (256,))
        optimizer.zero_grad()
        model.negative_elbo(x[idx], u[idx]).backward()
        optimizer.step()
        schedule.step()
    return model


def matched_correlations(z: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, tuple]:
    """Correlations of each factor with its coordinate of z, for the best matching."""
    n = s.shape[1]
    corr = torch.corrcoef(torch.cat([s.T, z.T]))[:n, n:]
    best = max(itertools.permutations(range(n)), key=lambda p: corr[range(n), p].abs().sum())
    return corr[range(n), best], best


class Fit(NamedTuple):
    model: IdentifiableVAE
    code: torch.Tensor  # the posterior mean of every sample
    order: tuple  # the coordinate of the code matched to each factor
    sign: torch.Tensor  # +1 or -1 per factor, so that the matched coordinate grows with it

    def aligned(self) -> torch.Tensor:
        """The coordinates of the code reordered and flipped to follow the factors."""
        return self.code[:, self.order] * self.sign


def compare(x, u, s, code_size: int, noise: float) -> dict[str, Fit]:
    fits = {}
    for name, conditional in (("iVAE", True), ("VAE", False)):
        model = fit(x, u, code_size, noise, conditional)
        with torch.no_grad():
            code = model.posterior(x, u)["loc"]
        corr, order = matched_correlations(code, s)
        print(f"{name:5} MCC {corr.abs().mean():.3f}   per factor {corr.abs().numpy().round(3)}")
        fits[name] = Fit(model, code, order, corr.sign())
    return fits


# %%
# 1. Toy data in the setting of the paper
# ---------------------------------------
# Two sources :math:`s` take, in each of ten segments :math:`u`, a mean drawn from
# :math:`U(-3, 3)` and a standard deviation from :math:`U(0.3, 1.3)`, with 1000 points
# per segment. A random two-layer perceptron with a leaky ReLU mixes them into two
# observed coordinates, plus noise of standard deviation 0.05. Figure 1 of the paper
# shows this setting, sources whose mean and variance change across segments, with
# five segments; the ranges and the mixing network here are our own choices.
gen = torch.Generator().manual_seed(1)
SEGMENTS, PER_SEGMENT = 10, 1000
u_toy = torch.arange(SEGMENTS).repeat_interleave(PER_SEGMENT)
seg_mean = torch.rand(SEGMENTS, 2, generator=gen) * 6 - 3
seg_std = torch.rand(SEGMENTS, 2, generator=gen) + 0.3
s_toy = seg_mean[u_toy] + seg_std[u_toy] * torch.randn(len(u_toy), 2, generator=gen)


def well_conditioned(size: int) -> torch.Tensor:
    """The best conditioned of 100 random matrices with unit columns."""
    draws = torch.rand(100, size, size, generator=gen) * 2 - 1
    draws = draws / draws.norm(dim=1, keepdim=True)
    return draws[torch.linalg.cond(draws).argmin()]


w1, w2 = well_conditioned(2), well_conditioned(2)
x_toy = F.leaky_relu(s_toy @ w1.T, 0.2) @ w2.T + 0.05 * torch.randn(len(u_toy), 2, generator=gen)
x_scale = x_toy.std(0)
x_toy = (x_toy - x_toy.mean(0)) / x_scale
toy = compare(x_toy, u_toy, s_toy, code_size=2, noise=(0.05 / x_scale).mean().item())

# %%
# The four panels of Figure 1 of the paper: the sources, the observations, and the
# codes of the two models, each coordinate reordered and flipped to follow its source.
# The iVAE gives back the clusters of the sources with their axes; the VAE's code
# is a rotated and bent copy.
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
panels = (("sources $s$", s_toy), ("observations $x$", x_toy))
panels += (("iVAE code", toy["iVAE"].aligned()), ("VAE code", toy["VAE"].aligned()))
for ax, (title, points) in zip(axes, panels, strict=True):
    ax.scatter(*points[::4].T, c=u_toy[::4], cmap="tab10", s=2)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
plt.show()

# %%
# 2. A ball in small images
# -------------------------
# Each image, of 16 by 16 pixels, shows a ball, a Gaussian blob of standard deviation
# about one pixel, with noise of standard deviation 0.2 on every pixel. The factors are
# the ball's horizontal and vertical position, and :math:`u` is one of ten rooms, each
# with its own mean and spread of the position along each axis. The rooms overlap:
# where they do not, the code of each room could be flipped or swapped on its own
# without changing the likelihood. A VAE has no reason to choose the image's axes over
# any other pair of directions.
gen = torch.Generator().manual_seed(0)
SIDE, ROOMS, PER_ROOM, PIXEL_NOISE = 16, 10, 1000, 0.2
grid = torch.linspace(-1.6, 1.6, SIDE)
grid_y, grid_x = torch.meshgrid(grid, grid, indexing="ij")


def render(position: torch.Tensor) -> torch.Tensor:
    """Images of a ball at each (horizontal, vertical) position, flattened."""
    dx = grid_x - position[:, 0, None, None]
    dy = grid_y - position[:, 1, None, None]
    return torch.exp(-(dx**2 + dy**2) / (2 * 0.2**2)).flatten(1)


u_ball = torch.arange(ROOMS).repeat_interleave(PER_ROOM)
room_mean = (torch.rand(ROOMS, 2, generator=gen) * 2 - 1) * 0.5
room_std = torch.rand(ROOMS, 2, generator=gen) * 0.2 + 0.15
s_ball = room_mean[u_ball] + room_std[u_ball] * torch.randn(len(u_ball), 2, generator=gen)
x_ball = render(s_ball) + PIXEL_NOISE * torch.randn(len(u_ball), SIDE * SIDE, generator=gen)
ball = compare(x_ball, u_ball, s_ball, code_size=2, noise=PIXEL_NOISE)

# %%
# Walking along one coordinate of the code, from its 5 % to its 95 % quantile with the
# other at its median, and decoding, shows what each coordinate means.


def walk(result: Fit, factor: int, steps: int = 7) -> torch.Tensor:
    """Decoded images along the coordinate matched to a factor, in increasing order."""
    coord = result.order[factor]
    z = result.code.median(0).values.repeat(steps, 1)
    lo, hi = result.code[:, coord].quantile(torch.tensor([0.05, 0.95]))
    z[:, coord] = torch.linspace(lo, hi, steps)
    if result.sign[factor] < 0:
        z = z.flip(0)
    with torch.no_grad():
        return result.model.decoder(z).reshape(steps, SIDE, SIDE)


fig, axes = plt.subplots(4, 7, figsize=(7, 4.6))
for row, (name, factor) in enumerate(itertools.product(("iVAE", "VAE"), (0, 1))):
    for ax, image in zip(axes[row], walk(ball[name], factor), strict=True):
        ax.imshow(image, cmap="gray_r", origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[row, 0].set_ylabel(f"{name}\n{('horizontal', 'vertical')[factor]}", fontsize=8)
fig.tight_layout()
plt.show()

# %%
# The centre of the ball in each decoded image traces the direction of each
# coordinate. The coordinates of the iVAE move the ball along the axes of the image;
# those of the VAE move it along slanted directions, mixtures of both positions.
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6), sharex=True, sharey=True)
for ax, name in zip(axes, ("iVAE", "VAE"), strict=True):
    for factor in (0, 1):
        weight = walk(ball[name], factor, steps=21).clamp(min=0)
        weight = weight / weight.sum((-2, -1), keepdim=True)
        centre = torch.stack([(weight * grid_x).sum((-2, -1)), (weight * grid_y).sum((-2, -1))], -1)
        ax.plot(
            *centre.T,
            marker=".",
            label=f"coordinate of the {('horizontal', 'vertical')[factor]} position",
        )
    ax.set_title(name)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal position")
axes[0].set_ylabel("vertical position")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1))
plt.show()

# %%
# 3. Two voices, two microphones
# ------------------------------
# Two people talk in a room recorded by two microphones. The recording is cut into
# forty windows of 250 samples, and :math:`u` is the window. In each window each
# voice is either quiet or talks at a loudness of its own, so only the variance of
# the sources changes with :math:`u`: the iVAE then needs :math:`n + 1 = 3` windows
# that differ (Theorem 3 of the paper), and recovers the voices up to their order and
# an invertible transformation of each, which may be more than a change of sign. Each
# microphone hears a different mixture of the two voices and saturates when it is
# loud: :math:`x = 2 \tanh(A s / 2)`, plus noise of standard deviation 0.05.
gen = torch.Generator().manual_seed(0)
WINDOWS, PER_WINDOW = 40, 250
u_voice = torch.arange(WINDOWS).repeat_interleave(PER_WINDOW)
talking = torch.rand(WINDOWS, 2, generator=gen) < 0.5
loudness = torch.where(talking, 1 + 1.5 * torch.rand(WINDOWS, 2, generator=gen), 0.2)
s_voice = loudness[u_voice] * torch.randn(len(u_voice), 2, generator=gen)
mixing = torch.tensor([[1.0, 0.6], [0.5, 1.0]])
x_voice = 2 * torch.tanh(s_voice @ mixing.T / 2)
x_voice = x_voice + 0.05 * torch.randn(len(u_voice), 2, generator=gen)
mic_scale = x_voice.std(0)
x_voice = (x_voice - x_voice.mean(0)) / mic_scale
voice = compare(x_voice, u_voice, s_voice, code_size=2, noise=(0.05 / mic_scale).mean().item())

# %%
# The first ten windows, each signal scaled to a standard deviation of one: in blue the
# first voice, the first microphone and the coordinate matched to the first voice, in
# orange the second. Where only one person talks, both microphones carry that voice.
# The iVAE's coordinates are quiet where their voice is quiet; each coordinate of the
# VAE carries both voices.
span = slice(0, 10 * PER_WINDOW)
rows = (("voices $s$", s_voice), ("microphones $x$", x_voice))
rows += (("iVAE code", voice["iVAE"].aligned()), ("VAE code", voice["VAE"].aligned()))
fig, axes = plt.subplots(4, 1, figsize=(8, 6), sharex=True)
for ax, (title, signal) in zip(axes, rows, strict=True):
    signal = signal[span] / signal.std(0)
    ax.plot(signal[:, 0] + 4, linewidth=0.4)
    ax.plot(signal[:, 1] - 4, linewidth=0.4)
    for edge in range(PER_WINDOW, 10 * PER_WINDOW, PER_WINDOW):
        ax.axvline(edge, color="gray", linewidth=0.5)
    ax.set_yticks([])
    ax.set_ylabel(title, fontsize=8)
axes[-1].set_xlabel("time, in samples; the grey lines separate the windows")
fig.tight_layout()
plt.show()

# %%
# References
# ----------
#
# .. [1] Khemakhem, I., Kingma, D. P., Monti, R. P. and Hyvärinen, A. (2020).
#    Variational autoencoders and nonlinear ICA: a unifying framework. AISTATS.
#    :arxiv:`1907.04809`
# .. [2] Rolínek, M., Zietlow, D. and Martius, G. (2019). Variational autoencoders
#    pursue PCA directions (by accident). CVPR. :arxiv:`1812.06775`
