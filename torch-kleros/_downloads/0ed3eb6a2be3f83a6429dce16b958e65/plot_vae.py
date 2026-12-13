"""
Variational autoencoder with a distribution head
================================================

A variational autoencoder (VAE) has two distributions: the encoder's posterior of a latent
code :math:`z`, and the decoder's likelihood of the data :math:`x` given :math:`z`. Both are
Kleros heads. The encoder ends in :class:`kleros.layers.IndependentNormal`, whose
:meth:`~kleros.layers.DistributionHead.kl_divergence` against the prior :math:`N(0, I)` is
closed form, and its ``rsample`` gives reparameterised codes. The decoder ends in a head for
the data. Here the noise of the data depends on where it lies, so a decoder with a learned
scale is compared with the usual squared-error decoder, a normal of fixed scale.
"""

# %%
# Data on a curve, with noise that grows along it
# -----------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
N, D, LATENT = 6000, 8, 2


def make_data(n: int) -> torch.Tensor:
    t = torch.rand(n, 1) * 3 - 1.5  # position along the curve
    freq = torch.arange(1, D + 1) / 2
    signal = torch.cat([torch.sin(freq[: D // 2] * t), torch.cos(freq[D // 2 :] * t)], -1)
    noise_scale = 0.03 + 0.25 * (t + 1.5) / 3  # from 0.03 to 0.28
    return 3 * signal + noise_scale * torch.randn(n, D)


x_train, x_test = make_data(N), make_data(N)


# %%
# Encoder, decoder and the negative ELBO
# --------------------------------------
# The latent head has no observed target, so it takes no ``estimate_target_stats_``: the prior
# fixes the scale of :math:`z`. The decoder's head models the observed :math:`x`.
class FixedScaleDecoder(nn.Module):
    """The squared-error decoder: a normal whose scale is the standard deviation of x."""

    def __init__(self) -> None:
        super().__init__()
        self.mean = nn.Sequential(nn.Linear(LATENT, 64), nn.SiLU(), nn.Linear(64, D))
        self.register_buffer("scale", x_train.std(0))

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        loc = self.mean(z)
        return {"loc": loc, "scale": self.scale.expand_as(loc)}  # head methods take any params


def build(learned_scale: bool) -> tuple[nn.Module, nn.Module, kleros.layers.DistributionHead]:
    latent = kleros.layers.IndependentNormal(event_shape=LATENT)
    encoder = nn.Sequential(nn.Linear(D, 64), nn.SiLU(), nn.Linear(64, latent.input_size), latent)
    data_head = kleros.layers.IndependentNormal(event_shape=D).estimate_target_stats_(x_train)
    if learned_scale:
        proj = nn.Linear(64, data_head.input_size)
        decoder = nn.Sequential(nn.Linear(LATENT, 64), nn.SiLU(), proj, data_head)
    else:
        decoder = FixedScaleDecoder()
    return encoder, decoder, data_head


def negative_elbo(encoder, decoder, data_head, x: torch.Tensor) -> torch.Tensor:
    q = encoder(x)
    latent = encoder[-1]
    prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
    z = latent.rsample(q)
    nll = kleros.losses.NLLLoss(data_head)(decoder(z), x)
    return nll + latent.kl_divergence(q, prior).sum(-1).mean()


models = {}
for name, learned in (("Squared error (fixed scale)", False), ("Learned scale", True)):
    encoder, decoder, data_head = build(learned)
    optimizer = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=3e-3)
    for _ in range(1500):
        idx = torch.randint(0, N, (256,))
        optimizer.zero_grad()
        negative_elbo(encoder, decoder, data_head, x_train[idx]).backward()
        optimizer.step()
    models[name] = (encoder, decoder, data_head)

# %%
# Test ELBO and the coverage of reconstruction intervals
# ------------------------------------------------------
# Each test point is encoded at its posterior mean and decoded; the 90 % interval of the
# decoder's distribution should contain the observed value 90 % of the time.
print(f"{'decoder':28} {'test -ELBO':>10} {'90% coverage':>13}")
coverage_by_position = {}
t_order = None
with torch.no_grad():
    for name, (encoder, decoder, data_head) in models.items():
        loss = negative_elbo(encoder, decoder, data_head, x_test)
        p = decoder(encoder(x_test)["loc"])
        lo, hi = data_head.quantiles(p, (0.05, 0.95)).unbind(-1)
        inside = ((x_test >= lo) & (x_test <= hi)).float()
        coverage_by_position[name] = inside.mean(-1)
        print(f"{name:28} {loss:10.3f} {inside.mean():13.3f}")

# %%
# Sampling new data, and the posterior of one code
# ------------------------------------------------
encoder, decoder, data_head = models["Learned scale"]
with torch.no_grad():
    z = torch.randn(5, LATENT)  # from the prior
    generated = data_head.sample(decoder(z))
    q = encoder(x_test[:1])
    band = encoder[-1].quantiles(q, (0.05, 0.95))
print("generated:", tuple(generated.shape), "posterior 90% interval of z:", band[0].tolist())

# %%
# Coverage along the curve
# ------------------------
# The fixed-scale decoder is far too wide where the data is precise, and the learned
# scale follows the noise.
with torch.no_grad():
    noise_rank = (x_test - decoder(encoder(x_test)["loc"])["loc"]).abs().mean(-1).argsort()
fig, ax = plt.subplots(figsize=(6, 3.4))
window = 400
for name, cov in coverage_by_position.items():
    smooth = cov[noise_rank].unfold(0, window, window // 4).mean(-1)
    ax.plot(torch.linspace(0, 1, smooth.numel()), smooth, label=name)
ax.axhline(0.9, color="black", linewidth=0.8, linestyle="--")
ax.set_xlabel("test points, from least to most noisy")
ax.set_ylabel("coverage of the 90% interval")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
