"""
Out-of-distribution scores: variational classification heads
=============================================================

A softmax classifier is confident far from its training data: its logits grow with the
distance, so its maximum probability ranks out-of-distribution inputs as safe. This example
compares three heads on three classes in the plane, with out-of-distribution points both
outside the data and in the hole between the classes:

* :class:`~kleros.layers.IndependentCategorical`, a plain softmax;
* :class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical`, whose logits
  have a posterior: its epistemic standard deviation grows away from the training features;
* :class:`~kleros.layers.VariationalGenerativeClassificationCategorical`, which models the
  features of each class as a Gaussian. Its feature density, fitted after training with
  :meth:`~kleros.layers.VariationalGenerativeClassificationCategorical.estimate_feature_density_`,
  is low wherever no class is.
"""

# %%
# Three classes, and two kinds of out-of-distribution points
# ----------------------------------------------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
K, n = 3, 1500


def blobs(count: int) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.randint(0, K, (count,))
    angle = 2 * math.pi * y / K
    centre = torch.stack([3 * torch.cos(angle), 3 * torch.sin(angle)], -1)
    return centre + 0.8 * torch.randn(count, 2), y


def ring(count: int, low: float, high: float) -> torch.Tensor:
    r = low + (high - low) * torch.rand(count).sqrt()
    a = 2 * math.pi * torch.rand(count)
    return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)


x_train, y_train = blobs(n)
x_test, y_test = blobs(n)
outside, between = ring(n, 7.0, 10.0), ring(n, 0.0, 0.8)


def body() -> nn.Sequential:
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())


# %%
# Train the three heads
# ---------------------
plain_head = kleros.layers.IndependentCategorical(num_categories=K)
plain = nn.Sequential(body(), nn.Linear(64, plain_head.input_size), plain_head)
disc = kleros.layers.VariationalDiscriminativeClassificationCategorical(
    in_features=64, num_categories=K
)
disc_model = nn.Sequential(body(), disc)
gen = kleros.layers.VariationalGenerativeClassificationCategorical(in_features=64, num_categories=K)
gen_body = body()
gen_model = nn.Sequential(gen_body, gen)


def fit(model: nn.Module, loss_fn: nn.Module, steps: int = 1500) -> nn.Module:
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


fit(plain, kleros.losses.NLLLoss(plain_head))
fit(disc_model, kleros.losses.ELBOLoss(disc, disc_model, num_train=n))
fit(gen_model, kleros.losses.ELBOLoss(gen, gen_model, num_train=n))
with torch.no_grad():  # the density of the training features, fitted after training
    gen.estimate_feature_density_([(gen_body(x_train), y_train)])

# %%
# Accuracy and out-of-distribution scores
# ---------------------------------------
# A score is good when it is higher on the test data than on the out-of-distribution points:
# the AUROC is the probability that it ranks a random test point above a random outlier.


def auroc(inside: torch.Tensor, out: torch.Tensor) -> float:
    # ties count one half: a softmax probability saturates at exactly 1 in float32
    above = (inside[:, None] > out[None, :]).double() + 0.5 * (inside[:, None] == out[None, :])
    return float(above.mean())


def scores(x: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        p_plain, p_disc, p_gen = plain(x), disc_model(x), gen_model(x)
        return {
            "plain softmax, max prob": plain_head.probs(p_plain).max(-1).values,
            "discriminative, max prob": disc.probs(p_disc).max(-1).values,
            "discriminative, -epistemic std": -disc.epistemic_stddev(p_disc),
            "generative, max prob": gen.probs(p_gen).max(-1).values,
            "generative, feature density": gen.feature_log_density(p_gen),
        }


with torch.no_grad():
    accuracy = {
        "plain": float((plain_head.mode(plain(x_test)) == y_test).double().mean()),
        "discriminative": float((disc.mode(disc_model(x_test)) == y_test).double().mean()),
        "generative": float((gen.mode(gen_model(x_test)) == y_test).double().mean()),
    }
print("test accuracy:", {k: round(v, 3) for k, v in accuracy.items()})
inside, out1, out2 = scores(x_test), scores(outside), scores(between)
for name in inside:
    print(
        f"{name:32s} AUROC outside {auroc(inside[name], out1[name]):.3f}, "
        f"between {auroc(inside[name], out2[name]):.3f}"
    )

# %%
# The scores over the plane
# -------------------------
# The three scores have different units, and the log density spans millions of nats
# across the plane, so each point is coloured by its rank instead: the share of test
# points whose score is lower, ties counting one half. That is what the AUROC compares,
# on one scale for all three panels: 0 means less in-distribution than every test point.
grid = torch.stack(
    torch.meshgrid(torch.linspace(-10, 10, 161), torch.linspace(-10, 10, 161), indexing="xy"), -1
)
s = scores(grid.reshape(-1, 2))
panels = (
    ("plain softmax, max prob", "plain softmax: max probability"),
    ("discriminative, -epistemic std", "discriminative: −epistemic std"),
    ("generative, feature density", "generative: feature log density"),
)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (key, title) in zip(axes, panels, strict=True):
    below = (inside[key][None, :] < s[key][:, None]).double()
    rank = (below + 0.5 * (inside[key][None, :] == s[key][:, None])).mean(-1)
    image = ax.imshow(
        rank.reshape(161, 161),
        origin="lower",
        extent=(-10, 10, -10, 10),
        cmap="viridis",
        vmin=0,
        vmax=1,
    )
    ax.scatter(*x_train[::5].T, c=y_train[::5], s=2, cmap="Set1")
    ax.set_title(title, fontsize=9)
    fig.colorbar(image, ax=ax, shrink=0.8, label="share of test points below")
fig.tight_layout()
plt.show()

# %%
# All three heads classify the test data equally well (accuracy 0.999). The plain
# softmax gives most test points and every point outside the data the same maximum
# probability, exactly 1 in float32, so it cannot tell them apart (AUROC 0.51, chance);
# it is unsure in the hole between the classes only because the hole lies on its decision
# boundaries. Both variational heads detect the points outside the data with their own
# score (AUROC 1.00), and here both detect the hole as well: 0.97 for the discriminative
# epistemic standard deviation, 1.00 for the generative feature density. The figure shows
# the difference in shape: the feature density is high only on the three classes, the
# epistemic standard deviation stays high along wedges that leave them.
#
# The two scores measure different things. The epistemic standard deviation is the distance
# from one ellipsoid around all the training features, smallest near their centre, so it
# can miss points inside the hull of the data: on the same task with 16 features instead of
# 64, design 0002 (P6f) measured an AUROC of 0.005 there, and the export warns below 64.
# The feature density is a mixture with one Gaussian per class, low wherever no class is.
# It is fitted after training, by maximum likelihood; the trained ``logsumexp`` of the
# logits is not a density, because conditional training places the class means where they
# separate the classes.
