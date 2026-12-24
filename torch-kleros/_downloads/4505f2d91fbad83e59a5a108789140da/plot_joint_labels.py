"""
Tags that go together: an any-order joint head against independent labels
=========================================================================

Every item carries six yes-or-no tags. An item has one of three hidden styles, and each
style switches on its own set of tags; a tag disagrees with its style now and then. The
style depends on two features, but only through a probability, so for many items the
model cannot tell the style from the features alone, and the tags are correlated given
the features: if one tag of a style is on, the others of that style probably are too.

Two heads can predict the tags:

* :class:`kleros.layers.IndependentBernoulli` with ``event_shape=6`` gives each tag its
  own probability. Given the features the tags are independent, so it cannot say that
  they go together, and it cannot use the tags already known to predict the others.
* :class:`kleros.layers.AnyOrderCategorical` models the six tags jointly. It owns a
  small network that predicts every tag from the features and any subset of the other
  tags, trained by visiting the tags in a random order: the objective of any-order
  autoregressive and masked diffusion models.

A fifth of the training tags are missing, at random: both heads train on what is
observed, with a ``mask``. The data are simulated, so the true distribution is known.
"""

# %%
# Simulate the tags
# -----------------
import itertools

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)  # the joint head draws its own weights when it is built
E = 6
FLIP = 0.05  # a tag disagrees with its style with this probability
STYLES = torch.tensor(
    [[1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0], [1, 0, 0, 0, 1, 1]], dtype=torch.float64
)
DIRECTIONS = 2.5 * torch.tensor([[1.0, 0.0], [-0.5, 0.866], [-0.5, -0.866]])
ALL = torch.tensor(list(itertools.product((0.0, 1.0), repeat=E)), dtype=torch.float64)


def log_style(x: torch.Tensor) -> torch.Tensor:
    """log P(style | x), shape (n, 3)."""
    return torch.log_softmax(x.double() @ DIRECTIONS.double().T, -1)


def log_tags_given_style(y: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """log P(observed tags | style), shape (n, 3)."""
    agree = (y[:, None, :] == STYLES[None]).double()
    log_lik = agree * torch.log(torch.tensor(1 - FLIP)) + (1 - agree) * torch.log(
        torch.tensor(FLIP)
    )
    return (log_lik * observed[:, None, :]).sum(-1)


def true_log_prob(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    every = torch.ones_like(y, dtype=torch.bool)
    return torch.logsumexp(log_style(x) + log_tags_given_style(y, every), -1)


def true_conditional(x: torch.Tensor, y: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """P(tag i = 1 | x, the observed tags), shape (n, E)."""
    post = torch.softmax(log_style(x) + log_tags_given_style(y, observed), -1)
    on = STYLES * (1 - FLIP) + (1 - STYLES) * FLIP
    return post @ on


def simulate(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, 2, generator=g)
    style = torch.multinomial(log_style(x).exp(), 1, generator=g)[:, 0]
    flips = (torch.rand(n, E, generator=g) < FLIP).double()
    return x, (STYLES[style] + flips) % 2


g = torch.Generator().manual_seed(0)
x_train, y_train = simulate(20_000, g)
x_test, y_test = simulate(10_000, g)
y_train = y_train.float()
missing = torch.rand(y_train.shape, generator=g) < 0.2
y_train[missing] = float("nan")
mask_train = ~missing
print(f"training tags observed: {float(mask_train.float().mean()):.3f}")

# %%
# One network, two heads
# ----------------------
# The same network and training for both: 3,000 Adam steps of 512 items. The joint
# head sits in the model, so the optimiser trains its own weights too. ``NLLLoss``
# visits the observed tags of each item in a random order while the model is in
# training mode; ``model.eval()`` makes it the exact NLL in the order of the tags.


def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    torch.manual_seed(0)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(3000):
        batch = torch.randint(len(y_train), (512,))
        optimizer.zero_grad()
        params = model(x_train[batch])
        loss_fn(params, y_train[batch], mask=mask_train[batch]).backward()
        optimizer.step()
    return model.eval()


independent = kleros.layers.IndependentBernoulli(event_shape=E)
joint = kleros.layers.AnyOrderCategorical(event_shape=E, num_categories=2, hidden_size=64)
models = {"independent": fit(independent), "any-order": fit(joint)}
heads = {"independent": independent, "any-order": joint}

# %%
# Test NLL of the whole tag vector
# --------------------------------
# In nats per item. The true model's NLL is the entropy of the data, the floor.
with torch.no_grad():
    print(f"{'true model':>12}: {float(-true_log_prob(x_test, y_test).mean()):.3f}")
    for name, model in models.items():
        nll = heads[name].nll(model(x_test), y_test.float()).mean()
        print(f"{name:>12}: {float(nll):.3f}")

# %%
# The independent head pays for every combination of tags that its product of
# probabilities spreads mass over; the joint head comes close to the floor.
#
# Filling in the missing tags
# ---------------------------
# Now some tags of each test item are known, and the others are predicted: one pass of
# ``joint.conditional_probs(params, y, observed)``. The independent head can only repeat
# its probabilities given the features. The score is the log loss of each unknown tag,
# for 0 to 5 known tags chosen at random.


def fill_in_loss(known: int, seed: int = 1) -> dict[str, float]:
    gen = torch.Generator().manual_seed(seed)
    rank = torch.rand(y_test.shape, generator=gen).argsort(-1).argsort(-1)
    observed = rank < known
    y_obs = torch.where(observed, y_test, torch.full_like(y_test, float("nan"))).float()
    probs = {"true model": true_conditional(x_test, y_test, observed).float()}
    with torch.no_grad():
        probs["independent"] = torch.sigmoid(models["independent"](x_test)["logits"])
        params = models["any-order"](x_test)
        probs["any-order"] = joint.conditional_probs(params, y_obs, observed)[..., 1]
    target = y_test.float()
    out = {}
    for name, p in probs.items():
        p = p.clamp(1e-7, 1 - 1e-7)
        loss = -(target * p.log() + (1 - target) * (1 - p).log())
        out[name] = float(loss[~observed].mean())
    return out


losses = {k: fill_in_loss(k) for k in range(E)}
for k in (0, 2, 4):
    print(f"{k} known tags:", {name: round(v, 3) for name, v in losses[k].items()})

# %%
# With no tag known, both heads predict from the features alone and score alike. Each
# known tag tells the joint head more about the style, and its loss falls towards the
# true model's; the independent head's stays where it was.
#
# Samples that make sense
# -----------------------
# One draw of the six tags per test item. A draw that equals one style's tags exactly is
# a coherent item; the true model draws one with the probability below.
with torch.no_grad():
    exact = torch.stack([true_log_prob(x_test, s.expand(len(x_test), E)) for s in STYLES])
    print(f"{'true model':>12}: {float(exact.exp().sum(0).mean()):.3f}")
    for name, model in models.items():
        draw = heads[name].sample(model(x_test), generator=torch.Generator().manual_seed(2))
        coherent = (draw.double()[:, None, :] == STYLES[None]).all(-1).any(-1)
        print(f"{name:>12}: {float(coherent.double().mean()):.3f}")

# %%
# The independent head draws each tag on its own coin, so its draws mix the tags of
# different styles; the joint head draws them one after another, each given the ones
# before, and its share of coherent draws is close to the true model's.
#
# The joint distribution of one item
# ----------------------------------
# For an item at ``x = (0, 0)`` the three styles are equally likely. Its eight most
# probable tag vectors under the true model, against both heads; and the fill-in loss
# by the number of known tags.
x0 = torch.zeros(len(ALL), 2)
with torch.no_grad():
    mass = {"true model": true_log_prob(x0, ALL).exp()}
    for name, model in models.items():  # nll sums the independent head's tags
        mass[name] = torch.exp(-heads[name].nll(model(x0.float()), ALL.float()))
top = mass["true model"].argsort(descending=True)[:8]
labels = ["".join(str(int(v)) for v in ALL[i]) for i in top]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
width = 0.27
for j, (name, color) in enumerate(zip(mass, ("0.6", "C1", "C0"), strict=True)):
    axes[0].bar(torch.arange(8) + (j - 1) * width, mass[name][top], width, color=color, label=name)
axes[0].set_xticks(range(8), labels, rotation=45, fontsize=8)
axes[0].set_xlabel("tags 1 to 6")
axes[0].set_ylabel("probability at x = (0, 0)")
axes[0].legend(fontsize=8)
for name, style in zip(losses[0], ("k--", "C1o-", "C0s-"), strict=True):
    axes[1].plot(range(E), [losses[k][name] for k in range(E)], style, label=name)
axes[1].set_xlabel("known tags")
axes[1].set_ylabel("log loss of each unknown tag")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %%
# The joint head serves like any other head: ``export_onnx`` exports ``probs`` (each
# tag with nothing known) and samples from uniform noise, the six passes of its network
# unrolled in the graph. ``conditional_probs`` is a method of plain tensor operations,
# so a module that wraps it exports too.
