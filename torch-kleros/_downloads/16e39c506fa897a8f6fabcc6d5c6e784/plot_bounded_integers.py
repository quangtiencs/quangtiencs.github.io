"""
Scores out of 100: a discretized logistic mixture against label and count heads
===============================================================================

An exam is marked out of 100. Two kinds of students sit it: those who have mastered the
material score in the high eighties and often hit the ceiling of 100, the others spread
around the fifties. Which kind a student is depends on two features, and only through a
probability, so for many students the predicted score has two modes. The score is a
whole number between 0 and 100, and the distance between scores means something: 99 is
close to 100, far from 40.

Four heads can model such a target:

* :class:`kleros.layers.IndependentMixtureDiscretizedLogistic` puts on each score the
  mass of its unit cell under a mixture of logistic components, and the tails beyond 0
  and 100 on the end scores. Three components need nine outputs.
* :class:`kleros.layers.IndependentCategorical` learns one logit per score, 101 outputs,
  each score from its own examples.
* :class:`kleros.layers.IndependentOrdinalLogistic` keeps the order with one location
  per student and cutpoints shared by every row: the shape of the distribution is the
  same for every student, only shifted.
* :class:`kleros.layers.IndependentBetaBinomial` counts 100 trials with a success
  probability that varies between students of the same features: one mode, or a U.

The data are simulated, so the true distribution of every score is known and the test
NLL of the true model is the floor that no head can beat.
"""

# %%
# Simulate the scores
# -------------------
# A student masters the material with probability ``sigmoid(3 x0)``. A latent score is
# normal, N(88 + 6 x1, 7) for those who do and N(55 + 10 x1, 12) for the others; the mark
# is the latent score rounded and clipped to 0, ..., 100, so the ceiling collects the
# mass above 100.
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

LOW, HIGH = 0, 100
SCORES = torch.arange(LOW, HIGH + 1, dtype=torch.float64)


def components(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weights, means and standard deviations of the two latent normals, each (n, 2)."""
    master = torch.sigmoid(3 * x[:, 0])
    w = torch.stack([master, 1 - master], 1)
    mu = torch.stack([88 + 6 * x[:, 1], 55 + 10 * x[:, 1]], 1)
    sd = torch.tensor([7.0, 12.0]).expand_as(mu)
    return w, mu, sd


def true_probs(x: torch.Tensor) -> torch.Tensor:
    """P(score = k) for k = 0, ..., 100, shape (n, 101), in float64."""
    w, mu, sd = (t.double() for t in components(x))
    upper = torch.cat([SCORES[:-1] + 0.5, torch.tensor([torch.inf], dtype=torch.float64)])
    cdf = torch.special.ndtr((upper[None, None, :] - mu[..., None]) / sd[..., None])
    cdf = (w[..., None] * cdf).sum(1)
    return torch.diff(cdf, prepend=torch.zeros_like(cdf[:, :1]), dim=1)


def simulate(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = 2 * torch.rand(n, 2, generator=g) - 1
    w, mu, sd = components(x)
    kind = (torch.rand(n, generator=g) > w[:, 0]).long()
    pick = kind[:, None]
    latent = mu.gather(1, pick)[:, 0] + sd.gather(1, pick)[:, 0] * torch.randn(n, generator=g)
    return x, torch.clamp(torch.round(latent), LOW, HIGH)


g = torch.Generator().manual_seed(0)
x_train, y_train = simulate(3000, g)
x_test, y_test = simulate(5000, g)
print(f"training students at the ceiling: {float((y_train == HIGH).float().mean()):.3f}")


# %%
# One network, four heads
# -----------------------
# Every head gets the same network and the same training: 3,000 Adam steps of 256 rows.
# The mixture standardises its locations with the mean and spread of the training
# scores, the ordinal head starts its cutpoints at the training shares of each score.
def make_head(name: str) -> kleros.layers.DistributionHead:
    if name == "discretized logistic":
        head = kleros.layers.IndependentMixtureDiscretizedLogistic(
            num_components=3, low=LOW, high=HIGH
        )
        return head.estimate_target_stats_(y_train)
    if name == "categorical":
        return kleros.layers.IndependentCategorical(num_categories=HIGH + 1)
    if name == "ordinal":
        head = kleros.layers.IndependentOrdinalLogistic(num_categories=HIGH + 1)
        return head.estimate_class_cutpoints_(y_train)
    return kleros.layers.IndependentBetaBinomial(total_count=float(HIGH))


def fit(name: str) -> tuple[nn.Module, kleros.layers.DistributionHead]:
    head = make_head(name)
    torch.manual_seed(0)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(3000):
        batch = torch.randint(len(y_train), (256,))
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
    return model.eval(), head


names = ["discretized logistic", "categorical", "ordinal", "beta-binomial"]
fitted = {name: fit(name) for name in names}

# %%
# Test NLL
# --------
# Every head gives the probability of each whole score, so the NLLs are comparable, in
# nats per student. The true model's NLL is the entropy of the data.
true_nll = -true_probs(x_test).gather(1, y_test.long()[:, None]).log().mean()
print(f"{'true model':>22}: {float(true_nll):.3f}")
nll = {}
with torch.no_grad():
    for name, (model, head) in fitted.items():
        nll[name] = float(head.nll(model(x_test), y_test).mean())
        print(f"{name:>22}: {nll[name]:.3f}")

# %%
# The mixture's test NLL is the lowest of the four, the closest to the true model's;
# the ordinal, beta-binomial and categorical heads follow. The categorical head spreads
# each score's probability from too few examples, the ordinal head cannot change the
# shape of the distribution from one student to the next, and the beta-binomial head
# has one mode where the scores have two.
#
# Two students
# ------------
# A student who probably masters the material, near the ceiling, and one whose kind is
# uncertain: two modes.
students = torch.tensor([[0.9, 0.8], [0.0, 0.0]])
truth = true_probs(students)


def probs_of(name: str, rows: torch.Tensor) -> torch.Tensor:
    model, head = fitted[name]
    params = model(rows)
    wide = {k: v[:, None].expand(-1, HIGH + 1, *v.shape[1:]) for k, v in params.items()}
    scores = SCORES.float().expand(len(rows), -1)
    return head.log_prob(wide, scores).exp()


titles = ("likely masters (x = 0.9, 0.8)", "uncertain (x = 0, 0)")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
with torch.no_grad():
    for i, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.bar(SCORES, truth[i], width=1.0, color="0.85", label="true")
        for name, style in zip(names, ("C0-", "C1:", "C2--", "C3-."), strict=True):
            ax.plot(SCORES, probs_of(name, students[i : i + 1])[0], style, lw=1.4, label=name)
        ax.set_title(title)
        ax.set_xlabel("score")
axes[0].set_ylabel("probability")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %%
# Distances make tail risk meaningful
# -----------------------------------
# Because scores have a distance, the mixture serves the mean, the standard deviation
# and the conditional value at risk: ``lower_cvar(params, 0.1)`` is the mean of the
# lowest tenth of the predicted scores, a "bad day" score. The ordinal head serves no
# mean and the categorical head no order.
model, head = fitted["discretized logistic"]
with torch.no_grad():
    params = model(students)
    print("mean:", [round(v, 1) for v in head.mean(params).tolist()])
    print("p10, p50, p90:", head.quantiles(params, (0.1, 0.5, 0.9)).tolist())
    print("lower CVaR 10 %:", [round(v, 1) for v in head.lower_cvar(params, 0.1).tolist()])
    at_ceiling = head.pdf(params, torch.full((2,), float(HIGH)))
    print("P(score = 100):", [round(v, 3) for v in at_ceiling.tolist()])
print("true P(score = 100):", [round(v, 3) for v in truth[:, -1].tolist()])
