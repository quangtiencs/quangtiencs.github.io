"""
Correlated targets: independent against multivariate normal
===========================================================

Two neighbouring sensors read the same quantity with noise that is correlated, and the
correlation changes with the operating point. An independent normal head fits each
reading well but ignores the correlation, so any quantity that combines the two readings,
such as their difference, gets the wrong uncertainty. The multivariate normal head
:class:`kleros.layers.MultivariateNormalTriL` learns the full covariance through its
Cholesky factor. For long vectors, such as a daily load profile,
:class:`kleros.layers.MultivariateNormalLowRank` captures the main correlations with far
fewer raw features.
"""

# %%
# Two readings with input-dependent correlation
# ---------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 2 - 1
    rho = 0.9 * torch.tanh(2 * x[:, 0])  # from -0.9 to 0.9
    sigma = torch.stack([0.5 + 0.3 * x[:, 0], torch.full((n,), 0.6)], -1)
    z1, z2 = torch.randn(n), torch.randn(n)
    noise = torch.stack([z1, rho * z1 + torch.sqrt(1 - rho**2) * z2], -1) * sigma
    signal = torch.cat([torch.sin(3 * x), torch.sin(3 * x) + 0.5], -1)
    return x, signal + noise


x_train, y_train = make_data(6000)
x_test, y_test = make_data(6000)


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
    head.estimate_target_stats_(y)
    model = nn.Sequential(
        nn.Linear(1, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(1500):
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Independent normal": kleros.layers.IndependentNormal(event_shape=2),
    "Multivariate normal": kleros.layers.MultivariateNormalTriL(event_shape=2),
}
models = {name: fit(head, x_train, y_train) for name, head in heads.items()}

# %%
# Joint test NLL and the interval of the difference
# -------------------------------------------------
# The 90 % interval of ``y[0] - y[1]`` comes from joint samples. It is only right when
# the head knows the correlation; averaged over all inputs the errors cancel, so the
# coverage is reported where the correlation is strongly negative and strongly positive.
negative, positive = x_test[:, 0] < -0.5, x_test[:, 0] > 0.5
print(f"{'head':20} {'test NLL':>9} {'coverage, rho < -0.7':>21} {'rho > 0.7':>10}")
widths = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        samples = head.sample(params, (400,))
        diff = samples[..., 0] - samples[..., 1]
        lo, hi = torch.quantile(diff, torch.tensor([0.05, 0.95]), dim=0)
        true_diff = y_test[:, 0] - y_test[:, 1]
        covered = ((true_diff >= lo) & (true_diff <= hi)).float()
        widths[name] = hi - lo
        print(
            f"{name:20} {nll:9.3f} {covered[negative].mean():21.3f} "
            f"{covered[positive].mean():10.3f}"
        )

# %%
# Width of the interval against the input
# ---------------------------------------
# Where the readings are positively correlated their difference is precise; where they are
# negatively correlated it is not. The independent head cannot tell the two apart.
order = x_test[:, 0].argsort()
fig, ax = plt.subplots(figsize=(6, 3.6))
for name, width in widths.items():
    ax.plot(x_test[order, 0], width[order], label=name)
ax.set_xlabel("input x (correlation grows from -0.9 to 0.9)")
ax.set_ylabel("width of the 90% interval of y0 - y1")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# A long vector: daily load profiles
# ----------------------------------
# A day has 24 hourly readings. The whole day shifts up or down and the evening peak moves
# with it: two shared factors plus small hourly noise. The full covariance needs
# ``24 + 300`` raw features; a rank-2 factor needs ``24 * 4``.
hours = torch.arange(24.0)
shape = torch.stack([torch.ones(24), torch.exp(-0.5 * ((hours - 19) / 2.5) ** 2)], -1)


def make_profiles(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 2 - 1  # outdoor temperature, scaled
    base = 1 + 0.3 * torch.sin(2 * torch.pi * hours / 24) + 0.4 * x * shape[:, 1]
    factors = torch.randn(n, 2) * torch.tensor([0.3, 0.4]) * (1 + 0.5 * x)
    return x, base + factors @ shape.T + 0.05 * torch.randn(n, 24)


p_train, q_train = make_profiles(6000)
p_test, q_test = make_profiles(6000)
profile_heads = {
    "Independent normal": kleros.layers.IndependentNormal(event_shape=24),
    "Low rank, R = 2": kleros.layers.MultivariateNormalLowRank(event_shape=24, rank=2),
    "Full covariance": kleros.layers.MultivariateNormalTriL(event_shape=24),
}
profile_models = {name: fit(head, p_train, q_train) for name, head in profile_heads.items()}

print(f"{'head':20} {'input_size':>10} {'test NLL':>9} {'90% coverage of the daily total':>32}")
with torch.no_grad():
    for name, model in profile_models.items():
        head, params = profile_heads[name], model(p_test)
        nll = kleros.losses.NLLLoss(head)(params, q_test)
        total = head.sample(params, (400,)).sum(-1)
        lo, hi = torch.quantile(total, torch.tensor([0.05, 0.95]), dim=0)
        covered = ((q_test.sum(-1) >= lo) & (q_test.sum(-1) <= hi)).float().mean()
        print(f"{name:20} {head.input_size:10d} {nll:9.3f} {covered:32.3f}")

# %%
# The low-rank head recovers the correlation between hours
# --------------------------------------------------------
with torch.no_grad():
    head = profile_heads["Low rank, R = 2"]
    cov = head.to_torch(profile_models["Low rank, R = 2"](torch.zeros(1, 1))).covariance_matrix[0]
true_cov = shape @ torch.diag(torch.tensor([0.3, 0.4]) ** 2) @ shape.T + 0.05**2 * torch.eye(24)
fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
for ax, c, title in ((axes[0], true_cov, "true"), (axes[1], cov, "low rank, R = 2")):
    sd = c.diagonal().sqrt()
    ax.imshow(c / sd[:, None] / sd[None, :], vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_title(f"correlation, {title}", fontsize=9)
    ax.set_xlabel("hour")
axes[0].set_ylabel("hour")
fig.tight_layout()
plt.show()
