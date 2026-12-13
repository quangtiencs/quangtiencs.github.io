"""
Two modes: normal against a mixture of normals
==============================================

For each input the target lies on one of two branches. A normal head can only put its mass
between them, where no data lies. A mixture head with two components puts one component on
each branch.
"""

# %%
# Data on two branches
# --------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 4 - 2
    branch = torch.where(torch.rand(n, 1) < 0.5, -1.0, 1.0)
    return x, branch * (1 + 0.5 * x) + 0.15 * torch.randn(n, 1)


x_train, y_train = make_data(3000)
x_test, y_test = make_data(3000)


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(32, head.input_size)
    model = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(1500):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Normal": kleros.layers.IndependentNormal(event_shape=1),
    "Mixture, K = 2": kleros.layers.IndependentMixtureNormal(event_shape=1, num_components=2),
}
models = {name: fit(head) for name, head in heads.items()}

with torch.no_grad():
    for name, model in models.items():
        nll = kleros.losses.NLLLoss(heads[name])(model(x_test), y_test)
        print(f"{name:15} test NLL {nll:.3f}")

# %%
# Samples from each fitted head
# -----------------------------
# The mixture reproduces both branches; the normal head fills the gap between them.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
with torch.no_grad():
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        samples = heads[name].sample(
            model(x_test[:1000]), generator=torch.Generator().manual_seed(1)
        )
        ax.scatter(x_test[:1000], y_test[:1000], s=2, color="0.6", label="test data")
        ax.scatter(x_test[:1000], samples, s=2, label="samples")
        ax.set_title(name)
        ax.set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=8, markerscale=4)
fig.tight_layout()
plt.show()
