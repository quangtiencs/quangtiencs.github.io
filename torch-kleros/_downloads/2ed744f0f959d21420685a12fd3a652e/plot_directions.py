"""
Directions on the sphere: von Mises-Fisher against power spherical
==================================================================

Surface normals, 3-D wind and normalised embeddings are unit vectors. Both
:class:`kleros.layers.VonMisesFisher` and :class:`kleros.layers.PowerSpherical` model
them with a mean direction and a concentration, and look alike near the mean direction.
They differ opposite it: the von Mises-Fisher density stays positive there, the power
spherical density falls to 0. Sensors and estimators of normals often flip a few
directions (a normal and its negative describe the same plane), so the training targets
here hold 3 % flipped vectors. They cost the von Mises-Fisher head a finite loss, but
pull the power spherical head far from the data: use it for latent directions, where
its ``rsample`` matters, rather than as the likelihood of observed ones.
"""

# %%
# Directions with a few flipped vectors
# -------------------------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
truth = kleros.layers.VonMisesFisher(event_shape=3)


def make_data(n: int, flipped: float) -> tuple[torch.Tensor, ...]:
    x = torch.rand(n, 2) * 2 - 1
    loc = torch.stack([torch.cos(math.pi * x[:, 0]), torch.sin(math.pi * x[:, 0]), x[:, 1]], -1)
    loc = loc / loc.norm(dim=-1, keepdim=True)
    concentration = 20 + 40 * (x[:, 1] + 1)  # from 20 to 100
    y = truth.sample({"loc": loc, "concentration": concentration})
    flip = torch.rand(n) < flipped
    return x, torch.where(flip[:, None], -y, y), loc


x_train, y_train, _ = make_data(6000, flipped=0.03)
x_test, y_test, loc_test = make_data(4000, flipped=0.0)


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    model = nn.Sequential(
        nn.Linear(2, 64),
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
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "von Mises-Fisher": kleros.layers.VonMisesFisher(event_shape=3),
    "power spherical": kleros.layers.PowerSpherical(event_shape=3),
}
models = {name: fit(head) for name, head in heads.items()}


# %%
# Error of the predicted mean direction
# -------------------------------------
# The angle between the predicted ``loc`` and the true mean direction, in degrees, on test
# inputs.
errors = {}
print(f"{'head':18} {'mean angular error':>19} {'median concentration':>21}")
with torch.no_grad():
    for name, model in models.items():
        params = model(x_test)
        cosine = (params["loc"] * loc_test).sum(-1).clamp(-1, 1)
        errors[name] = torch.rad2deg(torch.acos(cosine))
        kappa = params["concentration"].median()
        print(f"{name:18} {errors[name].mean():19.2f} {kappa:21.1f}")

# %%
# The flipped targets pull the power spherical mean direction far from the data (17
# degrees on average here), while the von Mises-Fisher head stays within a degree.
fig, ax = plt.subplots(figsize=(6, 3.4))
bins = torch.logspace(-2, 2.3, 60)
for name, err in errors.items():
    ax.hist(err.clamp(min=1e-2), bins=bins.numpy(), alpha=0.6, label=name)
ax.set_xscale("log")
ax.set_xlabel("angle between predicted and true mean direction (degrees)")
ax.set_ylabel("test inputs")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
