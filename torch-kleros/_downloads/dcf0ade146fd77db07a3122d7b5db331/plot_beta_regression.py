"""
Beta regression: why the concentration uses a log link
======================================================

Proportions with a precision (``concentration``) that varies from 3 to 500 across inputs.
:class:`kleros.layers.IndependentBeta` maps the raw output to the concentration with a log
link (``"positive_exp"``), so the network outputs ``log 500 = 6.2`` at most. A softplus link
would need outputs up to 500. This example subclasses the head to swap the link and
compares training, as in experiment E1 of the design document.
"""

# %%
# Data: mean and precision both depend on the inputs
# --------------------------------------------------
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 4) * 4 - 2
    mean = torch.sigmoid(2.5 * torch.sin(x[:, :1]) + x[:, 1:2])
    log_phi = math.log(3) + (math.log(500) - math.log(3)) * (torch.tanh(x[:, 2:3]) + 1) / 2
    phi = torch.exp(log_phi)
    y = torch.distributions.Beta(mean * phi, (1 - mean) * phi).sample()
    return x, y.clamp(1e-6, 1 - 1e-6)


x_train, y_train = make_data(4000)
x_test, y_test = make_data(4000)


# %%
# The same head with a softplus link, by overriding ``param_specs``
# -----------------------------------------------------------------
class SoftplusConcentrationBeta(kleros.layers.IndependentBeta):
    """IndependentBeta with ``concentration`` behind softplus instead of the log link."""

    def param_specs(self) -> dict[str, kleros.layers.ParamSpec]:
        specs = super().param_specs()
        specs["concentration"] = kleros.layers.ParamSpec(self.event_shape, "positive")
        return specs


def fit(head: kleros.layers.DistributionHead) -> list[float]:
    torch.manual_seed(1)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    curve = []
    for step in range(2000):
        batch = torch.randint(0, len(x_train), (256,))
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
        if step % 50 == 49:
            with torch.no_grad():
                curve.append(loss_fn(model(x_test), y_test).item())
    return curve


curves = {
    "log link (IndependentBeta)": fit(kleros.layers.IndependentBeta(event_shape=1)),
    "softplus link": fit(SoftplusConcentrationBeta(event_shape=1)),
}
for name, curve in curves.items():
    print(f"{name:28} final test NLL {curve[-1]:.3f}")

# %%
# Test NLL during training
# ------------------------
# The log link reaches a lower NLL sooner: with softplus the network has to grow its
# outputs linearly to reach the large concentrations.
fig, ax = plt.subplots(figsize=(6, 3.6))
steps = [50 * (i + 1) for i in range(len(next(iter(curves.values()))))]
for name, curve in curves.items():
    ax.plot(steps, curve, label=name)
ax.set_xlabel("step")
ax.set_ylabel("test NLL")
ax.legend()
fig.tight_layout()
plt.show()
