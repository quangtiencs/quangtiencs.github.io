"""
Mixture density network: inverse kinematics of a robot arm
==========================================================

A two-link arm reaches a point with two joint configurations, elbow up and elbow down.
Predicting the joint angles from the point is a one-to-many problem. A unimodal head
averages the two solutions into a configuration that reaches neither. A per-element
mixture, :class:`kleros.layers.IndependentMixtureNormal`, finds both values of each angle
but pairs them at random. :class:`kleros.layers.MixtureMultivariateNormalDiag` chooses
one component for the whole vector, so both angles come from the same solution [1]_.

.. [1] Bishop, C. M. (1994). Mixture density networks. Technical report NCRG/94/004,
   Aston University.
"""

# %%
# Joint angles and the point they reach
# -------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
L1, L2 = 1.0, 0.8


def forward_kinematics(angles: torch.Tensor) -> torch.Tensor:
    a1, a12 = angles[..., 0], angles[..., 0] + angles[..., 1]
    return torch.stack(
        [L1 * torch.cos(a1) + L2 * torch.cos(a12), L1 * torch.sin(a1) + L2 * torch.sin(a12)], -1
    )


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    elbow = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    angles = torch.stack([torch.rand(n) * 2.0 - 0.5, elbow * (0.4 + 2.0 * torch.rand(n))], -1)
    return forward_kinematics(angles), angles


x_train, y_train = make_data(10000)
x_test, y_test = make_data(4000)


# %%
# Three heads on the inverse problem
# ----------------------------------
def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    head.estimate_target_stats_(y_train)
    model = nn.Sequential(
        nn.Linear(2, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(2000):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


heads = {
    "Multivariate normal": kleros.layers.MultivariateNormalTriL(event_shape=2),
    "Per-element mixture": kleros.layers.IndependentMixtureNormal(event_shape=2, num_components=2),
    "Joint mixture": kleros.layers.MixtureMultivariateNormalDiag(event_shape=2, num_components=2),
}
models = {name: fit(head) for name, head in heads.items()}

# %%
# Do the sampled angles reach the point?
# --------------------------------------
# The distance between the point and the forward kinematics of sampled angles measures
# whether the two angles of a sample belong together.
print(f"{'head':20} {'test NLL':>9} {'share of samples within 0.1':>28}")
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        reached = forward_kinematics(head.sample(params, (50,)))
        close = ((reached - x_test).norm(dim=-1) < 0.1).float().mean()
        print(f"{name:20} {nll:9.3f} {close:28.3f}")

# %%
# Samples for one point
# ---------------------
# Crosses mark the two exact solutions.
point = torch.tensor([[0.9, 0.9]])
cos2 = (point.square().sum() - L1**2 - L2**2) / (2 * L1 * L2)
solutions = []
for sign in (1.0, -1.0):
    a2 = sign * torch.arccos(cos2)
    a1 = torch.atan2(point[0, 1], point[0, 0]) - torch.atan2(
        L2 * torch.sin(a2), L1 + L2 * torch.cos(a2)
    )
    solutions.append((float(a1), float(a2)))
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharex=True, sharey=True)
with torch.no_grad():
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        s = heads[name].sample(model(point), (400,))[:, 0]
        ax.scatter(s[:, 0], s[:, 1], s=4, alpha=0.4)
        ax.scatter(*zip(*solutions, strict=True), marker="x", color="black", s=60)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("shoulder angle")
axes[0].set_ylabel("elbow angle")
fig.tight_layout()
plt.show()
