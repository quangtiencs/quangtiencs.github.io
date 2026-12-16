"""
Rare binary events: start at the base rate and check calibration
=================================================================

About 8 % of the targets are 1. A Bernoulli head starting at ``P(y = 1) = 0.5`` spends its
first steps only learning the base rate. ``init_bias_(proj, probs=base_rate)`` starts it
there, so training goes straight to the inputs. A reliability diagram then checks that the
predicted probabilities match the observed frequencies.
"""

# %%
# Imbalanced binary data
# ----------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 2) * 4 - 2
    logit = -4.0 + 2.0 * torch.sin(2 * x[:, :1]) + 1.5 * x[:, 1:]
    return x, torch.bernoulli(torch.sigmoid(logit))


x_train, y_train = make_data(20_000)
x_test, y_test = make_data(20_000)
base_rate = y_train.mean()
print(f"base rate {base_rate:.3f}")


# %%
# Train with and without the base-rate start
# ------------------------------------------
def fit(
    start_at_base_rate: bool,
) -> tuple[nn.Module, kleros.layers.IndependentBernoulli, list[float]]:
    torch.manual_seed(1)
    head = kleros.layers.IndependentBernoulli(event_shape=1)
    proj = nn.Linear(32, head.input_size)
    if start_at_base_rate:
        head.init_bias_(proj, probs=base_rate)
    model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(400):
        optimizer.zero_grad()
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model.eval(), head, losses


runs = {"default start": fit(False), "init_bias_(probs=base rate)": fit(True)}
with torch.no_grad():
    for name, (model, head, losses) in runs.items():
        nll = kleros.losses.NLLLoss(head)(model(x_test), y_test)
        print(f"{name:28} loss after 20 steps {losses[19]:.3f}, test NLL {nll:.4f}")

# %%
# Training curves and a reliability diagram
# -----------------------------------------
fig, (ax_loss, ax_rel) = plt.subplots(1, 2, figsize=(10, 3.8))
for name, (_, _, losses) in runs.items():
    ax_loss.plot(losses, label=name)
ax_loss.set_xlabel("step")
ax_loss.set_ylabel("training NLL")
ax_loss.set_yscale("log")
ax_loss.legend(fontsize=8)

# :func:`kleros.metrics.reliability` bins the predictions by ``P(y = 1)``, here into
# deciles, and returns the calibration error with ``ece_reference``, the error that a
# perfectly calibrated head would show on these 20,000 predictions.
model, head, _ = runs["init_bias_(probs=base rate)"]
with torch.no_grad():
    params = model(x_test)
r = kleros.metrics.reliability(
    head, params, y_test, n_bins=10, binning="quantile", generator=torch.Generator().manual_seed(0)
)
print(f"ECE {r['ece']:.4f}, perfectly calibrated on this sample {r['ece_reference']:.4f}")
ax_rel.plot([0, 0.4], [0, 0.4], color="0.6", linestyle="--", label="perfect calibration")
ax_rel.plot(r["confidence"], r["frequency"], marker="o", label="Bernoulli head")
ax_rel.set_xlabel("predicted P(y = 1), deciles")
ax_rel.set_ylabel("observed frequency")
ax_rel.legend(fontsize=8)
fig.tight_layout()
plt.show()
