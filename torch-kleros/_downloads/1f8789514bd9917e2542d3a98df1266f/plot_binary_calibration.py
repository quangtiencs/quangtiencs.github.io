"""
Binary events: start at the base rate, check calibration and recalibrate
========================================================================

About 8 % of the targets are 1. A Bernoulli head starting at ``P(y = 1) = 0.5`` spends its
first steps only learning the base rate. ``init_bias_(proj, probs=base_rate)`` starts it
there, so training goes straight to the inputs. A reliability diagram then checks that the
predicted probabilities match the observed frequencies.

A network trained too long on too few rows is overconfident instead. Temperature scaling
(Guo et al., 2017) divides its logits by one number fitted on held-out rows,
``head.fit_temperature_``, and fixes that when the classes are balanced; on rare events,
where the errors are not symmetric around ``P(y = 1) = 0.5``, it cannot.
"""

# %%
# Imbalanced binary data
# ----------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int, offset: float = -4.0, gain: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 2) * 4 - 2
    logit = offset + gain * (2.0 * torch.sin(2 * x[:, :1]) + 1.5 * x[:, 1:])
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

# %%
# Overconfident after overfitting: temperature scaling
# ----------------------------------------------------
# The same network, now trained for 1,500 full-batch steps on 1,000 rows only, fits
# the noise of its training rows and becomes overconfident. Temperature scaling keeps
# the network and divides the logits by one temperature ``T``, fitted to minimise the
# NLL of 5,000 held-out rows. ``fit_temperature_`` takes the raw output of the network,
# here of ``body``, the model without its head. Two tasks: the rare events above, and a
# balanced one, with no offset and a larger gain.


def overfit(offset: float, gain: float) -> dict[str, dict[str, torch.Tensor]]:
    torch.manual_seed(1)
    x_small, y_small = make_data(1_000, offset, gain)
    head = kleros.layers.IndependentBernoulli(event_shape=1)
    proj = nn.Linear(64, head.input_size)
    head.init_bias_(proj, probs=y_small.mean())
    body = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), proj)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(body.parameters(), lr=3e-3)
    for _ in range(1_500):
        optimizer.zero_grad()
        loss_fn(head(body(x_small)), y_small).backward()
        optimizer.step()
    x_val, y_val = make_data(5_000, offset, gain)
    x_eval, y_eval = make_data(20_000, offset, gain)
    with torch.no_grad():
        # Before and after the fit; the network is the same, only the temperature changes.
        before = kleros.metrics.reliability(
            head,
            head(body(x_eval)),
            y_eval,
            n_bins=10,
            binning="quantile",
            generator=torch.Generator().manual_seed(0),
        )
        nll_before = loss_fn(head(body(x_eval)), y_eval)
        head.fit_temperature_(body(x_val), y_val)
        after = kleros.metrics.reliability(
            head,
            head(body(x_eval)),
            y_eval,
            n_bins=10,
            binning="quantile",
            generator=torch.Generator().manual_seed(0),
        )
        nll_after = loss_fn(head(body(x_eval)), y_eval)
    print(
        f"offset {offset:+.0f}, base rate {y_eval.mean():.2f}: T = {float(head.temperature):.2f}, "
        f"test NLL {nll_before:.4f} -> {nll_after:.4f}, ECE {before['ece']:.4f} -> "
        f"{after['ece']:.4f} (perfectly calibrated: {after['ece_reference']:.4f})"
    )
    return {"before": before, "after": after}


tasks = {"balanced classes": (0.0, 1.5), "rare events (8 %)": (-4.0, 1.0)}
results = {name: overfit(*args) for name, args in tasks.items()}

# %%
# On the balanced task the fitted temperature is above 1: it softens the probabilities,
# and the reliability curve moves close to the diagonal. On rare events the test NLL
# improves, but the calibration error grows. Dividing the logits by ``T`` also divides
# their offset, the log-odds of the base rate, so the small probabilities rise while
# those at the top stay too high: one number without an intercept cannot correct errors
# that are not symmetric around 0.5. The fit minimises the NLL, not the calibration
# error, and even on balanced classes it need not lower the latter, so check the
# reliability diagram after the fit, never only the NLL.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (name, r) in zip(axes, results.items(), strict=True):
    top = float(max(r["before"]["confidence"].max(), r["before"]["frequency"].max()))
    ax.plot([0, top], [0, top], color="0.6", linestyle="--", label="perfect calibration")
    for when, marker in (("before", "o"), ("after", "s")):
        ax.plot(
            r[when]["confidence"],
            r[when]["frequency"],
            marker=marker,
            label=f"{when} fit_temperature_, ECE {r[when]['ece']:.3f}",
        )
    ax.set_title(name)
    ax.set_xlabel("predicted P(y = 1), deciles")
    ax.set_ylabel("observed frequency")
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
