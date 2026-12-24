"""
Binary events: start at the base rate, check calibration and recalibrate
========================================================================

About 8 % of the targets are 1. A Bernoulli head starting at ``P(y = 1) = 0.5`` spends its
first steps only learning the base rate. ``init_bias_(proj, probs=base_rate)`` starts it
there, so training goes straight to the inputs. A reliability diagram then checks that the
predicted probabilities match the observed frequencies.

A network trained too long on too few rows is overconfident instead.
``head.fit_calibration_`` recalibrates it on held-out rows. Temperature scaling (Guo et
al., 2017), its default, divides the logits by one number, and fixes that when the
classes are balanced; on rare events, where the errors are not symmetric around
``P(y = 1) = 0.5``, it cannot. Platt scaling (Platt, 1999), ``method="platt"``, adds an
intercept to the scale, which moves the base rate as well.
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
# Overconfident after overfitting: temperature and Platt scaling
# --------------------------------------------------------------
# The same network, now trained for 1,500 full-batch steps on 1,000 rows only, fits
# the noise of its training rows and becomes overconfident. Both maps keep the network
# and are fitted to minimise the NLL of 5,000 held-out rows: temperature scaling divides
# the logits ``l`` by one temperature ``T``, Platt scaling maps them to ``a l + b``.
# ``fit_calibration_`` takes the raw output of the network, here of ``body``, the model
# without its head, so each fit starts from the same logits. Two tasks: the rare events
# above, and a balanced one, with no offset and a larger gain.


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
    out = {}
    print(f"offset {offset:+.0f}, base rate {y_eval.mean():.2f}")
    with torch.no_grad():
        # The network is the same throughout; only the buffers of the head change.
        for when in ("before", "temperature", "platt"):
            if when != "before":
                head.fit_calibration_(body(x_val), y_val, method=when)
            params = head(body(x_eval))
            out[when] = kleros.metrics.reliability(
                head,
                params,
                y_eval,
                n_bins=10,
                binning="quantile",
                generator=torch.Generator().manual_seed(0),
            )
            fitted = {
                "before": "",
                "temperature": f" T = {float(head.temperature):.2f}",
                "platt": f" a = {float(head.logit_scale):.2f}, b = {float(head.logit_bias):+.2f}",
            }[when]
            print(
                f"  {when:11}{fitted:26} test NLL {loss_fn(params, y_eval):.4f}, "
                f"ECE {out[when]['ece']:.4f} (perfectly calibrated: "
                f"{out[when]['ece_reference']:.4f})"
            )
    return out


tasks = {"balanced classes": (0.0, 1.5), "rare events (8 %)": (-4.0, 1.0)}
results = {name: overfit(*args) for name, args in tasks.items()}

# %%
# On the balanced task the fitted temperature is above 1: it softens the probabilities,
# and the reliability curve moves close to the diagonal. Platt scaling finds almost the
# same map, with an intercept near 0, and scores about the same. On rare events the
# temperature improves the test NLL, but the calibration error grows: dividing the logits
# by ``T`` also divides their offset, the log-odds of the base rate, so the small
# probabilities rise while those at the top stay too high. Platt scaling moves the
# offset separately, with its intercept ``b``: its test NLL is the lowest of the three,
# and its calibration error far below that of the temperature, though still above that
# of the network before the fit. Both fits minimise the NLL, not the calibration error,
# so check the reliability diagram after a fit, never only the NLL.
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (name, r) in zip(axes, results.items(), strict=True):
    top = float(max(r["before"]["confidence"].max(), r["before"]["frequency"].max()))
    ax.plot([0, top], [0, top], color="0.6", linestyle="--", label="perfect calibration")
    for when, marker in (("before", "o"), ("temperature", "s"), ("platt", "^")):
        ax.plot(
            r[when]["confidence"],
            r[when]["frequency"],
            marker=marker,
            label=f"{when}, ECE {r[when]['ece']:.3f}",
        )
    ax.set_title(name)
    ax.set_xlabel("predicted P(y = 1), deciles")
    ax.set_ylabel("observed frequency")
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
