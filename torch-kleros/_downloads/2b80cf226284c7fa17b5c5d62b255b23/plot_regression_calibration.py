"""
Overconfident regression: recalibrate the scale with σ-scaling
==============================================================

A network that fits a few training rows too closely also learns too small a scale: its
predicted intervals are too narrow on new rows, and fewer targets fall inside them than
their level says. ``head.fit_calibration_`` fits one factor per target on held-out rows,
σ-scaling (Laves et al., 2020), and multiplies every scale of the head by it, without
touching the network. This example trains a normal head until it overfits, then compares
it before and after σ-scaling, and with the same network stopped early on the held-out
rows.
"""

# %%
# Heteroscedastic data, few training rows
# ---------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 1) * 4 - 2
    noise = 0.1 + 0.3 * x.abs()
    return x, torch.sin(3 * x) + noise * torch.randn(n, 1)


x_train, y_train = make_data(150)
x_val, y_val = make_data(2_000)
x_test, y_test = make_data(20_000)

# %%
# Train until the network overfits, and keep the early-stopped copy
# -----------------------------------------------------------------
# The head stays outside ``body``, the network that produces its raw input, because
# ``fit_calibration_`` takes that raw input. The early-stopped copy keeps the weights of
# the step with the lowest validation NLL.
head = kleros.layers.IndependentNormal(event_shape=1)
head.estimate_target_stats_(y_train)
body = nn.Sequential(
    nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, head.input_size)
)
loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(body.parameters(), lr=3e-3)
best, best_state = float("inf"), None
for step in range(6_000):
    optimizer.zero_grad()
    loss_fn(head(body(x_train)), y_train).backward()
    optimizer.step()
    with torch.no_grad():
        val = float(loss_fn(head(body(x_val)), y_val))
    if val < best:
        best, best_state, best_step = (
            val,
            {k: v.clone() for k, v in body.state_dict().items()},
            step,
        )
print(f"lowest validation NLL {best:.3f} at step {best_step}, {val:.3f} after the last step")
early = nn.Sequential(
    nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, head.input_size)
)
early.load_state_dict(best_state)

# %%
# σ-scaling on the held-out rows
# ------------------------------
# The fit minimises the NLL of the held-out rows over the factor ``s`` that multiplies
# ``scale``; ``loc`` does not change.
levels = (0.5, 0.8, 0.9, 0.95)
calibrated = kleros.layers.IndependentNormal(event_shape=1)
calibrated.load_state_dict(head.state_dict())
with torch.no_grad():
    calibrated.fit_calibration_(body(x_val), y_val)
print(f"fitted factor s = {float(calibrated.calibration_scale):.2f}")

runs = {
    "overfitted": (head, body),
    "overfitted + σ-scaling": (calibrated, body),
    "early stopping": (head, early),
}
results = {}
with torch.no_grad():
    for name, (h, net) in runs.items():
        params = h(net(x_test))
        cover = kleros.metrics.coverage(h, params, y_test, levels=levels).double().mean(0)[0]
        pit = kleros.metrics.pit(h, params, y_test, generator=torch.Generator().manual_seed(0))
        nll = float(kleros.losses.NLLLoss(h)(params, y_test))
        results[name] = {"cover": cover, "pit": pit}
        shown = ", ".join(f"{lv:.0%} {float(c):.3f}" for lv, c in zip(levels, cover, strict=True))
        print(f"{name:24} test NLL {nll:.3f}; coverage {shown}")

# %%
# The overfitted network's central intervals hold far fewer test targets than their
# level, and its PIT piles up at 0 and 1: the targets fall in the tails of predictive
# distributions that are too narrow. σ-scaling widens every distribution by the same
# factor. The test NLL falls to less than half, and the 90 % and 95 % intervals hold
# close to their level, but the 50 % interval now holds too many targets and the PIT
# histogram turns from a U into a hump: the errors of the overfitted network are many
# small ones and a few large ones, more heavy-tailed than its normal distributions, and
# no single factor fits every level. Nor can σ-scaling move the location that the
# network learned from noise, so the network stopped early stays well ahead on the test
# NLL and on the coverage of the 50 % to 90 % intervals. Recalibration repairs an
# overconfident network after the fact; early stopping avoids most of the damage. Fit
# the factor on held-out rows, never on the training rows, where the network is
# overconfident by construction.
fig, (ax_cov, ax_pit) = plt.subplots(1, 2, figsize=(10, 3.8))
ax_cov.plot([0.45, 1.0], [0.45, 1.0], color="0.6", linestyle="--", label="perfect calibration")
for name, r in results.items():
    ax_cov.plot(levels, r["cover"], marker="o", label=name)
    ax_pit.hist(r["pit"].flatten(), bins=20, range=(0, 1), histtype="step", label=name)
ax_cov.set_xlabel("level of the central interval")
ax_cov.set_ylabel("share of test targets inside")
ax_cov.legend(fontsize=8)
ax_pit.set_xlabel("PIT")
ax_pit.set_ylabel("test targets")
ax_pit.legend(fontsize=8)
fig.tight_layout()
plt.show()
