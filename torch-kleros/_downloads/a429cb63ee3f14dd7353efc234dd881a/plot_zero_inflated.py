"""
Intermittent demand: negative binomial against zero-inflated
============================================================

A product sells on few days: most days have no sale at all, and the other days have
overdispersed counts. A negative binomial head can only make zeros likely by lowering
its mean, which squeezes the busy days too. The zero-inflated head adds a gate for
structural zeros (``P(0) = pi + (1 - pi) P_nb(0)``) and keeps the busy days intact.
"""

# %%
# Daily demand with structural zeros
# ----------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 2) * 2 - 1
    pi = torch.sigmoid(1.0 + 1.5 * x[:, :1])  # probability of a structural zero
    mean = 20 * torch.exp(0.7 * x[:, 1:])
    r = 2.0
    counts = torch.poisson(torch.distributions.Gamma(r, r / mean).sample())
    return x, torch.where(torch.rand(n, 1) < pi, torch.zeros_like(counts), counts)


x_train, y_train = make_data(8000)
x_test, y_test = make_data(8000)
print(f"share of zero days: {(y_train == 0).float().mean():.2f}")


# %%
# Fit both heads
# --------------
def fit(head: kleros.layers.DistributionHead, **init: float) -> nn.Module:
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(32, head.input_size)
    if init:
        head.init_bias_(proj, **init)
    model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(800):
        optimizer.zero_grad()
        loss_fn(model(x_train), y_train).backward()
        optimizer.step()
    return model.eval()


zero_share = float((y_train == 0).float().mean())
heads = {
    "Negative binomial": kleros.layers.IndependentNegativeBinomial(event_shape=1),
    "Zero-inflated NB": kleros.layers.IndependentZeroInflatedNegativeBinomial(event_shape=1),
}
models = {
    "Negative binomial": fit(heads["Negative binomial"]),
    "Zero-inflated NB": fit(heads["Zero-inflated NB"], gate_probs=zero_share),
}

# %%
# Test NLL and the predicted share of zeros
# -----------------------------------------
print(f"{'head':18} {'test NLL':>9} {'P(0), predicted':>16} {'observed':>9}")
p_zero = {}
with torch.no_grad():
    for name, model in models.items():
        head, params = heads[name], model(x_test)
        nll = kleros.losses.NLLLoss(head)(params, y_test)
        p_zero[name] = head.cdf(params, torch.zeros_like(y_test))[:, 0]
        print(
            f"{name:18} {nll:9.3f} {p_zero[name].mean():16.3f} {(y_test == 0).float().mean():9.3f}"
        )

# %%
# Predicted against observed share of zeros, by the gate input
# ------------------------------------------------------------
bins = torch.linspace(-1, 1, 9)
centres = (bins[:-1] + bins[1:]) / 2
fig, ax = plt.subplots(figsize=(6, 3.6))
which = [
    (x_test[:, 0] >= lo) & (x_test[:, 0] < hi) for lo, hi in zip(bins[:-1], bins[1:], strict=True)
]
ax.plot(
    centres, [(y_test[w] == 0).float().mean() for w in which], "o-", color="black", label="observed"
)
for name, pz in p_zero.items():
    ax.plot(centres, [pz[w].mean() for w in which], "s--", label=name)
ax.set_xlabel("first input (drives the structural zeros)")
ax.set_ylabel("P(y = 0)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
