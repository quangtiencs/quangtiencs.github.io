"""
Per-row statistics: insurance claims with an exposure
=====================================================

Each insurance policy is in force for part of a year or for several years, its exposure,
and the expected number of claims grows in proportion to it. A count head can take the
exposure as a :term:`per-row statistic <per-row statistics>`: ``target_scale`` of each
row becomes the exposure times the average claim rate, so the network only learns how
much riskier than average a policy is, a number of order one. The exposure is known before
any claim, so it cannot leak the target.

The alternative, the log exposure as one more input feature, has to learn the
proportionality from data. It does so only over the exposures seen in training, so it
fails for longer policies. Both models use the same Poisson head and network.
"""

# %%
# Policies with exposures from one month to one year
# --------------------------------------------------
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)


def make_data(n: int, max_years: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 3) * 2 - 1  # driver age, car power, region (rescaled)
    exposure = 1 / 12 + (max_years - 1 / 12) * torch.rand(n)  # years in force
    yearly_rate = 0.3 * torch.exp(0.8 * x[:, 0] - 0.5 * x[:, 1] ** 2 + 0.4 * x[:, 2])
    y = torch.poisson(yearly_rate * exposure)
    return x, exposure, y


x_train, exposure_train, y_train = make_data(20000, max_years=1.0)
# The test policies run up to three years, longer than any training policy.
x_test, exposure_test, y_test = make_data(20000, max_years=3.0)

# Claims per policy-year, from the training split only: one number, no row's own target.
claim_rate = y_train.sum() / exposure_train.sum()
print(f"claim rate: {claim_rate.item():.3f} claims per policy-year")


# %%
# Two models with the same head
# -----------------------------
# ``WithExposure`` passes the exposure to the head; ``ExposureFeature`` appends the log
# exposure to the inputs and uses the head's usual statistics.
class WithExposure(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = kleros.layers.IndependentPoisson().estimate_target_stats_(y_train)
        self.body = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, self.head.input_size),
        )  # fmt: skip
        self.register_buffer("claim_rate", claim_rate)

    def forward(self, x: torch.Tensor, exposure: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.body(x), target_scale=self.claim_rate * exposure)


class ExposureFeature(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = kleros.layers.IndependentPoisson().estimate_target_stats_(y_train)
        self.body = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, self.head.input_size),
        )  # fmt: skip

    def forward(self, x: torch.Tensor, exposure: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.body(torch.cat([x, exposure.log()[:, None]], -1)))


def fit(model: nn.Module) -> nn.Module:
    loss_fn = kleros.losses.NLLLoss(model.head)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(1500):
        i = torch.randint(0, len(y_train), (512,))
        optimizer.zero_grad()
        loss_fn(model(x_train[i], exposure_train[i]), y_train[i]).backward()
        optimizer.step()
    return model.eval()


models = {
    "per-row target_scale": fit(WithExposure()),
    "log exposure as a feature": fit(ExposureFeature()),
}

# %%
# Test NLL, and the claims predicted for each exposure
# ----------------------------------------------------
bins = torch.linspace(1 / 12, 3.0, 9)
which = torch.bucketize(exposure_test, bins[1:-1])
centres = (bins[:-1] + bins[1:]) / 2
observed = torch.stack([y_test[which == b].mean() for b in range(len(centres))])

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(centres, observed, "ko", label="observed")
last = {}
with torch.no_grad():
    for name, model in models.items():
        params = model(x_test, exposure_test)
        nll = kleros.losses.NLLLoss(model.head)(params, y_test)
        long = exposure_test > 1
        nll_long = kleros.losses.NLLLoss(model.head)(
            {k: v[long] for k, v in params.items()}, y_test[long]
        )
        print(f"{name:26s} test NLL {nll:.4f}, policies over one year {nll_long:.4f}")
        mean = model.head.mean(params)
        predicted = torch.stack([mean[which == b].mean() for b in range(len(centres))])
        ax.plot(centres, predicted, "-", marker=".", label=name)
        last[name] = predicted[-1].item()
print(
    f"mean claims at {centres[-1]:.2f} years: observed {observed[-1]:.2f}, "
    + ", ".join(f"{k} {v:.2f}" for k, v in last.items())
)
ax.axvspan(1.0, 3.0, color="0.92", zorder=0, label="longer than any training policy")
ax.set_xlabel("exposure (years)")
ax.set_ylabel("mean claims per policy")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
plt.show()

# %%
# The per-row ``target_scale`` model predicts claims in proportion to the exposure at every
# length, because the proportionality is part of the model rather than learned: at about
# 2.8 years it predicts 0.83 claims per policy, as observed. The feature model levels off
# beyond the training range and predicts 0.63 there, a quarter too few; its test NLL on the
# policies over one year is worse too (0.952 against 0.939 nats).
#
# Predicting for one new policy needs only its inputs and its exposure, both known before
# any claim. Exported, the exposure becomes a second named input of the graph::
#
#     kleros.serving.export_onnx(model, (x_test[:4], exposure_test[:4]), "claims.onnx",
#                                input_names=("x", "exposure"))
