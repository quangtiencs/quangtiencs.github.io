r"""
Keep only what predicts the label: a variational information bottleneck
=======================================================================

A classifier's features can carry anything about the input that helps fit the training
labels. The information bottleneck asks for features :math:`z` that keep what predicts
the label :math:`y` and forget the rest of the input :math:`x`: it trades
:math:`I(z; y)` against :math:`I(z; x)`. The variational information bottleneck (VIB)
[1]_ makes this a loss. The encoder gives a distribution :math:`q(z \mid x)`, a
classifier predicts :math:`y` from a sample of it, and the **rate**
:math:`R(x) = \mathrm{KL}(q(z \mid x) \,\|\, m(z))`, an upper bound on :math:`I(z; x)`,
is added with a weight :math:`\beta`:

.. math::

    \mathcal{L} = \mathbb{E}_{q(z \mid x)}[-\log p(y \mid z)] + \beta \, R(x).

The rate is also a score per input: an input unlike the training data should need a
code far from the codes of the training data, at a high rate [2]_. A VIB is built from
Kleros heads, with no layer of its own: :class:`kleros.layers.IndependentNormal` gives
the code, :class:`kleros.layers.IndependentCategorical` the label, and the marginal
:math:`m(z)` is either the standard normal prior of [1]_ or a mixture learned with the
network, :class:`kleros.layers.MixtureMultivariateNormalDiag`, as in [2]_.

Here classifiers of MNIST digits are compared on accuracy, calibration and how well a
score separates the test digits from Fashion-MNIST images, which no classifier saw: a
plain softmax classifier, the two VIBs, and the two Bayesian last-layer heads with their
own scores.

The example needs ``torchvision``, which the ``[docs]`` extra installs, and downloads
MNIST and Fashion-MNIST (41 MB) on its first run.

References
----------
.. [1] Alemi, A. A., Fischer, I., Dillon, J. V. and Murphy, K. (2017). Deep variational
   information bottleneck. ICLR. :arxiv:`1612.00410`
.. [2] Alemi, A. A., Fischer, I. and Dillon, J. V. (2018). Uncertainty in the
   variational information bottleneck. :arxiv:`1807.00906`
"""

# %%
# Digits to classify, clothes they have never seen
# ------------------------------------------------
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision

import kleros

root = Path.home() / ".cache" / "kleros"


def images(dataset: type, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    data = dataset(root, train=train, download=True)
    return data.data.flatten(1) / 255, data.targets


x_train, y_train = images(torchvision.datasets.MNIST, True)
x_test, y_test = images(torchvision.datasets.MNIST, False)
x_unseen, _ = images(torchvision.datasets.FashionMNIST, False)
N, K, WIDTH, CODE_SIZE, BETA = len(x_train), 10, 512, 256, 0.1


def body() -> nn.Module:
    return nn.Sequential(nn.Linear(784, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.ReLU())


# %%
# The VIB
# -------
# The encoder ends in ``IndependentNormal``: ``rsample`` gives a reparameterised code.
# Against :math:`N(0, I)` the rate is closed form, the ``kl_divergence`` of two parameter
# sets of the head, as in [1]_. Against a learned marginal, ``log_prob`` of the code minus
# the marginal's ``log_prob`` is a one-sample estimate of the rate, as in [2]_. The
# learned marginal is a mixture of 10 diagonal normals over the whole code, whose
# distribution parameters come from one learned raw vector. The label is predicted from
# the code by a linear layer and the categorical head.
#
# A score of unfamiliar inputs should be deterministic, so that an exported graph can
# serve it. Against a mixture with weights :math:`w_k` and components
# :math:`m_k` it is not, but since log-sum-exp is convex, Jensen's inequality gives a
# closed-form upper bound from the divergences to the components,
#
# .. math::
#
#     R(x) \le -\log \sum_{k} w_k \, e^{-\mathrm{KL}(q(z \mid x) \,\|\, m_k(z))},
#
# which is exact for one component.
class VIB(nn.Module):
    """A variational information bottleneck; ``mixture=False`` uses the prior N(0, I)."""

    def __init__(self, *, mixture: bool) -> None:
        super().__init__()
        self.code = kleros.layers.IndependentNormal(event_shape=CODE_SIZE)
        self.encoder = nn.Sequential(body(), nn.Linear(WIDTH, self.code.input_size), self.code)
        self.label = kleros.layers.IndependentCategorical(num_categories=K)
        self.classifier = nn.Sequential(nn.Linear(CODE_SIZE, K), self.label)
        self.marginal = None
        if mixture:
            self.marginal = kleros.layers.MixtureMultivariateNormalDiag(
                event_shape=CODE_SIZE, num_components=10
            )
            self.marginal_raw = nn.Parameter(0.1 * torch.randn(1, self.marginal.input_size))

    def components(self, n: int) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Log-weights ``[n, k]`` and distribution parameters of the marginal's components."""
        if self.marginal is None:
            prior = {"loc": torch.zeros(n, CODE_SIZE), "scale": torch.ones(n, CODE_SIZE)}
            return torch.zeros(n, 1), [prior]
        m = self.marginal(self.marginal_raw.expand(n, -1))
        locs, scales = m["loc"].unbind(-1), m["scale"].unbind(-1)
        parts = [{"loc": loc, "scale": scale} for loc, scale in zip(locs, scales, strict=True)]
        return m["logits"].log_softmax(-1), parts

    def rate(self, q: dict[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
        """A one-sample estimate of the rate at the code ``z``."""
        log_w, parts = self.components(len(z))
        log_m = torch.stack([self.code.log_prob(p, z).sum(-1) for p in parts], -1)
        return self.code.log_prob(q, z).sum(-1) - torch.logsumexp(log_w + log_m, -1)

    def rate_bound(self, q: dict[str, torch.Tensor]) -> torch.Tensor:
        """The closed-form upper bound of the rate; the exact rate against N(0, I)."""
        log_w, parts = self.components(len(q["loc"]))
        kl = torch.stack([self.code.kl_divergence(q, p).sum(-1) for p in parts], -1)
        return -torch.logsumexp(log_w - kl, -1)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        q = self.encoder(x)
        z = self.code.rsample(q)
        nll = kleros.losses.NLLLoss(self.label)(self.classifier(z), y)
        rate = self.rate_bound(q) if self.marginal is None else self.rate(q, z)
        return nll + BETA * rate.mean()


# %%
# Training
# --------
# Every model sees the same five epochs of batches. The Bayesian last-layer heads train
# with the ELBO; after training, the generative head fits the density of the training
# features, which is its score for unfamiliar inputs.
def fit(loss_fn, params) -> None:
    optimizer = torch.optim.Adam(params, lr=1e-3)
    order = torch.Generator().manual_seed(0)
    for _ in range(5):
        for idx in torch.randperm(N, generator=order).split(128):
            optimizer.zero_grad()
            loss_fn(x_train[idx], y_train[idx]).backward()
            optimizer.step()


torch.manual_seed(0)
plain = kleros.layers.IndependentCategorical(num_categories=K)
plain_model = nn.Sequential(body(), nn.Linear(WIDTH, plain.input_size), plain)
fit(lambda x, y: kleros.losses.NLLLoss(plain)(plain_model(x), y), plain_model.parameters())

disc = kleros.layers.VariationalDiscriminativeClassificationCategorical(
    in_features=WIDTH, num_categories=K
)
disc_model = nn.Sequential(body(), disc)
disc_loss = kleros.losses.ELBOLoss(disc, disc_model, num_train=N)
fit(lambda x, y: disc_loss(disc_model(x), y), disc_model.parameters())

gen = kleros.layers.VariationalGenerativeClassificationCategorical(
    in_features=WIDTH, num_categories=K
)
gen_body = body()
gen_model = nn.Sequential(gen_body, gen)
gen_loss = kleros.losses.ELBOLoss(gen, gen_model, num_train=N)
fit(lambda x, y: gen_loss(gen_model(x), y), gen_model.parameters())
with torch.no_grad():
    gen.estimate_feature_density_([(gen_body(x_train), y_train)])

vibs = {}
for mixture in (False, True):
    vib = VIB(mixture=mixture)
    fit(vib.loss, vib.parameters())
    vibs[mixture] = vib

for model in (plain_model, disc_model, gen_model, *vibs.values()):
    model.eval()


# %%
# Predicting with the mean code
# -----------------------------
# [1]_ averages the predictions of 12 sampled codes. With the mean code instead, the
# prediction is one deterministic pass, which is what an exported graph serves.
def vib_outputs(vib: VIB, x: torch.Tensor) -> dict[str, torch.Tensor]:
    q = vib.encoder(x)
    draws = torch.Generator().manual_seed(1)
    codes = [
        q["loc"] + q["scale"] * torch.randn(q["loc"].shape, generator=draws) for _ in range(12)
    ]
    return {
        "mean code": vib.label.probs(vib.classifier(q["loc"])),
        "12 codes": torch.stack([vib.label.probs(vib.classifier(z)) for z in codes]).mean(0),
        "rate bound": vib.rate_bound(q),
        "rate at the mean code": vib.rate(q, q["loc"]),
        "rate of 12 codes": torch.stack([vib.rate(q, z) for z in codes]).mean(0),
    }


def nll_and_ece(probs: torch.Tensor) -> tuple[float, float]:
    """The test NLL, and the expected calibration error over 15 bins of confidence."""
    nll = -probs[torch.arange(len(y_test)), y_test].clamp_min(1e-12).log().mean()
    conf, pred = probs.max(-1)
    bins = (conf * 15).ceil().clamp(1, 15)
    correct = (pred == y_test).float()
    ece = sum(
        (bins == b).float().mean() * (correct[bins == b].mean() - conf[bins == b].mean()).abs()
        for b in bins.unique()
    )
    return float(nll), float(ece)


with torch.no_grad():
    probs = {
        "plain softmax": plain.probs(plain_model(x_test)),
        "discriminative head": disc.probs(disc_model(x_test)),
        "generative head": gen.probs(gen_model(x_test)),
    }
    vib_test = {mixture: vib_outputs(vib, x_test) for mixture, vib in vibs.items()}
    vib_unseen = {mixture: vib_outputs(vib, x_unseen) for mixture, vib in vibs.items()}
for mixture, name in ((False, "VIB, N(0, I)"), (True, "VIB, mixture")):
    for how in ("mean code", "12 codes"):
        probs[f"{name}, {how}"] = vib_test[mixture][how]

print(f"{'model':28} {'accuracy':>8} {'NLL':>7} {'ECE':>7}")
for name, p in probs.items():
    nll, ece = nll_and_ece(p)
    print(f"{name:28} {(p.argmax(-1) == y_test).float().mean():8.4f} {nll:7.4f} {ece:7.4f}")


# %%
# The accuracy of the VIBs is that of the plain classifier. Predicting from 12 sampled
# codes is worse calibrated than predicting from the mean code: during training the
# classifier sees codes with the noise that :math:`\beta` asks the encoder to add, and
# averaging over that noise at test time makes the probabilities too flat. The mean code
# gives the better prediction, and the deterministic one.
#
# Telling unfamiliar inputs apart
# -------------------------------
# Each score is oriented so that a higher value means a more familiar input. The area
# under the ROC curve (AUROC) is the probability that a test digit scores higher than a
# Fashion-MNIST image: 1 separates them, 0.5 is chance, and below 0.5 the score points
# the wrong way.
def auroc(familiar: torch.Tensor, unfamiliar: torch.Tensor) -> float:
    # ties count one half: a softmax probability saturates at exactly 1 in float32
    above = (familiar[:, None] > unfamiliar[None, :]).double()
    return float((above + 0.5 * (familiar[:, None] == unfamiliar[None, :])).mean())


def familiarity(
    x: torch.Tensor, vib_out: dict[bool, dict[str, torch.Tensor]]
) -> dict[str, torch.Tensor]:
    return {
        "plain softmax, max prob": plain.probs(plain_model(x)).max(-1).values,
        "discriminative head, -epistemic std": -disc.epistemic_stddev(disc_model(x)),
        "generative head, feature density": gen.feature_log_density(gen_model(x)),
        "VIB, N(0, I), -rate": -vib_out[False]["rate bound"],
        "VIB, mixture, -rate at the mean code": -vib_out[True]["rate at the mean code"],
        "VIB, mixture, -rate of 12 codes": -vib_out[True]["rate of 12 codes"],
        "VIB, mixture, -rate bound": -vib_out[True]["rate bound"],
    }


with torch.no_grad():
    familiar, unfamiliar = familiarity(x_test, vib_test), familiarity(x_unseen, vib_unseen)
areas = {name: auroc(familiar[name], unfamiliar[name]) for name in familiar}
print(f"{'score':38} {'AUROC':>6}")
for name, area in areas.items():
    print(f"{name:38} {area:6.3f}")


# %%
# Against the standard normal prior of [1]_, the rate points the wrong way: Fashion-MNIST
# images get a **lower** rate than the digits. An input that the encoder cannot place gets
# a wide code near the origin, which is cheap under :math:`N(0, I)`, while the digits,
# which the classifier must tell apart, sit far from it. Over four seeds the AUROC was
# between 0.14 and 0.35; trained with the one-sample estimate of the rate instead of the
# closed form, the same VIB gave between 0.39 and 0.74. A score whose direction depends
# on such a detail is no score.
#
# Against the mixture learned with the network, the marginal follows the codes of the
# training digits, and a code away from them costs more: the rate becomes the score of
# [2]_. How it is computed matters. At the mean code it ignores the width of the code,
# which is where much of the difference lies; the average over 12 sampled codes recovers
# it; and the closed-form bound, which takes the whole code distribution into account
# with no sampling, does best, as well as the density of the generative head's features.
#
# The ROC curves
# --------------
def roc(familiar: torch.Tensor, unfamiliar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    is_familiar = torch.cat([torch.ones(len(familiar)), torch.zeros(len(unfamiliar))])
    order = torch.cat([familiar, unfamiliar]).argsort(descending=True)
    tpr = is_familiar[order].cumsum(0) / len(familiar)
    fpr = (1 - is_familiar[order]).cumsum(0) / len(unfamiliar)
    return torch.cat([torch.zeros(1), fpr]), torch.cat([torch.zeros(1), tpr])


fig, ax = plt.subplots(figsize=(6.4, 4.8))
for name in familiar:
    fpr, tpr = roc(familiar[name], unfamiliar[name])
    dashed = "--" if "12 codes" in name or "mean code" in name else "-"
    ax.plot(fpr, tpr, dashed, label=f"{name} ({areas[name]:.2f})")
ax.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle=":")
ax.set_xlabel("share of Fashion-MNIST images taken as familiar")
ax.set_ylabel("share of test digits taken as familiar")
ax.set_title(f"Scores of familiar inputs, MNIST against Fashion-MNIST (beta = {BETA:g})")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
plt.show()

# %%
# What the comparison shows
# -------------------------
# * A VIB is a few lines on top of Kleros heads, and its accuracy is that of a plain
#   classifier. Predict with the mean code: averaging sampled codes is worse calibrated.
# * The rate scores unfamiliar inputs only against a learned marginal. Against the prior
#   :math:`N(0, I)` it points the wrong way here, or near chance when trained with a
#   sampled estimate. Against a mixture, use the closed-form bound: it is deterministic and better
#   than a sampled estimate. Over three more seeds and two values of :math:`\beta`
#   (0.01 and 0.1), the bound beat the average over 12 codes, which beat the rate at the
#   mean code, every time.
# * The density of the generative head's features scores unfamiliar inputs about as well,
#   with the cross-entropy-like ELBO of the head and no :math:`\beta` to choose. The rate
#   improves with :math:`\beta`, which also changes the features, so :math:`\beta` has to
#   be chosen on held-out data that includes unfamiliar inputs.
# * This is one pair of datasets, a two-layer network and five epochs; [2]_ reports
#   another pair, with a 3-dimensional code and 200 full-covariance components.
