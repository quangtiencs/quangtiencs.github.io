r"""
Classifier comparison
=====================

A fair comparison of Kleros's classifiers across four 2-D binary classification tasks,
modelled on scikit-learn's classifier comparison. Every model uses its idiomatic Kleros
architecture, trains with :class:`torch.optim.Adam`, stops early on the validation
negative log likelihood (NLL), and is evaluated on 1 000 held-out in-distribution test
points plus 1 000 out-of-distribution (OOD) points sampled in a ring outside the data.

Binary heads vs. last-layer heads
---------------------------------
For binary targets :math:`y \in \{0, 1\}`, :class:`~kleros.layers.IndependentBernoulli`
is the natural head: it maps a single logit to :math:`P(y = 1 \mid x)` without the
redundant gauge freedom of two softmax logits (which also avoids unnecessary KL penalty
in :class:`~kleros.layers.BayesianLinear`). The three last-layer and Gaussian-process
classification heads are implemented for :math:`K \ge 2` categories and therefore take
``num_categories=2``:

* **Plain MLP** (:class:`~kleros.layers.IndependentBernoulli` on a 64-wide residual
  network): strong, fast in-distribution baseline, but confident everywhere outside the
  training data;
* **Bayesian MLP** (:class:`~kleros.layers.BayesianLinear` +
  :class:`~kleros.layers.IndependentBernoulli`): places a mean-field Gaussian posterior
  over every layer, averaged via :func:`kleros.infer.mc_predict`; its logit spread flags
  far-away inputs;
* **VIB** (:class:`~kleros.layers.IndependentNormal` code +
  :class:`~kleros.layers.MixtureMultivariateNormalDiag` marginal +
  :class:`~kleros.layers.IndependentBernoulli`): regularises through a stochastic code and
  scores unfamiliar inputs with its closed-form rate bound in one deterministic pass;
* **Spectral + VBLL disc.** (:class:`~kleros.layers.SpectralLinear` residual backbone +
  :class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical`): preserves
  input distances so ``epistemic_stddev`` flags OOD inputs in one deterministic pass;
* **Spectral + VBLL gen.** (:class:`~kleros.layers.SpectralLinear` residual backbone +
  :class:`~kleros.layers.VariationalGenerativeClassificationCategorical`): models each
  class's features as a Gaussian and fits ``feature_log_density`` after training, catching
  OOD points both outside the data and in holes between clusters;
* **RFF + VBLL** (:class:`~kleros.layers.RandomFourierFeatures` +
  :class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical`, finished
  with ``fit_posterior_``): approximates an RBF Gaussian process so its probability itself
  fades back toward 0.5 away from the training points;
* **Sparse GP** (:class:`~kleros.layers.SparseGPClassificationCategorical` with
  ``init_inducing_``): sparse variational GP directly on the inputs, with smooth reversion
  to 0.5 everywhere outside the data and built-in ``feature_log_density``;
* **PLE + TabM** (:class:`~kleros.layers.PiecewiseLinearEmbeddings` +
  :class:`~kleros.layers.TabMBackbone` + :class:`~kleros.layers.LinearEnsemble` +
  :class:`~kleros.layers.EnsembleAverageDistribution` over
  :class:`~kleros.layers.IndependentBernoulli`): a single-pass tabular ensemble that
  excels on sharp, axis-aligned boundaries.

A last section recalibrates the plain MLP with temperature scaling
(``fit_temperature_``), once trained with early stopping and once without it, and
compares the test NLL and the calibration error before and after.
"""

# %%
# Four complementary 2-D datasets
# -------------------------------
# The four tasks stress different properties:
#
# 1. **Noisy moons**: curved boundary with overlapping aleatoric noise.
# 2. **Checkerboard (3×3)**: sharp, axis-aligned tabular-like cells with 4 % label flips.
# 3. **Two spirals**: tightly interleaved nonlinear manifold.
# 4. **Separated clusters**: four clusters surrounding an empty central hole, testing
#    epistemic uncertainty both outside the data and between the classes.
#
# Each dataset splits 1 600 points into training (400), validation (200, for early
# stopping on NLL) and test (1 000), standardised from the training split. An OOD ring of
# 1 000 points at radius 3.2 to 4.2 standard deviations measures out-of-distribution
# detection on every dataset.
import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap

import kleros


@dataclass
class Dataset:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    x_ood: torch.Tensor


@dataclass
class FittedClassifier:
    prob_one: Callable[[torch.Tensor], torch.Tensor]
    ood_score: Callable[[torch.Tensor], torch.Tensor]
    score_label: str


BuilderFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], FittedClassifier]


def make_moons(n: int, noise: float, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    n0 = n // 2
    n1 = n - n0
    a0 = torch.linspace(0, math.pi, n0)
    a1 = torch.linspace(0, math.pi, n1)
    x0 = torch.stack([torch.cos(a0), torch.sin(a0)], -1)
    x1 = torch.stack([1.0 - torch.cos(a1), 0.5 - torch.sin(a1)], -1)
    x = torch.cat([x0, x1], 0) + noise * torch.randn(n, 2, generator=g)
    y = torch.cat([torch.zeros(n0, dtype=torch.long), torch.ones(n1, dtype=torch.long)])
    return x, y


def make_checkerboard(
    n: int, flip_prob: float, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.rand(n, 2, generator=g) * 3.0 - 1.5
    ix = torch.floor(x[:, 0] + 1.5).long().clamp(0, 2)
    iy = torch.floor(x[:, 1] + 1.5).long().clamp(0, 2)
    y = (ix + iy) % 2
    flip = torch.rand(n, generator=g) < flip_prob
    return x, torch.where(flip, 1 - y, y)


def make_spirals(
    n: int, noise: float, turns: float, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    n0 = n // 2
    n1 = n - n0
    t0 = torch.linspace(0.25, 1.0, n0) * turns * 2 * math.pi
    t1 = torch.linspace(0.25, 1.0, n1) * turns * 2 * math.pi
    r0 = t0 / (turns * 2 * math.pi)
    r1 = t1 / (turns * 2 * math.pi)
    x0 = torch.stack([r0 * torch.cos(t0), r0 * torch.sin(t0)], -1)
    x1 = torch.stack([r1 * torch.cos(t1 + math.pi), r1 * torch.sin(t1 + math.pi)], -1)
    x = torch.cat([x0, x1], 0) + noise * torch.randn(n, 2, generator=g)
    y = torch.cat([torch.zeros(n0, dtype=torch.long), torch.ones(n1, dtype=torch.long)])
    return x, y


def make_clusters(n: int, noise: float, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    q = n // 4
    centres = torch.tensor([[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [2.0, -2.0]])
    labels = (0, 0, 1, 1)
    xs = [c + noise * torch.randn(q, 2, generator=g) for c in centres]
    ys = [torch.full((q,), label, dtype=torch.long) for label in labels]
    return torch.cat(xs, 0), torch.cat(ys, 0)


def split_dataset(
    name: str,
    x: torch.Tensor,
    y: torch.Tensor,
    g: torch.Generator,
    *,
    n_train: int = 400,
    n_val: int = 200,
) -> Dataset:
    perm = torch.randperm(len(x), generator=g)
    x, y = x[perm], y[perm]
    x_train, y_train = x[:n_train], y[:n_train]
    x_val, y_val = x[n_train : n_train + n_val], y[n_train : n_train + n_val]
    x_test, y_test = x[n_train + n_val :], y[n_train + n_val :]
    loc = x_train.mean(0, keepdim=True)
    scale = x_train.std(0, keepdim=True).clamp_min(1e-6)
    rad = 3.2 + 1.0 * torch.rand(1000, generator=g)
    ang = 2 * math.pi * torch.rand(1000, generator=g)
    x_ood = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], -1)
    return Dataset(
        name=name,
        x_train=(x_train - loc) / scale,
        y_train=y_train,
        x_val=(x_val - loc) / scale,
        y_val=y_val,
        x_test=(x_test - loc) / scale,
        y_test=y_test,
        x_ood=x_ood,
    )


def binary_nll(p1: torch.Tensor, y: torch.Tensor) -> float:
    """Mean binary negative log likelihood from predicted ``P(y = 1 | x)``."""
    p = p1.clamp(1e-6, 1.0 - 1e-6)
    yf = y.float()
    return float(-(yf * torch.log(p) + (1.0 - yf) * torch.log(1.0 - p)).mean())


def prob_uncertainty(p1: torch.Tensor) -> torch.Tensor:
    """``1 - max(p, 1 - p)``: 0 when certain, 0.5 when maximally uncertain."""
    return 1.0 - torch.maximum(p1, 1.0 - p1)


def ood_auroc(id_score: torch.Tensor, ood_score: torch.Tensor) -> float:
    """AUROC for separating unfamiliar inputs (higher score) from test inputs."""
    above = (ood_score[:, None] > id_score[None, :]).double()
    ties = 0.5 * (ood_score[:, None] == id_score[None, :]).double()
    return float((above + ties).mean())


gen = torch.Generator().manual_seed(0)
datasets = [
    split_dataset("Noisy moons", *make_moons(1600, 0.30, gen), gen),
    split_dataset("Checkerboard", *make_checkerboard(1600, 0.04, gen), gen),
    split_dataset("Two spirals", *make_spirals(1600, 0.10, 1.25, gen), gen),
    split_dataset("Clusters", *make_clusters(1600, 0.55, gen), gen),
]


# %%
# Eight Kleros classifiers
# ------------------------
# Neural backbones share the same 4-block, 64-wide residual architecture so that neither
# the plain baseline nor the Bayesian last-layer heads are handicapped. Spectral models
# swap :class:`torch.nn.Linear` for :class:`~kleros.layers.SpectralLinear` (``coeff=0.95``)
# to keep feature distances faithful to input distances. Every model trains with Adam and
# keeps the checkpoint with the lowest validation NLL.
class ResidualBlock(nn.Module):
    """One residual block, plain or spectrally normalised."""

    def __init__(self, width: int, *, spectral: bool) -> None:
        super().__init__()
        if spectral:
            self.linear: nn.Module = kleros.layers.SpectralLinear(
                in_features=width, out_features=width, coeff=0.95
            )
        else:
            self.linear = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.relu(self.linear(x))


def make_resnet(*, width: int = 64, depth: int = 4, spectral: bool = False) -> nn.Sequential:
    first: nn.Module = (
        kleros.layers.SpectralLinear(in_features=2, out_features=width, coeff=0.95)
        if spectral
        else nn.Linear(2, width)
    )
    return nn.Sequential(first, *[ResidualBlock(width, spectral=spectral) for _ in range(depth)])


def train_early_stop(
    model: nn.Module,
    step_loss: Callable[[], torch.Tensor],
    val_prob: Callable[[], torch.Tensor],
    y_val: torch.Tensor,
    *,
    max_steps: int = 1600,
    lr: float = 3e-3,
    eval_every: int = 25,
    patience: int = 14,
) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_nll, best_state, stale = math.inf, None, 0
    for step in range(1, max_steps + 1):
        model.train()
        optimizer.zero_grad()
        step_loss().backward()
        optimizer.step()
        if step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                score = binary_nll(val_prob(), y_val)
            if score < best_nll - 1e-4:
                best_nll = score
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()


def fit_plain_bernoulli(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    head = kleros.layers.IndependentBernoulli()
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(make_resnet(spectral=False), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    train_early_stop(
        model,
        lambda: loss_fn(model(x_train), y_train),
        lambda: head.mean(model(x_val)),
        y_val,
    )

    def prob_one(x: torch.Tensor) -> torch.Tensor:
        return head.mean(model(x))

    return FittedClassifier(prob_one, lambda x: prob_uncertainty(prob_one(x)), "1 − max p")


def fit_bayesian_mlp(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    head = kleros.layers.IndependentBernoulli()
    model = nn.Sequential(
        kleros.layers.BayesianLinear(in_features=2, out_features=32, prior_scale=2.0),
        nn.SiLU(),
        kleros.layers.BayesianLinear(in_features=32, out_features=32, prior_scale=2.0),
        nn.SiLU(),
        kleros.layers.BayesianLinear(in_features=32, out_features=head.input_size, prior_scale=2.0),
        head,
    )
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(x_train), kl_weight=0.25)

    def val_prob() -> torch.Tensor:
        torch.manual_seed(2)
        return head.mean(kleros.infer.mc_predict(model, x_val, num_samples=64)).mean(0)

    train_early_stop(
        model,
        lambda: loss_fn(model(x_train), y_train),
        val_prob,
        y_val,
        max_steps=2000,
        lr=1e-2,
        eval_every=40,
        patience=15,
    )

    def mc_params(x: torch.Tensor) -> dict[str, torch.Tensor]:
        torch.manual_seed(2)
        return kleros.infer.mc_predict(model, x, num_samples=256)

    return FittedClassifier(
        lambda x: head.mean(mc_params(x)).mean(0),
        lambda x: mc_params(x)["logits"].std(0),
        "logit std",
    )


def fit_vib(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    code_size, beta = 8, 0.05
    code_head = kleros.layers.IndependentNormal(event_shape=code_size)
    code_proj = nn.Linear(64, code_head.input_size)
    encoder = nn.Sequential(make_resnet(spectral=False), code_proj, code_head)
    label_head = kleros.layers.IndependentBernoulli()
    label_proj = nn.Linear(code_size, label_head.input_size)
    classifier = nn.Sequential(label_proj, label_head)
    marginal = kleros.layers.MixtureMultivariateNormalDiag(event_shape=code_size, num_components=8)
    marginal_raw = nn.Parameter(0.1 * torch.randn(1, marginal.input_size))
    model = nn.ModuleDict({"encoder": encoder, "classifier": classifier, "marginal": marginal})
    model.register_parameter("marginal_raw", marginal_raw)
    loss_y = kleros.losses.NLLLoss(label_head)

    def components(n: int) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        m = marginal(marginal_raw.expand(n, -1))
        locs, scales = m["loc"].unbind(-1), m["scale"].unbind(-1)
        parts = [{"loc": loc, "scale": scale} for loc, scale in zip(locs, scales, strict=True)]
        return m["logits"].log_softmax(-1), parts

    def rate_bound(q: dict[str, torch.Tensor]) -> torch.Tensor:
        log_w, parts = components(len(q["loc"]))
        kl = torch.stack([code_head.kl_divergence(q, p).sum(-1) for p in parts], -1)
        return -torch.logsumexp(log_w - kl, -1)

    def step_loss() -> torch.Tensor:
        q = encoder(x_train)
        z = code_head.rsample(q)
        log_w, parts = components(len(z))
        log_m = torch.stack([code_head.log_prob(p, z).sum(-1) for p in parts], -1)
        rate = code_head.log_prob(q, z).sum(-1) - torch.logsumexp(log_w + log_m, -1)
        return loss_y(classifier(z), y_train) + beta * rate.mean()

    train_early_stop(
        model,
        step_loss,
        lambda: label_head.mean(classifier(encoder(x_val)["loc"])),
        y_val,
    )
    return FittedClassifier(
        lambda x: label_head.mean(classifier(encoder(x)["loc"])),
        lambda x: rate_bound(encoder(x)),
        "rate bound",
    )


def fit_vbll_disc(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    backbone = make_resnet(spectral=True)
    head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        in_features=64, num_categories=2, prior_scale=1.0
    )
    model = nn.Sequential(backbone, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(x_train))
    train_early_stop(
        model,
        lambda: loss_fn(model(x_train), y_train),
        lambda: head.probs(model(x_val))[:, 1],
        y_val,
        lr=5e-3,
    )
    return FittedClassifier(
        lambda x: head.probs(model(x))[:, 1],
        lambda x: head.epistemic_stddev(model(x)),
        "epistemic std",
    )


def fit_vbll_gen(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    backbone = make_resnet(spectral=True)
    head = kleros.layers.VariationalGenerativeClassificationCategorical(
        in_features=64, num_categories=2
    )
    model = nn.Sequential(backbone, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(x_train))
    train_early_stop(
        model,
        lambda: loss_fn(model(x_train), y_train),
        lambda: head.probs(model(x_val))[:, 1],
        y_val,
        lr=5e-3,
    )
    with torch.no_grad():
        head.estimate_feature_density_([(backbone(x_train), y_train)])
    return FittedClassifier(
        lambda x: head.probs(model(x))[:, 1],
        lambda x: -head.feature_log_density(model(x)),
        "−feature density",
    )


def fit_rff_vbll(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    rff = kleros.layers.RandomFourierFeatures(in_features=2, out_features=256)
    rff.estimate_lengthscale_(x_train)
    head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
        in_features=256, num_categories=2, prior_scale=1.0
    )
    model = nn.Sequential(rff, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(x_train))
    train_early_stop(
        model,
        lambda: loss_fn(model(x_train), y_train),
        lambda: head.probs(model(x_val))[:, 1],
        y_val,
        max_steps=800,
    )
    with torch.no_grad():
        head.fit_posterior_([(rff(x_train), y_train)])

    def prob_one(x: torch.Tensor) -> torch.Tensor:
        return head.probs(model(x))[:, 1]

    return FittedClassifier(prob_one, lambda x: prob_uncertainty(prob_one(x)), "1 − max p")


def fit_sparse_gp(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    head = kleros.layers.SparseGPClassificationCategorical(
        in_features=2, num_categories=2, num_inducing=40
    )
    with torch.no_grad():
        head.init_inducing_(x_train)
    loss_fn = kleros.losses.ELBOLoss(head, head, num_train=len(x_train))
    train_early_stop(
        head,
        lambda: loss_fn(head(x_train), y_train),
        lambda: head.probs(head(x_val))[:, 1],
        y_val,
        max_steps=1000,
        lr=1e-2,
    )
    with torch.no_grad():
        head.estimate_feature_density_([(x_train, y_train)])
    return FittedClassifier(
        lambda x: head.probs(head(x))[:, 1],
        lambda x: head.entropy(head(x)),
        "entropy",
    )


def fit_ple_tabm(
    x_train: torch.Tensor, y_train: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor
) -> FittedClassifier:
    torch.manual_seed(1)
    k, embedding_dim = 32, 8
    embeddings = kleros.layers.PiecewiseLinearEmbeddings(
        num_features=2, embedding_dim=embedding_dim, num_bins=12, activation=True
    )
    embeddings.estimate_bins_(x_train)
    member = kleros.layers.IndependentBernoulli()
    head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=k)
    backbone = kleros.layers.TabMBackbone(
        in_features=embeddings.output_shape.numel(),
        feature_sizes=embedding_dim,
        ensemble_size=k,
        num_layers=2,
        hidden_size=32,
        activation="relu",
    )
    proj = kleros.layers.LinearEnsemble(
        in_features=backbone.hidden_size, out_features=head.input_size, ensemble_size=k
    )
    model = nn.Sequential(embeddings, nn.Flatten(-2), backbone, proj, head)
    loss_fn = kleros.losses.NLLLoss(head.member)
    y_members = head.member_target(y_train)
    train_early_stop(
        model,
        lambda: loss_fn(model(x_train), y_members),
        lambda: head.mean(model(x_val)),
        y_val,
    )
    return FittedClassifier(
        lambda x: head.mean(model(x)),
        lambda x: model(x)["logits"].std(1),
        "member logit std",
    )


classifiers: list[tuple[str, BuilderFn]] = [
    ("Plain MLP\n(Bernoulli)", fit_plain_bernoulli),
    ("Bayesian MLP\n(BayesianLinear)", fit_bayesian_mlp),
    ("VIB\n(mixture prior)", fit_vib),
    ("Spectral +\nVBLL disc.", fit_vbll_disc),
    ("Spectral +\nVBLL gen.", fit_vbll_gen),
    ("RFF +\nVBLL", fit_rff_vbll),
    ("Sparse GP", fit_sparse_gp),
    ("PLE + TabM\n(Bernoulli)", fit_ple_tabm),
]


# %%
# Decision boundaries and predictive probabilities
# ------------------------------------------------
# Each row is one dataset, padded by 1.5 standard deviations beyond the data so both the
# decision boundary and the behaviour outside the data are visible. Every panel reports
# three numbers on held-out sets: in-distribution test **accuracy** and **NLL** (1 000
# points) and **OOD AUROC** (separating the outer ring from the test set with each
# model's own uncertainty score).
cm_prob = plt.cm.RdBu
cm_bright = ListedColormap(["#D62728", "#1F77B4"])

fig, axes = plt.subplots(
    len(datasets),
    len(classifiers) + 1,
    figsize=(24.0, 11.2),
    squeeze=False,
)

nll_grid = np.zeros((len(datasets), len(classifiers)))
prob_ood_grid = np.zeros((len(datasets), len(classifiers)))
native_ood_grid = np.zeros((len(datasets), len(classifiers)))
score_labels: list[str] = [""] * len(classifiers)

for row, ds in enumerate(datasets):
    x_min = float(ds.x_train[:, 0].min()) - 1.5
    x_max = float(ds.x_train[:, 0].max()) + 1.5
    y_min = float(ds.x_train[:, 1].min()) - 1.5
    y_max = float(ds.x_train[:, 1].max()) + 1.5
    gx, gy = torch.meshgrid(
        torch.linspace(x_min, x_max, 100),
        torch.linspace(y_min, y_max, 100),
        indexing="xy",
    )
    grid = torch.stack([gx.flatten(), gy.flatten()], -1)

    ax = axes[row, 0]
    if row == 0:
        ax.set_title("Input data", fontsize=11)
    ax.scatter(
        ds.x_train[:, 0], ds.x_train[:, 1], c=ds.y_train, cmap=cm_bright, edgecolors="k", s=14
    )
    ax.scatter(
        ds.x_test[:200, 0],
        ds.x_test[:200, 1],
        c=ds.y_test[:200],
        cmap=cm_bright,
        edgecolors="k",
        alpha=0.35,
        s=14,
    )
    ax.set_ylabel(ds.name, fontsize=11)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(())
    ax.set_yticks(())

    print(f"\n=== {ds.name} ===")
    for col, (clf_name, builder) in enumerate(classifiers):
        fitted = builder(ds.x_train, ds.y_train, ds.x_val, ds.y_val)
        score_labels[col] = fitted.score_label
        with torch.no_grad():
            p_test = fitted.prob_one(ds.x_test)
            p_ood = fitted.prob_one(ds.x_ood)
            u_test = fitted.ood_score(ds.x_test)
            u_ood = fitted.ood_score(ds.x_ood)
            accuracy = float(((p_test >= 0.5).long() == ds.y_test).float().mean())
            nll = binary_nll(p_test, ds.y_test)
            auroc_prob = ood_auroc(prob_uncertainty(p_test), prob_uncertainty(p_ood))
            auroc_native = ood_auroc(u_test, u_ood)
            p1_grid = fitted.prob_one(grid).reshape(gx.shape)

        nll_grid[row, col] = nll
        prob_ood_grid[row, col] = auroc_prob
        native_ood_grid[row, col] = auroc_native
        short_name = clf_name.replace("\n", " ")
        print(
            f"  {short_name:30s} | acc {accuracy:.3f} | NLL {nll:.3f} "
            f"| OOD(p) {auroc_prob:.2f} | OOD({fitted.score_label}) {auroc_native:.2f}"
        )

        ax = axes[row, col + 1]
        contour = ax.contourf(
            gx, gy, p1_grid, levels=torch.linspace(0, 1, 21), cmap=cm_prob, alpha=0.85
        )
        ax.scatter(
            ds.x_train[:, 0], ds.x_train[:, 1], c=ds.y_train, cmap=cm_bright, edgecolors="k", s=12
        )
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(())
        ax.set_yticks(())
        if row == 0:
            ax.set_title(clf_name, fontsize=10.5)
        ax.text(
            x_max - 0.15,
            y_min + 0.15,
            f"acc {accuracy:.2f}\nNLL {nll:.2f}\nOOD {auroc_native:.2f}",
            size=8.5,
            horizontalalignment="right",
            verticalalignment="bottom",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "none",
            },
        )

fig.tight_layout(rect=(0.0, 0.0, 0.945, 1.0))
cbar_ax = fig.add_axes((0.953, 0.10, 0.010, 0.80))
cbar = fig.colorbar(contour, cax=cbar_ax, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
cbar.set_label(r"$P(y = 1 \mid x)$", fontsize=11)
plt.show()


# %%
# In-distribution calibration vs. out-of-distribution detection
# -------------------------------------------------------------
# Reading the contours alongside the summary below highlights the trade-off between
# in-distribution fit and out-of-distribution awareness:
#
# * **Left**: test NLL on each dataset (lower is better). Every classifier fits smooth
#   boundaries closely, while ``PLE + TabM`` pulls clearly ahead on the sharp, axis-aligned
#   ``Checkerboard``.
# * **Right**: mean outer-ring OOD AUROC across the four datasets (higher is better; 0.5
#   is chance). Only kernel/GP models (``RFF + VBLL`` and ``Sparse GP``) make the predicted
#   probability itself revert toward 0.5 far from the data. Neural models need their own
#   uncertainty score — ``epistemic std`` (VBLL disc.), ``−feature density`` (VBLL gen.),
#   ``rate bound`` (VIB), or logit spread (Bayesian MLP, PLE + TabM) — to separate
#   unfamiliar inputs cleanly.
short_names = [
    f"{name.replace(chr(10), ' ')}\n[{label}]"
    for (name, _), label in zip(classifiers, score_labels, strict=True)
]
y_pos = np.arange(len(classifiers))

fig_sum, (ax_nll, ax_ood) = plt.subplots(1, 2, figsize=(13.8, 5.4), sharey=True)

bar_h = 0.19
ds_colors = ("#4C72B0", "#DD8452", "#55A868", "#8172B3")
for i, (ds, color) in enumerate(zip(datasets, ds_colors, strict=True)):
    offset = (i - 1.5) * bar_h
    ax_nll.barh(y_pos + offset, nll_grid[i], height=bar_h, label=ds.name, color=color)
ax_nll.set_yticks(y_pos)
ax_nll.set_yticklabels(short_names, fontsize=8.5)
ax_nll.invert_yaxis()
ax_nll.set_xlabel("Test NLL (lower is better)")
ax_nll.set_title("In-distribution calibration", pad=30)
ax_nll.grid(axis="x", alpha=0.3)
ax_nll.legend(
    fontsize=8,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=4,
    frameon=False,
)

bar_h_ood = 0.34
ax_ood.barh(
    y_pos - bar_h_ood / 2,
    prob_ood_grid.mean(0),
    height=bar_h_ood,
    label="From probability (1 − max p)",
    color="#A6CEE3",
)
ax_ood.barh(
    y_pos + bar_h_ood / 2,
    native_ood_grid.mean(0),
    height=bar_h_ood,
    label="From model's own score [bracketed]",
    color="#1F78B4",
)
ax_ood.axvline(0.5, color="0.4", linestyle="--", linewidth=1)
ax_ood.set_xlim(0.0, 1.05)
ax_ood.set_xlabel("Mean outer-ring OOD AUROC (higher is better; 0.5 = chance)")
ax_ood.set_title("Out-of-distribution detection", pad=30)
ax_ood.grid(axis="x", alpha=0.3)
ax_ood.legend(
    fontsize=8,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.01),
    ncol=2,
    frameon=False,
)

fig_sum.tight_layout()
plt.show()

# %%
# Recalibrating with temperature scaling
# --------------------------------------
# The Bernoulli and categorical heads have a ``temperature`` that divides their logits,
# 1 after construction. ``fit_temperature_(raw, y)`` fits it on held-out rows by
# minimising their NLL, without touching the network: ``raw`` is the output of the
# network without its head. The members of an ensemble such as ``PLE + TabM`` share one
# temperature in the same way.
#
# The plain MLP is fitted twice on every dataset: with the early stopping used above,
# and for a fixed 3 000 Adam steps without it, as networks often are. Both fit the
# temperature on the 200 validation rows. The expected calibration error (ECE) uses 10
# bins with equal numbers of the 1 000 test points.
_probe = kleros.layers.IndependentBernoulli()  # reads any P(y = 1 | x) as a Bernoulli head


def calibration_error(p1: torch.Tensor, y: torch.Tensor) -> float:
    """ECE of P(y = 1 | x) over 10 equal-count bins."""
    logits = torch.logit(p1.clamp(1e-6, 1.0 - 1e-6))
    result = kleros.metrics.reliability(
        _probe,
        {"logits": logits},
        y,
        n_bins=10,
        binning="quantile",
        generator=torch.Generator().manual_seed(0),
    )
    return float(result["ece"])


def fit_plain_mlp(
    ds: Dataset, *, early_stopping: bool
) -> tuple[kleros.layers.IndependentBernoulli, nn.Module]:
    """Return the head and the network without it, trained with or without early stopping."""
    torch.manual_seed(1)
    head = kleros.layers.IndependentBernoulli()
    proj = nn.Linear(64, head.input_size)  # created first, as in fit_plain_bernoulli
    body = nn.Sequential(make_resnet(spectral=False), proj)
    model = nn.Sequential(body, head)
    loss_fn = kleros.losses.NLLLoss(head)
    if early_stopping:
        train_early_stop(
            model,
            lambda: loss_fn(model(ds.x_train), ds.y_train),
            lambda: head.mean(model(ds.x_val)),
            ds.y_val,
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(3000):
            optimizer.zero_grad()
            loss_fn(model(ds.x_train), ds.y_train).backward()
            optimizer.step()
        model.eval()
    return head, body


variants = {"early stopping": True, "no early stopping": False}
print(f"{'dataset':13s} {'plain MLP':18s} {'T':>6s} {'test NLL':>15s} {'test ECE':>15s}")
for ds in datasets:
    for variant, early_stopping in variants.items():
        head, body = fit_plain_mlp(ds, early_stopping=early_stopping)
        with torch.no_grad():
            p_before = head.mean(head(body(ds.x_test)))
            temperature = float(head.fit_temperature_(body(ds.x_val), ds.y_val).temperature)
            p_after = head.mean(head(body(ds.x_test)))
        print(
            f"{ds.name:13s} {variant:18s} {temperature:6.2f} "
            f"{binary_nll(p_before, ds.y_test):6.3f} -> {binary_nll(p_after, ds.y_test):5.3f} "
            f"{calibration_error(p_before, ds.y_test):6.3f} -> "
            f"{calibration_error(p_after, ds.y_test):5.3f}"
        )

# %%
# With early stopping on the validation NLL, the plain MLP is already close to
# calibrated: its temperature stays between 0.7 and 1.6 and the test NLL moves by less
# than 10 %, in either direction, except on ``Two spirals`` (16 % lower), where it is
# underconfident and ``T`` below 1 sharpens it. Without early stopping it fits the
# noise of the training points and grows far too confident: temperatures of 2.6 to 13
# divide its logits, and its test NLL falls by up to 69 %.
#
# Dividing the logits by a positive temperature keeps their sign, so every point keeps
# its predicted class: the decision boundary, the accuracy and the order of the
# uncertainty scores do not change, only how confident the probabilities are.

# %%
# What the comparison shows
# -------------------------
# No single classifier wins on every axis; each family trades off in-distribution fit,
# out-of-distribution behaviour and inference cost:
#
# * **Plain MLP (IndependentBernoulli)** is fast and well-calibrated in-distribution, but
#   grows *more* confident far from the training data (mean OOD AUROC well below 0.5).
# * **Bayesian MLP (BayesianLinear)** softens predictions near boundaries and its MC logit
#   spread flags outer OOD inputs reliably without needing spectral layers or kernels, at
#   the cost of Monte Carlo draws at inference.
# * **VIB (mixture prior)** matches the plain MLP in-distribution (and resists boundary
#   noise well on ``Checkerboard`` and ``Two spirals``) while its closed-form rate bound
#   detects outer OOD in one deterministic pass.
# * **Spectral + VBLL discriminative** and **Spectral + VBLL generative** keep
#   deterministic single-pass inference and ONNX export while achieving near-perfect outer
#   OOD AUROC via ``epistemic_stddev`` and ``feature_log_density``, though their predicted
#   probabilities stay directional along rays leaving the data. For holes enclosed between
#   classes, prefer the generative head's ``feature_log_density`` (see
#   :ref:`sphx_glr_auto_examples_plot_variational_classification.py`).
# * **RFF + VBLL** and **Sparse GP** operate directly on Euclidean distances: they are the
#   only models whose *probabilities themselves* return smoothly to 0.5 everywhere outside
#   the data and between clusters, at the price of smoothing sharp axis-aligned corners
#   slightly on ``Checkerboard``.
# * **PLE + TabM (IndependentBernoulli)** is the clear winner on the axis-aligned
#   ``Checkerboard`` and top-tier on in-distribution calibration across every task in one
#   forward pass; its ensemble logit spread flags outer OOD inputs, though like an MLP its
#   predicted probabilities remain confident far outside the training box.
# * **Temperature scaling** (``fit_temperature_``) recalibrates a Bernoulli or
#   categorical head on held-out rows after training. It matters for a network trained
#   until it is overconfident, here the plain MLP without early stopping, and changes
#   little on a network early-stopped on the same validation NLL. It never changes the
#   predicted class of a single head.
