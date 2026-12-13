"""
Unfamiliar or ambiguous? A sparse GP classifier
===============================================

A classifier that says "I am not sure" can mean two things. The input may lie between two
classes, where the labels themselves overlap: the uncertainty is aleatoric, and more data
would not remove it. Or the input may be unlike anything in the training data: the
uncertainty is epistemic, and the prediction should not be trusted at all.
:class:`~kleros.layers.SparseGPClassificationCategorical` serves the two separately, from
one deterministic forward pass: the predictive ``entropy``, high for both, and the
``feature_log_density`` of the features, low only for unfamiliar inputs.

Three classes of 2-D points overlap at their edges. Unfamiliar inputs are a ring outside
the data and the hole between the classes, which a linear last layer misses.
"""

# %%
# Data
# ----
import math

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

K = 3


def blobs(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.randint(0, K, (n,))
    angle = 2 * math.pi * y / K
    centre = 3 * torch.stack([torch.cos(angle), torch.sin(angle)], -1)
    return centre + 1.0 * torch.randn(n, 2), y


def ring(n: int, low: float, high: float) -> torch.Tensor:
    radius = low + (high - low) * torch.rand(n)
    angle = 2 * math.pi * torch.rand(n)
    return radius[:, None] * torch.stack([torch.cos(angle), torch.sin(angle)], -1)


torch.manual_seed(0)
x_train, y_train = blobs(3000)
x_test, y_test = blobs(2000)
unfamiliar = {"outside the data": ring(2000, 8, 12), "between the classes": ring(2000, 0, 0.6)}
x_val, _ = blobs(2000)  # held-out data for the reference of ood_rank


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.linear = kleros.layers.SpectralLinear(
            in_features=width, out_features=width, coeff=0.95
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.linear(x))


def backbone() -> nn.Module:
    first = kleros.layers.SpectralLinear(in_features=2, out_features=64, coeff=0.95)
    return nn.Sequential(first, *[Block(64) for _ in range(4)])


# %%
# Training
# --------
# Three heads on the same spectral backbone: a Bayesian linear last layer, and the sparse
# GP head trained with each of its two objectives. ``expected_nll="jensen"`` (the default)
# penalises the latent variance everywhere, so the features cover the data tightly;
# ``"delta"`` leaves the variance free where the prediction is confident, as Monte Carlo
# training does. After training, ``estimate_feature_density_`` fits one Gaussian per class
# to the training features, and ``estimate_ood_reference_`` stores the quantiles of the
# density on held-out validation features, for ``ood_rank``.


def train(kind: str) -> tuple[nn.Module, nn.Module, kleros.layers.DistributionHead]:
    torch.manual_seed(1)
    body = backbone()
    if kind == "variational":
        head = kleros.layers.VariationalDiscriminativeClassificationCategorical(
            in_features=64, num_categories=K
        )
    else:
        head = kleros.layers.SparseGPClassificationCategorical(
            in_features=64, num_categories=K, num_inducing=20, expected_nll=kind
        )
        with torch.no_grad():
            head.init_inducing_(body(x_train))
    model = nn.Sequential(body, head)
    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2000):
        batch = torch.randint(0, len(y_train), (256,))
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
    model.eval()
    if kind != "variational":
        with torch.no_grad():
            head.estimate_feature_density_([(body(x_train), y_train)])
            head.estimate_ood_reference_(body(x_val))
    return model, body, head


models = {kind: train(kind) for kind in ("variational", "jensen", "delta")}

# %%
# Accuracy and scores
# -------------------
# Accuracy and negative log likelihood (NLL) on test data, then the area under the ROC
# curve (AUROC) of each score for telling test inputs from unfamiliar ones. The
# variational head has no fitted density; its score is its epistemic standard deviation.


def auroc(familiar: torch.Tensor, other: torch.Tensor) -> float:
    return float((other[:, None] > familiar[None, :]).double().mean())


def entropy(head, p) -> torch.Tensor:
    probs = head.probs(p)
    return -(probs * torch.log(probs.clamp_min(1e-30))).sum(-1)


def own_score(head, p) -> torch.Tensor:
    if isinstance(head, kleros.layers.SparseGPClassificationCategorical):
        return -head.feature_log_density(p)
    return head.epistemic_stddev(p)


for kind, (model, _, head) in models.items():
    with torch.no_grad():
        p = model(x_test)
        accuracy = float((head.mode(p) == y_test).float().mean())
        nll = float(-head.log_prob(p, y_test).mean())
        line = f"{kind:>11}: accuracy {accuracy:.3f}, NLL {nll:.3f}; AUROC"
        for region, xs in unfamiliar.items():
            q = model(xs)
            line += (
                f" | {region}: entropy {auroc(entropy(head, p), entropy(head, q)):.3f}, "
                f"own score {auroc(own_score(head, p), own_score(head, q)):.3f}"
            )
    print(line)

# %%
# A threshold that transfers
# --------------------------
# The density is in nats of a fitted Gaussian in 64 dimensions: its level depends on the
# model, and so would any threshold on it. ``ood_rank`` is the share of validation inputs
# more familiar than the input, so ``ood_rank > 0.99`` flags about 1 % of new inputs from
# the training distribution, whatever the model. Here it also flags every input outside the
# data, and about half of those in the hole, which lies only three standard deviations
# from each class.
for kind in ("jensen", "delta"):
    model, _, head = models[kind]
    with torch.no_grad():
        flagged = {
            region: float((head.ood_rank(model(xs)) > 0.99).float().mean())
            for region, xs in {"test data": x_test, **unfamiliar}.items()
        }
    print(f"{kind:>6}: share with ood_rank > 0.99:", {r: f"{v:.3f}" for r, v in flagged.items()})

# %%
# Reading the two outputs together
# --------------------------------
# The entropy (left) is high on the borders between classes and away from the data. The
# feature density of the GP head (right) is high wherever there is training data, borders
# included, and falls outside the data and in the hole between the classes. Together they
# say which uncertainty an input carries.
model, _, head = models["jensen"]
grid = torch.linspace(-12, 12, 241)
gx, gy = torch.meshgrid(grid, grid, indexing="xy")
with torch.no_grad():
    p = model(torch.stack([gx.flatten(), gy.flatten()], -1))
    maps = {
        "entropy (nats)": head.entropy(p).reshape(gx.shape),
        "feature_log_density": head.feature_log_density(p).clamp_min(-60).reshape(gx.shape),
    }
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, (title, values) in zip(axes, maps.items(), strict=True):
    image = ax.pcolormesh(gx, gy, values, shading="auto", cmap="viridis")
    ax.scatter(*x_train[:300].T, c=y_train[:300], s=3, cmap="Set1", alpha=0.6)
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.colorbar(image, ax=ax, shrink=0.8)
fig.tight_layout()
plt.show()

# %%
# The decision rule of deep deterministic uncertainty, with thresholds chosen on
# held-out data (``ood_rank`` above 0.99, say, for a low density):
#
# =================== ============ =====================================================
# feature density     entropy      reading
# =================== ============ =====================================================
# low                 any          unfamiliar input: do not trust the prediction
# high                high         familiar but ambiguous: defer to a human
# high                low          trustworthy prediction
# =================== ============ =====================================================
#
# On this task all three heads classify equally well; the GP heads' test NLL is a little
# higher. They differ away from the data. The variational head stays confident outside it
# (the AUROC of its entropy is about 0.2: lower than on test data), and its epistemic
# score separates the hole between the classes less well (about 0.86). The GP heads'
# entropy rises away from the data (AUROC about 0.98), and their feature density separates
# both regions (1.0 and about 0.99).
#
# The two objectives agree here. On MNIST against FashionMNIST (design 0006, G3)
# ``"jensen"`` gives the better density score (AUROC 0.993 against 0.984) and ``"delta"``
# the better entropy (0.94 against 0.86): choose ``"jensen"`` when the density is the score
# that matters, ``"delta"`` when the entropy is. All outputs export:
# ``kleros.serving.export_onnx(model, x[:2], "model.onnx", summaries=("probs", "entropy",
# "ood_rank"))``.
