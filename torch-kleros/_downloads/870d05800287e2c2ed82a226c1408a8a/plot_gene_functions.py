"""
Gene functions of yeast: a joint label head on real multi-label data
====================================================================

The yeast data of Elisseeff and Weston [1]_ hold 2,417 genes of *Saccharomyces
cerevisiae*. Each gene is described by 103 features, from micro-array expression data
and phylogenetic profiles, and belongs to some of 14 functional classes, the top level
of a hierarchy of gene functions. A gene has four classes on average, and the classes
go together: a gene that works in one stage of a process often works in the next. This
is the classic test of classifier chains (Read et al. [2]_), which predict the labels
one after another, each given the ones before.

Two heads predict the 14 labels from the same network:

* :class:`kleros.layers.IndependentBernoulli` with ``event_shape=14`` gives each label
  its own probability: binary relevance, one classifier per label.
* :class:`kleros.layers.AnyOrderCategorical` models the 14 labels jointly. Its own small
  network predicts every label from the features and any subset of the other labels; it
  is trained by visiting the labels in a random order, so it learns a chain in every
  order at once.

On real data there is no true model to compare with, so the heads are compared with
each other on held-out genes: the NLL of the whole label vector, the log loss of the
unknown labels when some are known, and whether sampled label sets look like real ones.

The example downloads the data (2.6 MB, from OpenML) on its first run.

References
----------
.. [1] Elisseeff, A. and Weston, J. (2001). A kernel method for multi-labelled
   classification. Advances in Neural Information Processing Systems 14, 681-687.
.. [2] Read, J., Pfahringer, B., Holmes, G. and Frank, E. (2011). Classifier chains for
   multi-label classification. Machine Learning, 85(3), 333-359.
   :doi:`10.1007/s10994-011-5256-5`
"""

# %%
# Download the data
# -----------------
# The file is cached in ``~/.cache/kleros`` and checked against its SHA-256. The genes
# are split at random into 1,300 for training, 300 for validation and 817 for the test;
# the features are standardised with the statistics of the training genes.
import copy
import hashlib
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)  # the joint head draws its own weights when it is built


def fetch(url: str, name: str, sha256: str) -> Path:
    path = Path.home() / ".cache" / "kleros" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {sha256}: delete it and rerun")
    return path


path = fetch(
    "https://openml.org/data/v1/download/4644190/yeast.arff",
    "yeast.arff",
    "65dc06ed72fa9c684fe411b1b5063afe155abc559e31190b3f4aacc3a523773e",
)
rows = [line.split(",") for line in path.read_text().split("@data", 1)[1].split()]
x = torch.tensor([[float(v) for v in r[:103]] for r in rows])
y = torch.tensor([[v.strip('"') == "TRUE" for v in r[103:]] for r in rows]).float()
E = y.shape[1]

perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
train, val, test = perm[:1300], perm[1300:1600], perm[1600:]
x = (x - x[train].mean(0)) / x[train].std(0)
label_sets = {tuple(r) for r in y.int().tolist()}
print(f"genes: {len(y)}, features: {x.shape[1]}, labels: {E}")
print(f"labels per gene: {float(y.sum(1).mean()):.2f}, distinct label sets: {len(label_sets)}")

# %%
# One network, two heads
# ----------------------
# The same network and training for both: one hidden layer of 128 units with dropout,
# AdamW with weight decay, 3,000 steps of 128 genes. With 1,300 training genes both
# heads overfit early, so the validation NLL is computed every 50 steps and the best
# weights are kept. The joint head sits in the model and its own weights train too.
# ``NLLLoss`` visits the labels of each gene in a random order while the model is in
# training mode; in eval mode the loss is the exact NLL in the order of the labels.


def fit(head: kleros.layers.DistributionHead) -> nn.Module:
    torch.manual_seed(0)
    proj = nn.Linear(128, head.input_size)
    model = nn.Sequential(nn.Linear(103, 128), nn.SiLU(), nn.Dropout(0.5), proj, head)
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    best, best_state = float("inf"), copy.deepcopy(model.state_dict())
    for step in range(1, 3001):
        model.train()
        batch = train[torch.randint(len(train), (128,))]
        optimizer.zero_grad()
        loss_fn(model(x[batch]), y[batch]).backward()
        optimizer.step()
        if step % 50 == 0:
            model.eval()
            with torch.no_grad():
                nll = float(loss_fn(model(x[val]), y[val]))
            if nll < best:
                best, best_state = nll, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval()


independent = kleros.layers.IndependentBernoulli(event_shape=E)
joint = kleros.layers.AnyOrderCategorical(event_shape=E, num_categories=2, hidden_size=64)
models = {"independent": fit(independent), "any-order": fit(joint)}
heads = {"independent": independent, "any-order": joint}

# %%
# Test NLL of the whole label vector
# ----------------------------------
# In nats per gene, on the 817 test genes.
x_test, y_test = x[test], y[test]
with torch.no_grad():
    for name, model in models.items():
        nll = heads[name].nll(model(x_test), y_test).mean()
        print(f"{name:>12}: {float(nll):.3f}")

# %%
# The independent head pays for every combination of labels that its product of
# probabilities spreads mass over; the joint head puts its mass on label sets that
# occur, and its NLL is far lower.
#
# Filling in the unknown labels
# -----------------------------
# Now some functions of each test gene are known, from earlier experiments, and the
# others are predicted: one pass of ``joint.conditional_probs(params, y, observed)``.
# The independent head can only repeat its probabilities given the features. The score
# is the log loss of each unknown label, for 0 to 13 known labels chosen at random.


def fill_in_loss(known: int, seed: int = 1) -> dict[str, float]:
    gen = torch.Generator().manual_seed(seed)
    rank = torch.rand(y_test.shape, generator=gen).argsort(-1).argsort(-1)
    observed = rank < known
    y_obs = torch.where(observed, y_test, torch.full_like(y_test, float("nan")))
    with torch.no_grad():
        params = models["any-order"](x_test)
        probs = {
            "independent": torch.sigmoid(models["independent"](x_test)["logits"]),
            "any-order": joint.conditional_probs(params, y_obs, observed)[..., 1],
        }
    out = {}
    for name, p in probs.items():
        p = p.clamp(1e-7, 1 - 1e-7)
        loss = -(y_test * p.log() + (1 - y_test) * (1 - p).log())
        out[name] = float(loss[~observed].mean())
    return out


losses = {k: fill_in_loss(k) for k in range(E)}
for k in (0, 3, 6, 9, 12):
    print(f"{k:>2} known labels:", {name: round(v, 3) for name, v in losses[k].items()})

# %%
# With no label known, both heads predict from the features alone and score almost
# alike, the independent head slightly lower. The joint head gains no edge there: it
# meets that question at one step of the 14 of each gene, the independent head at all
# of them. Each known label then lowers the joint head's loss
# on the others, well below the independent head's, which cannot use them.
#
# Samples that look like genes
# ----------------------------
# One draw of the 14 labels per test gene. A real gene has a label set that almost
# always occurs among the training genes too; the share of the test genes whose set
# does is the first line. A draw whose set never occurs in training is a combination
# of functions with no example in the data.
seen = {tuple(r) for r in y[train].int().tolist()}


def share_seen(labels: torch.Tensor) -> float:
    return sum(tuple(r) in seen for r in labels.int().tolist()) / len(labels)


shares = {"test genes": share_seen(y_test)}
with torch.no_grad():
    for name, model in models.items():
        draw = heads[name].sample(model(x_test), generator=torch.Generator().manual_seed(2))
        shares[name] = share_seen(draw)
for name, share in shares.items():
    print(f"{name:>12}: {share:.3f}")

# %%
# The independent head draws each label on its own coin, and most of its draws are
# combinations that no training gene has; most of the joint head's draws are sets
# that occur, though fewer than for the real test genes.
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=(3, 2))
for name, style in zip(models, ("C1o-", "C0s-"), strict=True):
    axes[0].plot(range(E), [losses[k][name] for k in range(E)], style, label=name)
axes[0].set_xlabel("known labels")
axes[0].set_ylabel("log loss of each unknown label")
axes[0].legend(fontsize=8)
axes[1].bar(range(3), list(shares.values()), color=("0.6", "C1", "C0"))
axes[1].set_xticks(range(3), list(shares))
axes[1].set_ylabel("label set occurs in training")
axes[1].set_ylim(0, 1)
fig.tight_layout()

# %%
# The joint head needs no change to serve: ``export_onnx`` exports ``probs`` and
# samples from uniform noise, like the head of
# :ref:`sphx_glr_auto_examples_plot_joint_labels.py`, which shows the same comparison
# on simulated tags with a known true model.
