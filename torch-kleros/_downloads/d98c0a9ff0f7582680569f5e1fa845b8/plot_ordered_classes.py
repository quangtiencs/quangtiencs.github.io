"""
Ordered classes from few labels: ordinal against categorical and normal heads
=============================================================================

The data are 6,497 wines, each with eleven measurements from a laboratory (acidity,
sugar, sulphates, alcohol, ...) and a sensory quality grade from 3 to 9, the median
of at least three assessors (Cortez et al., 2009; UCI Machine Learning Repository,
CC BY 4.0). The grades are ordered and very unequal: grades 5 and 6 hold three wines
out of four, grade 9 only five.

Three heads can model such a target:

* :class:`kleros.layers.IndependentCategorical` ignores the order: one logit per class,
  seven outputs, each class learned from its own examples.
* :class:`kleros.layers.IndependentNormal` treats the grade as a number; its
  probability of grade ``k`` is the mass between ``k - 0.5`` and ``k + 0.5``.
* :class:`kleros.layers.IndependentOrdinalLogistic` keeps the order without a metric:
  one location per wine moves the mass up or down the scale, and cutpoints shared by
  every row set the class widths.

With all the labels the three are close. With few, the ordinal head's structure pays:
it needs one output where the categorical head needs seven, and the rare grades borrow
strength from their neighbours.
"""

# %%
# Download the wines
# ------------------
# The file is cached in ``~/.cache/kleros`` and checked against its SHA-256.
import csv
import hashlib
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import kleros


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
    "https://archive.ics.uci.edu/static/public/186/data.csv",
    "wine_quality.csv",
    "428bd8df7313b159988405ae5e3be6d363993d73f7ffc2adedfdc1d496508191",
)
rows = list(csv.DictReader(path.open()))
names = [k for k in rows[0] if k not in ("quality", "color")]
x = torch.tensor([[float(r[k]) for k in names] + [float(r["color"] == "red")] for r in rows])
y = torch.tensor([float(r["quality"]) - 3 for r in rows])  # classes 0, ..., 6
K = 7
print("wines per grade 3 to 9:", torch.bincount(y.long(), minlength=K).tolist())

torch.manual_seed(0)
order = torch.randperm(len(y))
pool, test = order[: int(0.75 * len(y))], order[int(0.75 * len(y)) :]
x = (x - x[pool].mean(0)) / x[pool].std(0)


# %%
# One network, three heads
# ------------------------
# Every head gets the same network and the same training: 1,500 Adam steps, no early
# stopping. The ordinal head starts its cutpoints at the class shares of its training
# rows; the normal head standardises its target.
def make_head(name: str) -> kleros.layers.DistributionHead:
    if name == "Ordinal":
        return kleros.layers.IndependentOrdinalLogistic(num_categories=K)
    if name == "Categorical":
        return kleros.layers.IndependentCategorical(num_categories=K)
    return kleros.layers.IndependentNormal()


def fit(
    name: str, train: torch.Tensor, seed: int
) -> tuple[nn.Module, kleros.layers.DistributionHead]:
    head = make_head(name)
    if name == "Ordinal":
        head.estimate_class_cutpoints_(y[train])
    if name == "Normal":
        head.estimate_target_stats_(y[train])
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, head.input_size),
        head,
    )
    loss_fn = kleros.losses.NLLLoss(head)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(1500):
        batch = train[torch.randint(len(train), (min(256, len(train)),))]
        optimizer.zero_grad()
        loss_fn(model(x[batch]), y[batch]).backward()
        optimizer.step()
    return model.eval(), head


def class_probs(head: kleros.layers.DistributionHead, params: dict) -> torch.Tensor:
    """Probabilities of the K grades, shape (n, K)."""
    if isinstance(head, kleros.layers.IndependentNormal):
        upper = torch.arange(K, dtype=torch.float32) + 0.5  # grade k covers (k - 0.5, k + 0.5]
        wide = {k: v[:, None].expand(-1, K) for k, v in params.items()}
        c = head.cdf(wide, upper.expand(len(params["loc"]), K))
        c = torch.cat([torch.zeros_like(c[:, :1]), c[:, :-1], torch.ones_like(c[:, :1])], 1)
        return (c[:, 1:] - c[:, :-1]).clamp(min=1e-12)  # the outer grades take the tails
    return head.probs(params)


def grade_nll(
    head: kleros.layers.DistributionHead, params: dict, target: torch.Tensor
) -> torch.Tensor:
    """NLL of each grade, shape (n,); the class heads compute it in log space."""
    if isinstance(head, kleros.layers.IndependentNormal):
        probs = class_probs(head, params)
        return -probs.gather(1, target.long()[:, None]).log()[:, 0]
    return head.nll(params, target)


# %%
# Test NLL against the number of labelled wines
# ---------------------------------------------
# Each size is drawn three times from the training pool; the test wines stay the same.
# At 500 labels the NLL is also kept per grade.
sizes = [250, 500, 1000, 2000, len(pool)]
heads = ["Ordinal", "Categorical", "Normal"]
curve = {name: [] for name in heads}
by_grade = {}
for n in sizes:
    for name in heads:
        losses = []
        for seed in range(3):
            g = torch.Generator().manual_seed(100 + seed)
            train = pool[torch.randperm(len(pool), generator=g)[:n]]
            model, head = fit(name, train, seed)
            with torch.no_grad():
                losses.append(grade_nll(head, model(x[test]), y[test]))
        loss = torch.stack(losses).mean(0)  # per test wine, averaged over the draws
        curve[name].append(loss.mean().item())
        if n == 500:
            by_grade[name] = [loss[y[test] == k].mean().item() for k in range(K)]
    print(f"{n:5} wines: " + ", ".join(f"{h} {curve[h][-1]:.2f}" for h in heads))

# %%
# Where the labels are few
# ------------------------
# Left: the test NLL of the grade, lower is better. Right: the same at 500 labelled
# wines, per grade (log scale; grade 9 has two test wines). The categorical head learns
# each grade from its own few examples, and pays most on the rare ones. The normal head
# has the order, but its grade boundaries are fixed at the half-integers. The ordinal
# head learns them as cutpoints, and one location per wine serves every grade, so the
# rare grades borrow strength from their neighbours.
fig, (ax_curve, ax_grade) = plt.subplots(1, 2, figsize=(11, 3.8))
for name in heads:
    ax_curve.plot(sizes, curve[name], marker="o", label=name)
ax_curve.set_xscale("log")
ax_curve.set_xticks(sizes, [str(n) for n in sizes])
ax_curve.minorticks_off()
ax_curve.set_xlabel("labelled wines")
ax_curve.set_ylabel("test NLL of the grade")
ax_curve.legend()

width = 0.27
for i, name in enumerate(heads):
    grades = torch.arange(K) + 3 + (i - 1) * width
    ax_grade.bar(grades, by_grade[name], width, color=f"C{i}", label=name)
ax_grade.set_yscale("log")
ax_grade.set_xticks(range(3, 3 + K))
ax_grade.set_xlabel("assessors' grade")
ax_grade.set_ylabel("test NLL at 500 labels")
ax_grade.legend(fontsize=8)
fig.tight_layout()
plt.show()
