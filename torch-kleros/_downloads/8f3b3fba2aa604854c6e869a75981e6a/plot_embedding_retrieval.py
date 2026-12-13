"""
Uncertain embeddings: retrieval sets from a von Mises-Fisher head
=================================================================

Retrieval compares a query's embedding with the normalised embeddings of a catalog, by
cosine. A query that shows only part of an item pins its embedding down less well than
a complete one, but a plain embedding is a single point and says nothing about it. With
:class:`kleros.layers.VonMisesFisher` the network predicts a distribution over the
item's embedding: ``loc``, the embedding itself, and a ``concentration`` that falls
when the query is vague. Its density stays positive opposite ``loc``, so it is the
likelihood of observed directions: it is trained with the negative log-likelihood of
the catalog embeddings. Here a query shows the top rows of a Fashion-MNIST image, from
2 to all 28, and must find that image among the 10 000 test images. Each query returns
a candidate set that should hold the true image 90 % of the time, and three ways of
choosing it are compared.

The example needs ``torchvision``, which the ``[docs]`` extra installs, and downloads
Fashion-MNIST (30 MB) on its first run.
"""

# %%
# Catalog embeddings and partial queries
# --------------------------------------
# The embedding of a complete image is its first 16 principal components, normalised:
# a point on the sphere :math:`S^{15}`, as a trained encoder would give it. A query
# holds the visible pixels and the mask of the visible rows. The last 5000 training
# images are kept for validation.
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision

import kleros

torch.manual_seed(0)
root = Path.home() / ".cache" / "kleros"
train = torchvision.datasets.FashionMNIST(root, train=True, download=True)
test = torchvision.datasets.FashionMNIST(root, train=False, download=True)
images = train.data.flatten(1).float() / 255
x_train, x_val = images[:55_000], images[55_000:]
catalog_images = test.data.flatten(1).float() / 255  # (10000, 784)

E = 16
centre = x_train.mean(0)
_, _, components = torch.pca_lowrank(x_train - centre, q=E, center=False)


def embed(x: torch.Tensor) -> torch.Tensor:
    z = (x - centre) @ components
    return z / z.norm(dim=-1, keepdim=True)


y_train, y_val, catalog = embed(x_train), embed(x_val), embed(catalog_images)
row_of_pixel = torch.arange(784) // 28


def make_query(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Keep the top ``rows`` rows of each image, and append the mask."""
    mask = (row_of_pixel < rows[:, None]).float()
    return torch.cat([x * mask, mask], -1)


def random_rows(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    return torch.randint(2, 29, (n,), generator=generator)


# %%
# Fit the head
# ------------
# The head's ``input_size`` is the 16 coordinates of ``loc`` and 1 concentration.
# Directions are not standardised, so the head takes no ``estimate_target_stats_``.
# Every batch hides a fresh number of rows.
head = kleros.layers.VonMisesFisher(event_shape=E)
model = nn.Sequential(
    nn.Linear(2 * 784, 256),
    nn.SiLU(),
    nn.Linear(256, 256),
    nn.SiLU(),
    nn.Linear(256, head.input_size),
    head,
)
loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 3000)
for _ in range(3000):
    batch = torch.randint(0, len(x_train), (256,))
    optimizer.zero_grad()
    loss_fn(model(make_query(x_train[batch], random_rows(256))), y_train[batch]).backward()
    optimizer.step()
    schedule.step()
model = model.eval()

# %%
# Three candidate sets
# --------------------
# Within one query the density, :math:`\propto \exp(\kappa \mu^\top y)`, ranks the
# catalog by cosine with ``loc``, as a plain embedding does. A candidate set keeps the
# items whose cosine exceeds a radius, chosen in one of three ways:
#
# * **one cosine radius** for every query, set on the validation queries so that it
#   holds 90 % of their true images;
# * **the 90 % cap of the head**, the region that holds 90 % of the predicted
#   distribution. Directions have no quantiles, but the cosine
#   :math:`\mu^\top y` is a number, so its 10 % quantile comes from 500 samples;
# * **the cap calibrated on validation**: the radius
#   :math:`1 - c / \kappa`, where :math:`c` is the 90 % quantile of
#   :math:`\kappa (1 - \mu^\top y)` on the validation queries. It is split conformal
#   prediction with the head's own scale: 90 % coverage on new queries whatever the
#   shape of the errors, and a radius that still follows the concentration.
generator = torch.Generator().manual_seed(1)
item = torch.randint(0, len(catalog), (2000,), generator=generator)
rows_test = random_rows(2000, generator)
with torch.no_grad():
    params = model(make_query(catalog_images[item], rows_test))
    cosine = params["loc"] @ catalog.T  # (queries, items)
    true_cosine = cosine[torch.arange(len(item)), item]
    draws = head.sample(params, (500,), generator=generator)
    cap = (draws * params["loc"]).sum(-1).quantile(0.1, dim=0)

    params_val = model(make_query(x_val, random_rows(len(x_val), generator)))
    cosine_val = (params_val["loc"] * y_val).sum(-1)
    fixed = cosine_val.quantile(0.1).expand(len(item))
    c = (params_val["concentration"] * (1 - cosine_val)).quantile(0.9)
    calibrated = 1 - c / params["concentration"]

radii = {
    "one cosine radius": fixed,
    "90% cap of the head": cap,
    "cap, calibrated": calibrated,
}
sets = {
    name: (true_cosine >= radius, (cosine >= radius[:, None]).sum(-1).float())
    for name, radius in radii.items()
}
print(f"{'candidate set':20} {'coverage':>9} {'mean size':>10} {'median size':>12}")
for name, (hit, size) in sets.items():
    print(f"{name:20} {hit.float().mean():9.3f} {size.mean():10.0f} {size.median():12.0f}")

# %%
# The fixed radius returns about 750 images for every query. The raw cap of the head
# adapts, but holds the true image only about 80 % of the time: the errors of the
# network have heavier tails than the symmetric cap of a von Mises-Fisher
# distribution, on training queries as well, so this is no overfitting. Calibrating
# its scale on validation restores 90 % and keeps the adaptive size: the median set
# shrinks about five-fold.

# %%
# Coverage and size against the rows seen
# ---------------------------------------
# The fixed radius holds the true image for nearly every complete query and for about
# half of the vaguest ones. The calibrated cap stays near 90 % throughout, and grows
# from a handful of images to thousands as the query shows less.
bins = torch.arange(2, 30, 4)
which = torch.bucketize(rows_test, bins[1:-1], right=True)
centres = (bins[:-1] + bins[1:] - 1) / 2
fig, (ax_cov, ax_size) = plt.subplots(1, 2, figsize=(8, 3.2))
for name, (hit, size) in sets.items():
    coverage = torch.stack([hit[which == b].float().mean() for b in range(len(centres))])
    mean_size = torch.stack([size[which == b].mean() for b in range(len(centres))])
    ax_cov.plot(centres, coverage, marker="o", label=name)
    ax_size.plot(centres, mean_size.clamp(min=0.5), marker="o", label=name)
ax_cov.axhline(0.9, color="black", linewidth=0.8, linestyle="--")
ax_cov.set_xlabel("rows of the image seen")
ax_cov.set_ylabel("share of true images in the set")
ax_cov.legend(fontsize=8)
ax_size.set_yscale("log")
ax_size.set_xlabel("rows of the image seen")
ax_size.set_ylabel("images in the set (mean)")
fig.tight_layout()
plt.show()

# %%
# Queries and their best candidates
# ---------------------------------
# Four queries that show more and more of an item, the item itself, and the eight
# catalog images closest to ``loc``; the true image is framed in green. The titles give
# the size of the calibrated set, against about 750 for the fixed radius, and the rank
# of the true image by cosine. A few rows of a sweater leave hundreds of candidates;
# a nearly complete image leaves one. The third query is one of the misses that 90 %
# coverage allows: its set holds 3 images, and the true one ranks 16th.
shown_items = torch.tensor([1, 2, 3, 4])
shown_rows = torch.tensor([5, 10, 16, 26])
with torch.no_grad():
    shown = model(make_query(catalog_images[shown_items], shown_rows))
    shown_cosine = shown["loc"] @ catalog.T
    shown_radius = 1 - c / shown["concentration"]
best = shown_cosine.topk(8, dim=-1).indices

fig, axes = plt.subplots(4, 10, figsize=(9, 4.4))
for r in range(4):
    visible = row_of_pixel < shown_rows[r]
    query_image = torch.where(visible, catalog_images[shown_items[r]], 0.15)
    panels = [query_image, catalog_images[shown_items[r]], *catalog_images[best[r]]]
    for col, (ax, image) in enumerate(zip(axes[r], panels, strict=True)):
        ax.imshow(image.reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        if col >= 2 and best[r, col - 2] == shown_items[r]:
            for spine in ax.spines.values():
                spine.set_edgecolor("green")
                spine.set_linewidth(2.5)
    size = int((shown_cosine[r] >= shown_radius[r]).sum())
    rank = int((shown_cosine[r] > shown_cosine[r, shown_items[r]]).sum()) + 1
    axes[r, 0].set_ylabel(f"{int(shown_rows[r])} rows", fontsize=8)
    title = f"calibrated set: {size} image{'s' * (size != 1)}; the item ranks {rank}"
    axes[r, 2].set_title(title, fontsize=8, loc="left")
axes[0, 0].set_title("query", fontsize=8)
axes[0, 1].set_title("item", fontsize=8)
fig.subplots_adjust(left=0.04, right=0.99, bottom=0.01, top=0.94, wspace=0.08, hspace=0.35)
plt.show()
