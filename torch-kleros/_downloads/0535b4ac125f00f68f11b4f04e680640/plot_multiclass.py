"""
Multiclass classification with calibrated probabilities
=======================================================

A categorical head turns a network into a classifier whose probabilities can be trusted:
it is trained with the cross-entropy, serves ``probs`` and ``mode`` from ONNX, and its
predicted confidence matches its accuracy. Class labels have no order, so the head has no
cdf and no quantiles.
"""

# %%
# Three overlapping classes
# -------------------------
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import onnxruntime as ort
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
centres = torch.tensor([[-1.0, 0.0], [1.0, 0.5], [0.0, -1.2]])


def make_data(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    labels = torch.randint(0, 3, (n,))
    return centres[labels] + 0.8 * torch.randn(n, 2), labels.float()


x_train, y_train = make_data(6000)
x_test, y_test = make_data(6000)

# %%
# Train, starting at the class frequencies
# ----------------------------------------
head = kleros.layers.IndependentCategorical(num_categories=3)
proj = nn.Linear(32, head.input_size)
head.init_bias_(proj, probs=torch.bincount(y_train.long(), minlength=3) / len(y_train))
model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), proj, head)
loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
for _ in range(600):
    optimizer.zero_grad()
    loss_fn(model(x_train), y_train).backward()
    optimizer.step()
model.eval()

# %%
# Serve probabilities and the predicted class from ONNX
# -----------------------------------------------------
path = Path(tempfile.mkdtemp()) / "classifier.onnx"
kleros.serving.export_onnx(model, x_test[:8], path, summaries=("probs", "mode"))
probs, mode = ort.InferenceSession(str(path)).run(None, {"x": x_test.numpy()})
accuracy = (torch.from_numpy(mode) == y_test.long()).float().mean()
print(f"test accuracy {accuracy:.3f}, outputs {probs.shape} and {mode.shape} ({mode.dtype})")

# %%
# Predicted classes and a reliability diagram
# -------------------------------------------
# Binned by the confidence ``max(probs)``, the accuracy of each bin should match its mean
# confidence. :func:`kleros.metrics.reliability` computes the bins and the calibration
# error, next to the error of a perfectly calibrated head on the same predictions.
with torch.no_grad():
    r = kleros.metrics.reliability(
        head, model(x_test), y_test, n_bins=10, generator=torch.Generator().manual_seed(0)
    )
print(f"ECE {r['ece']:.4f}, perfectly calibrated on this sample {r['ece_reference']:.4f}")
fig, (ax_map, ax_rel) = plt.subplots(1, 2, figsize=(10, 4))
grid = torch.stack(
    torch.meshgrid(torch.linspace(-3.5, 3.5, 200), torch.linspace(-3.5, 3, 200), indexing="xy"), -1
)
with torch.no_grad():
    grid_mode = head.mode(model(grid.reshape(-1, 2))).reshape(200, 200)
ax_map.contourf(grid[..., 0], grid[..., 1], grid_mode, levels=[-0.5, 0.5, 1.5, 2.5], alpha=0.3)
ax_map.scatter(x_test[:600, 0], x_test[:600, 1], c=y_test[:600], s=4)
ax_map.set_title("predicted class (mode)")
ax_rel.plot([1 / 3, 1], [1 / 3, 1], color="0.6", linestyle="--", label="perfect calibration")
ax_rel.plot(r["confidence"], r["frequency"], marker="o", label="categorical head")
ax_rel.set_xlabel("confidence max(probs)")
ax_rel.set_ylabel("accuracy")
ax_rel.legend(fontsize=8)
fig.tight_layout()
plt.show()
