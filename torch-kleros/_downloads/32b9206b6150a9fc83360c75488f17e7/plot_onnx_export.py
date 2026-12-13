"""
Export a head to ONNX and serve it with onnxruntime
===================================================

:func:`kleros.serving.export_onnx` turns a trained model into a deterministic ONNX graph
that computes summaries and quantiles directly. With ``noise_input=True`` the graph also
maps caller-drawn noise to samples, so it stays deterministic. This example checks that
onnxruntime reproduces the eager results.
"""

# %%
# Train a small heteroscedastic model
# -----------------------------------
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x = torch.rand(2000, 1) * 4 - 2
y = 3 * x + (0.2 + 0.5 * x.abs()) * torch.randn(2000, 1) + 100

head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y)
proj = nn.Linear(32, head.input_size)
model = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), proj, head)
loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(800):
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()

# %%
# Export summaries, quantiles and a noise input
# ---------------------------------------------
path = Path(tempfile.mkdtemp()) / "model.onnx"
kleros.serving.export_onnx(
    model,
    x[:8],
    path,
    summaries=("mean", "stddev"),
    quantiles=(0.05, 0.5, 0.95),
    noise_input=True,
)
metadata = json.loads(onnx.load(path).metadata_props[0].value)
print([output["name"] for output in metadata["outputs"]])

# %%
# Run the graph and compare with eager PyTorch
# --------------------------------------------
# The batch size differs from the export example: the batch dim is dynamic.
grid = torch.linspace(-2, 2, 101)[:, None]
model.eval()
with torch.no_grad():
    params = model(grid)
    noise = head.base_noise(params, (200,), generator=torch.Generator().manual_seed(0))
session = ort.InferenceSession(str(path))
names = [o.name for o in session.get_outputs()]
served = dict(
    zip(names, session.run(None, {"x": grid.numpy(), "noise": noise.numpy()}), strict=True)
)
with torch.no_grad():
    eager = {
        "mean": head.mean(params),
        "p95": head.quantile(params, 0.95),
        "sample": head.transform_noise(params, noise),
    }
for name, value in eager.items():
    diff = (torch.from_numpy(served[name]) - value).abs().max()
    print(f"{name:7} max |onnx - eager| = {diff:.2e}")

# %%
# Plot the served interval and samples
# ------------------------------------
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.scatter(x[:500], y[:500], s=2, color="0.6", label="data")
ax.fill_between(grid[:, 0], served["p5"][:, 0], served["p95"][:, 0], alpha=0.3, label="90 % (ONNX)")
ax.plot(grid[:, 0], served["mean"][:, 0], label="mean (ONNX)")
ax.scatter(
    grid[:, 0].repeat(3), served["sample"][:3, :, 0].reshape(-1), s=3, label="samples (ONNX)"
)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
