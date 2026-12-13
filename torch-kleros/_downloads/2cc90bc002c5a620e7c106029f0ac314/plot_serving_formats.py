"""
Serving formats: ONNX, torch.export and AOTInductor
===================================================

A trained model can be served as an ONNX graph (:func:`kleros.serving.export_onnx`), as a
PyTorch program (:func:`kleros.serving.export_pt2`), or as a program compiled ahead of time
by AOTInductor (``export_pt2(aoti=True)``). All three compute the same named outputs from
the inputs. This example checks that they agree with the eager model and compares their
latency for a gamma head, whose quantiles invert the incomplete gamma function by
Newton's method.
"""

# %%
# Train a gamma head on positive targets
# --------------------------------------
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

import kleros

torch.manual_seed(0)
x = torch.rand(4000, 2) * 2 - 1
mean = torch.exp(1 + x[:, :1])
y = torch.distributions.Gamma(4.0, 4.0 / mean).sample()

head = kleros.layers.IndependentGamma(event_shape=1).estimate_target_stats_(y)
model = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, head.input_size), head)
loss_fn = kleros.losses.NLLLoss(head)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(300):
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()
model.eval()

# %%
# Export the same outputs in three formats
# ----------------------------------------
folder = Path(tempfile.mkdtemp())
served = {"summaries": ("mean", "stddev"), "quantiles": (0.05, 0.5, 0.95)}
kleros.serving.export_onnx(model, x[:8], folder / "model.onnx", **served)
kleros.serving.export_pt2(model, x[:8], folder / "model.pt2", **served)
start = time.perf_counter()
kleros.serving.export_pt2(model, x[:8], folder / "model_aoti.pt2", aoti=True, **served)
print(f"AOTInductor compilation: {time.perf_counter() - start:.0f} s")

session = ort.InferenceSession(str(folder / "model.onnx"))
names = [o.name for o in session.get_outputs()]
program = kleros.serving.load_pt2(folder / "model.pt2")
compiled = kleros.serving.load_pt2(folder / "model_aoti.pt2")
print(program)

x_new = torch.rand(512, 2) * 2 - 1


def run_eager() -> dict[str, torch.Tensor]:
    with torch.no_grad():
        params = model(x_new)
        quantiles = head.quantiles(params, (0.05, 0.5, 0.95)).unbind(-1)
        return {
            "mean": head.mean(params),
            "stddev": head.stddev(params),
            **dict(zip(("p5", "p50", "p95"), quantiles, strict=True)),
        }


def run_onnx() -> dict[str, np.ndarray]:
    return dict(zip(names, session.run(None, {"x": x_new.numpy()}), strict=True))


eager = run_eager()
runners = {
    "eager": run_eager,
    "ONNX": run_onnx,
    ".pt2": lambda: program(x_new),
    "AOTInductor": lambda: compiled(x_new),
}

# %%
# Agreement with the eager model, and latency
# -------------------------------------------
latency = {}
print(f"{'format':12} {'max |difference|':>17} {'ms per batch of 512':>20}")
for name, run in runners.items():
    out = run()
    diff = max(np.abs(np.asarray(out[k]) - eager[k].numpy()).max() for k in eager)
    start = time.perf_counter()
    for _ in range(20):
        run()
    latency[name] = (time.perf_counter() - start) / 20 * 1e3
    print(f"{name:12} {diff:17.1e} {latency[name]:20.2f}")

fig, ax = plt.subplots(figsize=(6, 3))
ax.barh(list(latency), list(latency.values()))
ax.invert_yaxis()
ax.set_xlabel("milliseconds per batch of 512")
fig.tight_layout()
plt.show()
