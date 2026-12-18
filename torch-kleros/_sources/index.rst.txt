.. image:: _static/torch_kleros_motto.png
   :alt: torch-kleros, probabilistic deep learning. kleros (κλῆρος) is the lot
      drawn in the Odyssey. Fate is spoken once. Moira is shared out.
   :width: 240px
   :align: center

torch-kleros
============

**torch-kleros** is a PyTorch library of probabilistic layers for predictive
uncertainty. **Distribution heads** parameterise the conditional distribution
``p(y | x)`` to capture aleatoric uncertainty, while **Bayesian layers**,
**variational last layers**, and **ensembles** maintain posteriors over weights to
capture epistemic uncertainty. **Distance-preserving backbones** prevent feature
collapse so that uncertainty grows reliably away from the training manifold. Layers are
numerically stable across training and inference, and models export to ONNX and PyTorch
PT2 archive as deterministic computation graphs.

The library provides:

- **60 distribution heads** spanning continuous, bounded/survival, count and
  signed-integer, categorical/ordinal, directional, compositional, symmetric
  positive-definite matrix, and correlated multivariate or multimodal targets—plus two
  non-parametric heads and an ensemble-averaging head.
- **Numerical stability:** centred, overflow-safe parameterisations accurate in both
  ``float32`` and ``float64``.
- **Deterministic serving:** verified export to ONNX and ``.pt2`` for every head, with
  optional AOTInductor compilation.
- **Bayesian & variational last layers:** weight posteriors at any depth, and
  closed-form posterior marginalisation at the last layer—returning aleatoric and
  epistemic uncertainty (plus an OOD score for GP last layers) in a single forward
  pass.
- **Lipschitz layers:** drop-in linear, convolutional, and batch-normalisation layers
  with bounded Lipschitz constants for distance-preserving representations—soft spectral
  normalisation by power iteration, and almost-orthogonal layers whose bound is a closed
  form.
- **Random Fourier features:** orthogonal-frequency approximations to RBF and Matérn
  kernels with a learned lengthscale, turning a variational last layer into an
  approximate Gaussian process.
- **Tabular embeddings:** periodic and piecewise-linear encodings for continuous
  numerical features.
- **Tabular ensembles:** parameter-efficient ensemble backbones pairing per-member
  distribution heads with a mixture-averaged serving head.
- **Nested-prefix linear layers:** Matryoshka projections supporting post-training
  truncation of feature vectors and latent codes.

.. code-block:: python

    import torch.nn as nn
    import kleros

    head = kleros.layers.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(y_train)
    proj = nn.Linear(64, head.input_size)
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)

    loss = kleros.losses.NLLLoss(head)(model(x), y)
    kleros.serving.export_onnx(model, x[:8], "model.onnx", quantiles=(0.1, 0.5, 0.9))

Installation
------------

Requires Python 3.11 or later and ``torch >= 2.14``. Install from
`PyPI <https://pypi.org/project/torch-kleros/>`_ with
`uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

    uv add torch-kleros                 # add to pyproject.toml and install
    uv add "torch-kleros[export]"       # with onnx, onnxscript and onnxruntime
    uv pip install torch-kleros         # into the active environment

or with pip:

.. code-block:: bash

    pip install torch-kleros            # the library
    pip install "torch-kleros[export]"  # with onnx, onnxscript and onnxruntime

.. toctree::
   :maxdepth: 2

   user_guide/index
   auto_examples/index
   api/index
   glossary
