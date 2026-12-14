.. image:: _static/torch_kleros.png
   :alt: torch-kleros, probabilistic deep learning
   :width: 240px
   :align: center

torch-kleros
============

Probabilistic layers for PyTorch. A **distribution head** maps the output of a network to
the distribution parameters of the conditional distribution ``p(y | x)``. It trains with the
negative log likelihood and exports to a deterministic ONNX graph that serves means,
standard deviations, quantiles and samples.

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
