.. _serving:

Serving
=======

A trained model can be served in three formats, all computing the same named outputs
(summaries, quantiles, distribution parameters and samples) from the model's inputs:

==========================================  ==========================  ===================================================
Format                                      Runs on                     Use it when
==========================================  ==========================  ===================================================
ONNX (:func:`~kleros.serving.export_onnx`)  any ONNX runtime            The server is not Python or not PyTorch (C#,
                                                                        Java, JavaScript, TensorRT through ONNX, browsers)
``.pt2`` program (``export_pt2``)           PyTorch                     The server runs PyTorch and needs no extra
                                                                        dependency; results equal eager exactly
AOTInductor (``export_pt2(aoti=True)``)     PyTorch, or C++ libtorch    Latency matters, or the server is C++ without
                                                                        Python; compiled for one kind of machine
==========================================  ==========================  ===================================================

ONNX
----

:func:`kleros.serving.export_onnx` exports a model that ends in a head to an ONNX graph
that computes the served quantities directly:

.. code-block:: python

    kleros.serving.export_onnx(
        model, x[:8], "model.onnx",
        summaries=("mean", "stddev"), quantiles=(0.05, 0.5, 0.95), noise_input=True,
    )
    # outputs "mean", "stddev", "p5", "p50", "p95", "sample"

The model is exported in ``eval()`` mode under ``torch.no_grad()``, and its previous modes
are restored. Dim 0 of every input is dynamic; each example input needs a batch size of at
least 2, because :func:`torch.export.export` specialises size-1 dims.

A model with :term:`per-row statistics` (see :ref:`per-row-stats`) takes them as more
inputs, and each one becomes a named input of the graph:

.. code-block:: python

    kleros.serving.export_onnx(model, (x[:8], exposure[:8]), "claims.onnx",
                               input_names=("x", "exposure"))
    session.run(None, {"x": x_new, "exposure": exposure_new})  # one row works too

Outputs
~~~~~~~

``summaries`` takes ``"mean"`` and ``"stddev"`` where they exist (``head.supported_summaries()``).
Each quantile level becomes one output named ``"p"`` plus the level in percent, with ``_`` as
decimal point and no exponent: 0.5 gives ``p50``, 0.025 gives ``p2_5``, 1e-7 gives
``p0_00001``. ``upper_cvar=`` and ``lower_cvar=`` take levels too, for heads with
``has_cvar``, and add the conditional values at risk of each tail (:ref:`heads-risk`) with
the same digits: ``upper_cvar=(0.95,)`` gives ``upper_cvar95``. Heads with
``has_entropy`` also serve the summary ``"entropy"``. ``include_params=True`` adds
``"params.<name>"`` outputs.
With ``noise_input=True`` the graph takes noise drawn by the caller, shape
``[S, B..., *event_shape]`` with a dynamic ``S``, and returns ``"sample"``. The Tweedie
head has no quantiles and no noise to transform, so it serves neither
(:ref:`heads-tweedie`).

Metadata
~~~~~~~~

The ONNX metadata key ``"kleros"`` holds JSON with the Kleros, torch and opset versions, the
head's class and constructor arguments, and the names and shapes of every input and output,
with each quantile's exact float level. Read it with ``onnx.load(path).metadata_props``.

.. figure:: /auto_examples/images/sphx_glr_plot_onnx_export_001.png
   :target: ../auto_examples/plot_onnx_export.html
   :align: center

   Interval, mean and samples served by onnxruntime
   (:ref:`sphx_glr_auto_examples_plot_onnx_export.py`).

.. _serving-pt2:

PyTorch programs
----------------

:func:`kleros.serving.export_pt2` exports the same served module with
:func:`torch.export.export`, and :func:`kleros.serving.load_pt2` loads it as a
:class:`~kleros.serving.ServedProgram`, which takes and returns tensors by name, like an
ONNX session:

.. code-block:: python

    kleros.serving.export_pt2(model, x[:8], "model.pt2", quantiles=(0.05, 0.5, 0.95))
    program = kleros.serving.load_pt2("model.pt2")
    out = program(x_new)  # {"mean": ..., "p5": ..., "p50": ..., "p95": ...}

It takes every argument of ``export_onnx``, with the same rules for summaries, quantile
names, noise inputs and dynamic batches, and stores the same metadata (``"format"``
replaces ``"opset_version"``) in ``program.metadata``. A ``torch.export`` program runs the
same operations as the eager model, so its results are identical; it needs PyTorch, and
nothing else.

With ``aoti=True``, AOTInductor compiles the program ahead of time into native kernels for
the device of the example inputs. The package is faster than the eager model, also for
heads whose quantiles need root finding, and loads from C++ through ``AOTIModelPackageLoader``, whose
``get_metadata()`` returns the metadata JSON under the key ``"kleros"``. Its costs: a C++
compiler at export time, seconds to a minute of compilation, results that can differ from
eager in the last digits (fused operations), and a package that runs only on the same kind
of machine with the same torch version. Both kinds of program are tied to the torch version
that exported them; export again after upgrading torch.

.. figure:: /auto_examples/images/sphx_glr_plot_serving_formats_001.png
   :target: ../auto_examples/plot_serving_formats.html
   :align: center

   Latency of the three formats and of the eager model, for a gamma head whose quantiles
   need root finding (:ref:`sphx_glr_auto_examples_plot_serving_formats.py`).
