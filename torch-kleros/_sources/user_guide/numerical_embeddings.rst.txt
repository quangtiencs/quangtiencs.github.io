.. _numerical-embeddings:

Numerical embeddings
====================

An MLP takes each numerical feature of a table as one scalar, and its first layer mixes
the scalars linearly. It then learns smooth functions of a feature easily, and functions
that change quickly or abruptly with a feature slowly or not at all: a periodic pattern,
a threshold, a skewed feature whose values crowd near 0. A **numerical embedding** maps
each feature to its own vector before the MLP mixes them [1]_. The vectors are periodic
functions or bins of the feature, so the network gets those shapes for free. On top of
the embeddings, the backbone and the head are unchanged.

.. code-block:: python

    embeddings = kleros.layers.PiecewiseLinearEmbeddings(
        num_features=8, embedding_dim=12
    ).estimate_bins_(x_train)                      # quantile bins, once
    head = kleros.layers.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(y_train)
    model = nn.Sequential(
        embeddings,                                # [B, 8] -> [B, 8, 12]
        nn.Flatten(),                              #        -> [B, 96]
        nn.Linear(embeddings.output_shape.numel(), 256), nn.ReLU(),
        nn.Linear(256, head.input_size),
        head,
    )

When to use them
----------------

Use them for numerical columns of tabular data, in front of an MLP or an attention-based
backbone, whatever the head. They are not for categorical or binary columns, which have
no order to bin and no frequency to find, nor for images or sequences. Embed only some
columns if others need it less; the embedded features are concatenated with the rest
after ``nn.Flatten``.

.. figure:: ../auto_examples/images/sphx_glr_plot_numerical_embeddings_001.png
   :target: ../auto_examples/plot_numerical_embeddings.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_numerical_embeddings.py`, the same MLP and
:class:`~kleros.layers.IndependentNormal` head learn a target with a fast sine of one
feature, a step in another and the square root of a skewed third. With default arguments
and early stopping, the test NLL of plain features is several times that of
:class:`~kleros.layers.LinearReLUEmbeddings`,
:class:`~kleros.layers.PeriodicEmbeddings` and
:class:`~kleros.layers.PiecewiseLinearEmbeddings`, of which the last comes closest to
the oracle, the model that knows the true noise. The plain MLP cuts the troughs of the
sine and drifts away at the edge of its range.

The layers
----------

=================================================  ===========================================================
Layer                                              Map of one feature :math:`x_i`
=================================================  ===========================================================
:class:`~kleros.layers.LinearEmbeddings`           :math:`w_i x_i + b_i`
:class:`~kleros.layers.LinearReLUEmbeddings`       :math:`\mathrm{ReLU}(w_i x_i + b_i)`
:class:`~kleros.layers.PeriodicEmbeddings`         :math:`\mathrm{ReLU}(W_i [\cos, \sin](2\pi c_i x_i) + b_i)`
:class:`~kleros.layers.PiecewiseLinearEncoding`    :math:`\mathrm{ple}(x_i)`, no weights
:class:`~kleros.layers.PiecewiseLinearEmbeddings`  :math:`w_i x_i + b_i + V_i\,\mathrm{ple}(x_i)`
=================================================  ===========================================================

Which to choose, after the authors' advice [1]_ [3]_:

- :class:`~kleros.layers.PiecewiseLinearEmbeddings` with the defaults (``version="B"``,
  ``activation=False``, ``embedding_dim`` about 12) is a good first choice. Its bins
  need one pass over the training features, and it is the easiest to reason about: each
  bin has a learned vector.
- :class:`~kleros.layers.PeriodicEmbeddings` needs no bins and is sometimes more
  accurate. ``lite=True`` (from TabR [2]_) shares the outer linear layer between
  features, which makes it much lighter. Its key hyperparameter is
  ``frequency_init_scale``: values too large hurt more than values too small, so search
  it on a log scale in about ``[0.01, 1]`` from the default 0.01 upwards.
- :class:`~kleros.layers.LinearReLUEmbeddings` is the lightest; it already helps, less
  than the two above.
- :class:`~kleros.layers.PiecewiseLinearEncoding` has no weights: its output feeds the
  MLP directly. It may suit small data sets, with few bins.

Each layer takes ``[B..., num_features]`` and returns
``[B..., num_features, embedding_dim]`` (the encoding returns
``[B..., num_features * num_bins]``); the attribute ``output_shape`` sizes the next
layer. The parameter names are those of
``rtdl_num_embeddings``, so weights of its linear and periodic embeddings load with
``load_state_dict``. The piecewise-linear embeddings do not: their bin edges are
buffers here and arguments there, and their weight has ``num_bins`` rows per feature,
with padding rows that ``rtdl_num_embeddings`` drops.

The math
--------

**Periodic embeddings** [1]_. With :math:`k` frequencies :math:`c_i` per feature,

.. math::

    v_i = [\cos(2\pi c_i x_i), \sin(2\pi c_i x_i)] \in \mathbb R^{2k}, \qquad
    e_i = \mathrm{ReLU}(W_i v_i + b_i).

The frequencies start from :math:`\mathcal N(0, \sigma^2)`, truncated at
:math:`\pm 3\sigma`, with :math:`\sigma` = ``frequency_init_scale``, and are trained. Small
frequencies make :math:`v_i` nearly linear in :math:`x_i` at first; training raises the
ones the target needs. This is the idea of Fourier features [4]_, learned per feature.

**Piecewise-linear encoding** [1]_. The training values of a feature give the bin edges
:math:`b_0 < \dots < b_T`, its quantiles at the levels :math:`0, 1/T, \dots, 1`. A value
fills the bins below it, part of its own and none above:

.. math::

    \mathrm{ple}(x)_t = \operatorname{clamp}\left(\frac{x - b_{t-1}}{b_t - b_{t-1}},
    \, 0, \, 1\right), \qquad t = 1, \dots, T,

except that the first bin is not clamped below and the last not above, so that values
outside the training range extrapolate linearly.
:class:`~kleros.layers.PiecewiseLinearEmbeddings` maps :math:`\mathrm{ple}(x_i)` with a
linear layer of its own per feature. With ``version="B"`` [3]_ it adds a
:class:`~kleros.layers.LinearEmbeddings` and starts the piecewise part at zero: the
layer starts linear and learns the bins it needs.

**Bins.** ``estimate_bins_(x_train)`` sorts each feature in float64 and takes its
quantiles by linear interpolation, as :func:`torch.quantile`, then merges equal ones: a
feature with few distinct values gets fewer bins, and a binary one a single bin, which
is a min-max scaling (it warns). The :term:`bin edges` live in buffers, so
``state_dict`` saves them and a new layer of the same ``num_bins`` loads them. A feature
with fewer than ``num_bins`` bins pads its encoding with zeros, which keeps every shape
fixed.

Costs and limits
----------------

- **Parameters**: ``num_features * num_bins * embedding_dim`` for the piecewise-linear
  embeddings and ``num_features * 2 * num_frequencies * embedding_dim`` for the periodic
  ones without ``lite``, plus a first MLP layer ``num_features * embedding_dim`` wide.
  With many features this is the cost to watch; ``lite=True`` and smaller
  ``embedding_dim`` reduce it.
- **Bins before training**: the forward pass of a piecewise-linear layer raises until
  ``estimate_bins_`` has run or a ``state_dict`` with bins is loaded, and so does an
  export. Estimate them on training rows only, never on validation or test rows. Only
  quantile bins are provided: the target-aware bins of the paper need decision trees.
- **Standardise the inputs** of the periodic embeddings: their phase grows with
  :math:`|x_i|`. The phase and its cosine and sine are computed in at least float32 with
  autocast off, because bfloat16 rounds a phase near 100 to a multiple of 0.5. The
  piecewise-linear offsets are centred, :math:`(x - b) / w`, and keep the digits of
  large values, such as prices near 250000 in bins 0.3 wide, that the form
  :math:`x/w - b/w` loses in float32.
- **Serving**: the layers are deterministic and export like the rest of the model, with
  ``Mul``, ``Sub``, ``Max``, ``Min``, ``MatMul``, ``Cos`` and ``Sin``; the bins are
  constants of the graph (:ref:`serving`).

References
----------

.. [1] Y. Gorishniy, I. Rubachev and A. Babenko, "On embeddings for numerical features
   in tabular deep learning", NeurIPS 2022. :arxiv:`2203.05556`
.. [2] Y. Gorishniy, I. Rubachev, N. Kartashev, D. Shlenskii, A. Kotelnikov and
   A. Babenko, "TabR: Tabular deep learning meets nearest neighbors", ICLR 2024.
   :arxiv:`2307.14338`
.. [3] Y. Gorishniy, A. Kotelnikov and A. Babenko, "TabM: Advancing tabular deep
   learning with parameter-efficient ensembling", ICLR 2025. :arxiv:`2410.24210`
.. [4] M. Tancik et al., "Fourier features let networks learn high frequency functions
   in low dimensional domains", NeurIPS 2020. :arxiv:`2006.10739`
