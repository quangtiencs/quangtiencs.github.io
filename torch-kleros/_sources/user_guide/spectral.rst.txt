.. _spectral:

Spectral layers
===============

A network can map two very different inputs to the same features. It then has no way to
tell a familiar input from an unfamiliar one: a head on top of those features is just as
confident on both. This is **feature collapse**. Spectral layers prevent it from the other
side: they bound how much each layer can stretch distances, and inside residual blocks how
much it can shrink them, so that inputs far apart stay far apart in the features. A
distance-aware head, which grows its uncertainty with the distance from the training
features, needs such a backbone.

.. code-block:: python

    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = kleros.layers.SpectralLinear(
                in_features=width, out_features=width, coeff=0.95
            )

        def forward(self, x):
            return x + torch.relu(self.linear(x))   # bi-Lipschitz: 0.05 <= slope <= 1.95

    backbone = nn.Sequential(
        kleros.layers.SpectralLinear(in_features=4, out_features=128, coeff=0.95),
        *[Block(128) for _ in range(4)],
    )

When to use them
----------------

Use spectral layers in the backbone when the model must know which inputs are far from
the training data, from a single forward pass: out-of-distribution scores, distance-aware
last layers, active learning. They are drop-in replacements: the arguments of the plain
layer, plus ``coeff``. On their own they give no uncertainty; they keep the features
informative for a head that does.

.. figure:: ../auto_examples/images/sphx_glr_plot_spectral_features_001.png
   :target: ../auto_examples/plot_spectral_features.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_spectral_features.py`, two residual networks
classify the same data. The distance of their features to the nearest training feature
follows the distance to the training inputs more closely with
:class:`~kleros.layers.SpectralLinear` layers than with :class:`torch.nn.Linear` layers,
which leave a band of low scores that runs away from the data. Along input directions
the label ignores, the spectral network flags small shifts more reliably.

The layers
----------

==============================================  ==========================================
Layer                                           Replaces
==============================================  ==========================================
:class:`~kleros.layers.SpectralLinear`          :class:`torch.nn.Linear`
:class:`~kleros.layers.SpectralConv1d`          :class:`torch.nn.Conv1d`
:class:`~kleros.layers.SpectralConv2d`          :class:`torch.nn.Conv2d`
:class:`~kleros.layers.SpectralBatchNorm1d`     :class:`torch.nn.BatchNorm1d`
:class:`~kleros.layers.SpectralBatchNorm2d`     :class:`torch.nn.BatchNorm2d`
:class:`~kleros.layers.AOLLinear`               :class:`torch.nn.Linear`
:class:`~kleros.layers.AOLConv1d`               :class:`torch.nn.Conv1d`
:class:`~kleros.layers.AOLConv2d`               :class:`torch.nn.Conv2d`
==============================================  ==========================================

The last three are almost-orthogonal layers, which bound the same constant with a closed
form instead of an estimate (:ref:`below <spectral-aol>`).

The math
--------

A map :math:`f` is :math:`c`-Lipschitz when
:math:`\lVert f(x) - f(x') \rVert \le c \lVert x - x' \rVert`. For a linear layer the
smallest such :math:`c` is the spectral norm :math:`\sigma` of the weight, its largest
singular value. Each spectral layer uses the weight

.. math::

    \tilde W = \frac{W}{\max(1, \hat\sigma / c)},

so its Lipschitz constant is at most :math:`c` = ``coeff`` up to the error of
:math:`\hat\sigma`, which never exceeds :math:`\sigma` (see the limits below). The
division is **soft**:
weights whose norm is already below :math:`c` are left unchanged [1]_, as in DUE [2]_.
:func:`torch.nn.utils.spectral_norm` instead always divides by :math:`\hat\sigma` and has no
``coeff``.

:math:`\hat\sigma` comes from power iteration [3]_ on two stored vectors. In training mode
each forward pass refines them by one step (``n_power_iterations``), without gradient, and
the gradient flows through :math:`\hat\sigma = u^\top W v`. In ``eval`` mode the stored
vectors are used as they are: the layer is deterministic, and exports to ONNX and ``.pt2``
like the plain layer.

- **Convolutions** bound the operator norm of the whole convolution, which depends on the
  input size through the padding and the stride. The power iteration applies the
  convolution and its adjoint to tensors of that size, so the layer takes ``input_size``
  and rejects inputs of another size. Normalising the reshaped kernel, as
  :func:`torch.nn.utils.spectral_norm` does, does not bound the operator norm.
- **Batch normalisation** in ``eval`` mode is the per-channel affine map
  :math:`\gamma_j (x_j - \mu_j) / \sqrt{v_j + \epsilon} + \beta_j`. Its slope can be large
  when a channel has a small running variance; the layer divides :math:`\gamma` so that the
  largest slope is at most :math:`c`.

**Residual blocks.** A residual block :math:`h(x) = x + g(x)` with :math:`g`
:math:`c`-Lipschitz and :math:`c < 1` is bi-Lipschitz:

.. math::

    (1 - c) \lVert x - x' \rVert \le \lVert h(x) - h(x') \rVert
    \le (1 + c) \lVert x - x' \rVert.

The lower bound is what prevents feature collapse. Activations such as ReLU, SiLU and tanh
are 1-Lipschitz, so a block of spectral layers and activations keeps :math:`g`
:math:`c`-Lipschitz. Use ``coeff`` below 1 (for example 0.95) in fully connected residual
networks. Deep convolutional networks lose accuracy with so tight a bound; DUE uses
``coeff=3`` there, where the lower bound no longer holds in theory and is only observed in
practice.

.. _spectral-aol:

Almost-orthogonal layers
------------------------

The spectral layers estimate the norm of their weight and divide by it, so their bound is
only as good as the estimate. :class:`~kleros.layers.AOLLinear`,
:class:`~kleros.layers.AOLConv1d` and :class:`~kleros.layers.AOLConv2d` take another
route [4]_: they rescale each input column of the weight by a factor computed from the
weight itself. Their bound is a theorem rather than an estimate. It holds for every
weight, at every training step, and for a convolution on inputs of every size, with
nothing to estimate and no state to keep. The rescaling preserves distances exactly when
the columns are orthogonal, and in the experiments of [4]_ training left the weights
close to that: hence *almost-orthogonal*.

.. code-block:: python

    self.linear = kleros.layers.AOLLinear(
        in_features=width, out_features=width, coeff=0.95
    )

.. figure:: ../auto_examples/images/sphx_glr_plot_certified_robustness_002.png
   :target: ../auto_examples/plot_certified_robustness.html
   :align: center

A network of almost-orthogonal layers has a known bound on its Lipschitz constant, the
product of its ``coeff``, so the margin of its logits certifies that no change of the input below a
radius flips the prediction. In :ref:`sphx_glr_auto_examples_plot_certified_robustness.py`,
such a network on the two moons is certified on almost every test point that a gradient
attack fails to flip. A network of :class:`torch.nn.Linear` layers, nearly as robust in
practice, certifies none at the same radius: the product of the spectral norms of its
weights, over a hundred, is too loose a bound.
The example also certifies an :class:`~kleros.layers.AOLConv1d` network on sequences
of every length after training on one.

**When to use them.** Prefer them over the spectral layers when the bound must hold at
every step, not only once power iteration has caught up with the weights, and for
convolutions whose inputs change size: they take no ``input_size``. They have no
batch-normalisation counterpart, and they are not a soft bound: a weight whose norm is
already below ``coeff`` is still rescaled. ``coeff`` defaults to 1, the layer of the
paper; below 1, as in the residual blocks above, the same recipe applies.

**The math.** With :math:`P` the weight, the layer applies :math:`c \, P D`, where
:math:`c` = ``coeff`` and :math:`D` is diagonal with

.. math::

    D_{ii} = \Bigl(\sum_j \bigl|(P^\top P)_{ij}\bigr| + \epsilon\Bigr)^{-1/2},
    \qquad \epsilon = 10^{-6}.

For every :math:`P`, :math:`\lVert P D \rVert_2 \le 1` (Theorem 1 of [4]_), and
:math:`\epsilon` only lowers :math:`D`. When the columns of :math:`P` are orthogonal,
:math:`D` normalises them and :math:`P D` has orthonormal columns, so the bound is
tight. For a convolution :math:`A`, the same rescaling applies to :math:`A^\top A`.
Its kernel, of size :math:`2k - 1`, is the cross-correlation of the kernel with
itself, and it gives one scale per input channel that bounds the operator norm on
inputs of any size (Lemma 2 of [4]_). Strides, zero padding, dilation and groups keep
the bound (design 0030).

The layers start with zero bias and, when they do not narrow, orthogonal: the linear
layer with orthonormal columns (when ``out_features >= in_features``), the convolutions
with such a matrix at the centre tap and zeros elsewhere, so that a "same"
convolution, with an odd kernel size and ``out_channels >= in_channels``, starts as
``coeff`` times an isometry.

A layer with fewer outputs than inputs has no isometry, and ``weight_init`` picks its
start. The default, ``"orthogonal"``, draws orthonormal rows. Their columns overlap, so
:math:`D` shrinks them: a 64-to-16 layer starts on average at about 0.6 ``coeff``.
``"repeated"``, the start of the code of [4]_, gives each input one direction of an
orthogonal matrix, drawn with replacement and scaled so that the rows of
:math:`|P^\top P|` sum to 1. Then
:math:`D` is the identity and the layer starts at exactly ``coeff``, but a direction
that no input draws stays unused. ``"balanced"`` deals the inputs out in groups of
equal size, so that every direction is used.

Which start to choose depends on where the network narrows. In a stack of narrowing
layers the shrinking of ``"orthogonal"`` compounds, and no later layer can scale the
signal up by more than its ``coeff``: there ``"repeated"`` raised the accuracy and the
certified accuracy of a network of five narrowing layers on FashionMNIST by 2 to 5
points (design 0030). In a regression through three narrowing layers it fit the
training data faster but reached no better test NLL, so compare the two starts on
held-out data. A network that keeps its width and narrows only at its last layer
gained nothing from a tight start, and in one such network, on sequences, its certified
accuracy fell by about 20 points. Keep the default there. ``"balanced"`` gained nothing
over ``"repeated"``.

.. code-block:: python

    dims = [784, 512, 256, 128, 64, 10]
    self.layers = nn.ModuleList(
        kleros.layers.AOLLinear(in_features=a, out_features=b, weight_init="repeated")
        for a, b in zip(dims[:-1], dims[1:])
    )

**No normalisation layers.** :class:`torch.nn.LayerNorm` divides by a standard deviation
that can come close to zero, and :class:`torch.nn.BatchNorm1d` multiplies by
:math:`\gamma / \sqrt{\mathrm{var} + \epsilon}`: neither has a useful bound, so either
voids the certificate. The networks of [4]_ and of the gallery have none; orthogonal
weights and an activation that keeps the norm, such as MaxMin, keep the scale of the
signal and of the gradients instead. :class:`~kleros.layers.SpectralBatchNorm1d` keeps
the bound for the ``eval``-mode map, but with ``coeff`` at most 1 it can only shrink, so
it cannot undo a contracting start.

Costs and limits
----------------

- **Cost**: one power-iteration step costs two matrix-vector products for a linear layer,
  and a convolution and its adjoint on a single input for a convolution: a few percent of a
  training step of a convolutional network. In ``eval`` mode only :math:`\hat\sigma` is
  recomputed.
- **The bound needs a converged estimate.** Power iteration approaches :math:`\sigma` from
  below. The layers run 15 steps when built and one per training step after, which tracks
  the slowly changing weights but lags them: the norm can end a few percent above
  :math:`c`. A layer loaded from a ``state_dict`` keeps its vectors.
- **Batch normalisation** is bounded for the running statistics, that is for the
  ``eval``-mode map that is served. During training the batch statistics normalise the
  input, so the bound holds only approximately.
- **Almost-orthogonal layers** compute :math:`P^\top P`, or for a convolution the
  cross-correlation of the kernel with itself, at every forward pass. The cost does not
  depend on the batch: in design 0030 it adds about 10 % to a training step of a
  64-channel :math:`3 \times 3` convolution, and doubles that of a small 256-wide linear
  layer. In an ONNX graph it acts on constants, which onnxruntime folds into the weights
  when it creates the session, so the session costs what the plain layers cost. A
  ``.pt2`` program exported without AOTInductor recomputes it at every call.
- **The bound holds in exact arithmetic.** The rescaled weight is computed in at least
  float32 and then rounded to the dtype of the weight; under :func:`torch.autocast`,
  the matrix product or convolution rounds it again to the autocast dtype, even for
  float32 weights. In float32 the rounding is negligible; in float16 or bfloat16 it can
  raise the norm slightly above ``coeff`` (Notes of :class:`~kleros.layers.AOLLinear`),
  so a certificate that must hold needs float32 weights and autocast off.
- **The hard bound contracts weights far from orthogonal.** On a random Gaussian
  :math:`256 \times 256` weight the rescaled norm is about 0.53, not 1. Keep the
  orthogonal start of ``reset_parameters``; a Kaiming start would make a deep stack shrink
  its signal. The evidence of [4]_ is certified robustness on images; whether the hard
  bound costs accuracy on tabular data, or helps the OOD scores of a distance-aware head
  more than the soft one, is not measured.
- **Not every network.** Attention, layer normalisation and unbounded skip connections are
  not covered; a network that contains them has no bound.
- **Small data.** In design 0006, a spectrally normalised backbone was essential on a few
  hundred samples (without it every distance-aware head overfitted), and neutral on MNIST,
  where it cost 0.4 points of accuracy.

References
----------

.. [1] H. Gouk, E. Frank, B. Pfahringer and M. J. Cree, "Regularisation of neural networks
   by enforcing Lipschitz continuity", Machine Learning 110, 2021. :arxiv:`1804.04368`
.. [2] J. van Amersfoort, L. Smith, A. Jesson, O. Key and Y. Gal, "On feature collapse and
   deep kernel learning for single forward pass uncertainty", 2021. :arxiv:`2102.11409`
.. [3] T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, "Spectral normalization for
   generative adversarial networks", ICLR 2018. :arxiv:`1802.05957`
.. [4] B. Prach and C. H. Lampert, "Almost-orthogonal layers for efficient general-purpose
   Lipschitz networks", ECCV 2022. :arxiv:`2208.03160`
