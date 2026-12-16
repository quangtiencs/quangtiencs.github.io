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
follows the distance to the training inputs with a correlation of 0.85 for
:class:`torch.nn.Linear` layers, which leave a band of low scores that runs away from the
data, and 0.94 for :class:`~kleros.layers.SpectralLinear` layers. Along input directions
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
==============================================  ==========================================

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
