.. _random-features:

Random Fourier features
=======================

A Gaussian process is uncertain wherever it has seen no data, because its kernel
compares a new input with every training input. It also costs the cube of the number of
rows. **Random Fourier features** [1]_ keep the first property at the cost of a linear
layer. They map an input to cosines and sines of fixed random projections, chosen so
that the inner product of two outputs estimates the kernel of the two inputs. A linear
layer on those outputs is then an approximate kernel machine, and a Bayesian linear
layer, which :ref:`variational last layers <last-layer>` already provide, an approximate
Gaussian process.

.. code-block:: python

    features = kleros.layers.RandomFourierFeatures(in_features=128, out_features=128)
    with torch.no_grad():
        features.estimate_lengthscale_(backbone(x_train))   # once, before training

    head = kleros.layers.VariationalRegressionNormal(
        in_features=128, event_shape=1, prior_scale=1.0     # the outputs have norm 1
    )
    head.estimate_target_stats_(y_train)
    model = nn.Sequential(backbone, features, head)

    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    loss = loss_fn(model(x), y)

    params = model.eval()(x_new)
    head.epistemic_stddev(params)                 # grows between clusters of data too

When to use them
----------------

Use :class:`~kleros.layers.RandomFourierFeatures` between a backbone and a variational
head when the head should be uncertain between clusters of training data, not only
outside all of them, and when its fit should follow a function that a linear last layer
smooths. It needs no inducing points, it works with every variational head, including
the classifiers, and its graph is a matrix product, a cosine and a sine.

.. figure:: ../auto_examples/images/sphx_glr_plot_random_fourier_features_002.png
   :target: ../auto_examples/plot_random_fourier_features.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_random_fourier_features.py`, three last layers
share one backbone of :ref:`spectral layers <spectral>`. The variational head alone is
confident in the gap between two clusters; with random Fourier features its epistemic
standard deviation there is eight times its value on the data, as for the sparse GP
head, and its test NLL is the lowest of the three (−0.70 against −0.44 for the sparse GP
and −0.04 for the head alone, over three seeds in design 0012).

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * -
     - Random Fourier features and a variational head
     - :ref:`Sparse GP head <sparse-gp>`
   * - Before training
     - ``estimate_lengthscale_``
     - ``init_inducing_``
   * - Heads
     - every ``Variational*`` head
     - regression and classification heads of their own
   * - Far from all data
     - the spread levels off below the prior
     - the spread returns to the prior; ``ood_score``
   * - Raw inputs of few dims
     - trains slowly; ``fit_posterior_`` fits the head at once
     - trains fast
   * - Cost per row
     - :math:`O(R D)` for the features, :math:`O(R^2)` in the head
     - :math:`O(M D + M^2)`

Use a :ref:`sparse GP head <sparse-gp>` when the model must flag inputs far from
everything it has seen, or when it sits directly on a few raw input columns.

The math
--------

With :math:`R` = ``out_features``, frequencies :math:`\omega_i` for
:math:`i = 1, \dots, R/2`, a centre :math:`c` and a lengthscale :math:`\ell`, the output
is

.. math::

    z_i = \omega_i^\top (x - c) / \ell, \qquad
    \phi(x) = \sqrt{\tfrac{2}{R}}
    \left[\cos z_1, \dots, \cos z_{R/2}, \sin z_1, \dots, \sin z_{R/2}\right].

By Bochner's theorem a shift-invariant kernel is the Fourier transform of a probability
distribution, its spectral density, and the inner product of two outputs is a Monte
Carlo estimate of that transform when the frequencies are drawn from it [1]_:

.. math::

    \phi(x)^\top \phi(x') = \tfrac{2}{R} \sum_i \cos(z_i - z_i') \approx
    k(x, x') = \rho(\lVert x - x' \rVert / \ell).

``kernel="rbf"`` (the default) estimates :math:`\rho(r) = e^{-r^2/2}`, whose spectral
density is a standard normal; ``"matern52"`` and ``"matern32"`` estimate the Matérn
kernels of the :ref:`sparse GP heads <sparse-gp-kernel>`, whose spectral densities are
standard Student's t distributions with 5 and 3 degrees of freedom [5]_.

The estimate is unbiased and exact for :math:`x = x'`, since every output has norm 1.
With independent frequencies its variance is :math:`(1 + k(2\Delta) - 2k(\Delta)^2) / R`
for :math:`\Delta = x - x'` [2]_: with 256 outputs the error is 0.015 at half a
lengthscale and 0.04 at one, for the RBF. A cosine and a sine per frequency give a lower
variance than the other form of [1]_, one cosine with a random phase, for every pair of
inputs.

**Orthogonal frequencies.** The layer draws each block of ``in_features`` frequencies
with orthogonal directions, the rows of a uniformly random orthogonal matrix, and
independent lengths [6]_. Every frequency keeps its distribution, so the estimate stays
unbiased, but the directions no longer cluster by chance, and the variance falls. In
design 0014, at half a lengthscale and one, the mean squared error of the RBF estimate
fell by a factor of 5 with 8 input dims and of 10 to 20 with 64; that of the Matérn
kernels by 1.3 to 2, because their random lengths dominate it; nothing changes with
one input dim. On a target with kinks in eight dims, the test NLL of a variational head
on the features fell by 0.05 to 0.12. The draw happens once, so inference costs the
same.

**As a Gaussian process.** Weights :math:`w \sim N(0, I)` on :math:`\phi` give
:math:`f(x) = w^\top \phi(x)` the covariance :math:`\phi(x)^\top \phi(x')`: a draw of a
Gaussian process with the estimated kernel and amplitude 1. This is the prior of a
variational head with ``prior_scale=1.0``. Its default, :math:`1/\sqrt{R}`, assumes
features of order 1 each and gives a prior :math:`\sqrt{R}` times too narrow; the head
warns on the first loss and suggests the value.

**Why the frequencies are fixed.** A model that trains its frequencies has
:math:`R D / 2` more weights and fits the data with them; it is no longer an estimate of
a kernel, and it overfits [3]_. Here they are buffers: drawn once, saved in the
``state_dict``, never trained.

The lengthscale
---------------

The lengthscale is the one number the layer learns, and its start matters: too short,
and no two training rows are similar, so the model memorises; too long, and the kernel
is flat. There is no default. ``estimate_lengthscale_(features)`` sets it to the mean
distance between at most 1000 training rows, the rule of
:meth:`~kleros.layers.SparseGPRegressionNormal.init_inducing_`, and sets ``input_loc``
to their mean. Call it with the tensor the layer will receive: ``backbone(x_train)``, or
the training inputs themselves. Training then adjusts it with the rest of the model;
``features.lengthscale_rho.requires_grad_(False)`` keeps it fixed.

Two cases need care.

- **Inputs in well-separated clusters.** The mean distance is then the distance between
  clusters, too long for a function that varies inside them, and training shortens it
  slowly. Behind a trained backbone this matters little, because the backbone adapts its
  features. On raw inputs pass a shorter ``lengthscale`` to the constructor.
- **Raw columns in different units.** The kernel has one lengthscale for every input
  dim, so standardise the columns first, as for any network. The layer does not
  standardise each dim itself: behind a backbone that would enlarge the nearly constant
  dims and undo the distances that :ref:`spectral layers <spectral>` keep.

Costs and limits
----------------

- **Uncertainty has as many directions as outputs.** A Bayesian linear layer on
  :math:`R` outputs can be uncertain along :math:`R` directions, and training rows
  narrow them. Once they are used up, the epistemic spread is small everywhere, also far
  from the data, where a Gaussian process returns to its prior. For 4000 rows in eight
  dims, the exact posterior four lengthscales from the data has a spread of 0.03 with
  128 outputs, 0.11 with 512 and 0.45 with 2048; the exact process has 0.98 (design
  0012). The layer therefore serves no out-of-distribution score: use a
  :ref:`sparse GP head <sparse-gp>` for one.
- **Fixed features train slowly; fit the head instead.** Directly on a few raw
  input columns the outputs are nearly collinear, and the head, trained by gradient
  descent, approaches its optimum slowly: on two clusters in one dim, a test NLL of −0.6
  with 64 outputs and −0.2 with 512 after 3000 steps, where the exact posterior on the
  same features reaches −1.58 and a sparse GP head −1.50. More outputs make this worse,
  not better. Under :class:`~kleros.layers.VariationalRegressionNormal`, set the
  lengthscale, then compute that exact posterior with
  :meth:`~kleros.layers.VariationalRegressionNormal.fit_posterior_` instead of training
  the head (:ref:`last-layer-fit`); in design 0016 it took 0.04 s for 256 outputs and
  4000 rows, and Adam had not reached it after 16 000 steps. The Student-t and
  discriminative classification heads have the same method (design 0020): the
  classifier fitted three spirals on 256 outputs in 0.1 s, where Adam took 72 s for a
  slightly worse bound. Behind a trained backbone the usual training is enough.
- **A prior is needed.** Least squares on :math:`R` random features of :math:`n` rows
  has a test error that peaks at :math:`R = n` [4]_: an RMSE of 30.6 against 1.17 for
  the Bayesian fit, with 200 rows in design 0012. Variational heads have the prior; a
  plain :class:`torch.nn.Linear` on the features needs weight decay.
- **Size.** A few hundred outputs suffice behind a backbone (128 and 512 give the same
  test NLL in design 0012). The head's dense covariance holds :math:`R^2 / 2` weights;
  use ``covariance="diagonal"`` for thousands of outputs.
- **Numerics and serving.** The phase is centred on ``input_loc`` and computed in at
  least float32 with autocast off: for inputs centred 250 spreads from 0, centring keeps
  the float32 error of an output ten times smaller. The layer is deterministic and
  exports with ``Sub``, ``MatMul``, ``Cos``, ``Sin`` and ``Concat``; the frequencies are
  constants of the graph (:ref:`serving`).
- **The Matérn kernels need more outputs.** Their heavy-tailed frequencies give the
  estimate about twice the mean squared error of the RBF's at ``in_features = 8``: they
  need 1024 outputs for the error of 512 with the RBF. In higher dims the gap grows,
  because the orthogonal directions lower the RBF's error more. In design 0014 they fitted better only on raw inputs
  in one dim, and the RBF was best behind a backbone; keep ``kernel="rbf"`` unless the
  function is rough and the inputs are few.

:class:`~kleros.layers.PeriodicEmbeddings` also uses cosines and sines, for a different
purpose: learned frequencies of each scalar column, before the backbone
(:ref:`numerical-embeddings`).

References
----------

.. [1] A. Rahimi and B. Recht, "Random features for large-scale kernel machines",
   Advances in Neural Information Processing Systems 20, 2007.
.. [2] D. J. Sutherland and J. Schneider, "On the error of random Fourier features", UAI
   2015. :arxiv:`1506.02785`
.. [3] M. Lázaro-Gredilla, J. Quiñonero-Candela, C. E. Rasmussen and A. R.
   Figueiras-Vidal, "Sparse spectrum Gaussian process regression", Journal of Machine
   Learning Research 11, 2010.
.. [4] M. Belkin, D. Hsu, S. Ma and S. Mandal, "Reconciling modern machine-learning
   practice and the classical bias–variance trade-off", PNAS 116(32), 2019.
   :doi:`10.1073/pnas.1903070116`
.. [5] C. E. Rasmussen and C. K. I. Williams, "Gaussian Processes for Machine Learning",
   MIT Press, 2006, §4.2.1. :doi:`10.7551/mitpress/3206.001.0001`
.. [6] F. X. Yu, A. T. Suresh, K. Choromanski, D. Holtmann-Rice and S. Kumar,
   "Orthogonal random features", Advances in Neural Information Processing Systems 29,
   2016. :arxiv:`1610.09072`
