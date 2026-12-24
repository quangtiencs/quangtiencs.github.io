.. _evaluation:

Evaluation of the heads
=======================

Every head is measured on three criteria, with the same script and the same settings, so
that heads can be compared and a new head is held to the same standard:

* **Numerical stability**: does the loss stay finite, with finite gradients, when the
  network outputs extreme values, and how close are float32 results to float64?
* **Convergence**: how quickly does training approach the true conditional distribution?
* **Inference support**: which quantities a trained head serves, how they are computed, and
  what they cost when exported.

The numbers come from ``benchmarks/evaluate_heads.py``; :ref:`evaluation-results` lists them.
They describe one machine and one synthetic task, so read them as a comparison between heads,
not as absolute guarantees.

How each criterion is measured
------------------------------

Numerical stability
~~~~~~~~~~~~~~~~~~~

*Extreme outputs.* Targets are drawn from the head at typical distribution parameters. The
loss and its gradient with respect to the raw outputs are then evaluated in float32 at raw
outputs drawn from :math:`\mathcal{N}(0, 10^2)` and :math:`\mathcal{N}(0, 30^2)`, far beyond
what a trained network produces. The table reports the share of samples whose gradient is
finite at ``x30``.

*float32 accuracy.* At raw outputs from :math:`\mathcal{N}(0, 1)` ("typical") and
:math:`\mathcal{N}(0, 3^2)` ("wide"), ``log_prob`` and the quantiles at levels
:math:`10^{-3}, \dots, 1 - 10^{-3}` are computed in float32 and compared with float64 at the
same float32-rounded distribution parameters and targets: the ``log_prob`` error relative to
:math:`1 + |\log p|`, and the quantile error :math:`|F(Q_{32}(q)) - q|` with the float64 cdf
:math:`F`. As in the contract tests, levels whose exact quantile float32 cannot represent (it
under- or overflows, or rounding it alone misses the tolerance) are left out. For count heads
the quantiles are whole numbers, and the table gives the share that equals float64, or is
one off where the cdf jumps within :math:`10^{-4}` of the level. Heads without quantiles
(categorical heads, and the directional heads, whose unit vectors have no order) are
judged on ``log_prob`` alone.

Verdicts:

* **stable**: finite loss and gradients at ``x10`` and ``x30``, a typical ``log_prob`` error
  at most :math:`10^{-4}`, and typical quantiles within :math:`10^{-4}` (exact for counts);
* **stable to raw x10**: the same, except that some gradients overflow at ``x30``;
* **limited**: a criterion fails at ``x10``, at typical distribution parameters, or the
  convergence runs produce ``NaN``; the verdict names it.

*Accuracy against SciPy.* The float32 accuracy above compares a head with itself in
float64, so it cannot see an error that both dtypes share. The gallery example
:ref:`sphx_glr_auto_examples_plot_numerical_accuracy.py` compares both dtypes with SciPy:
the special functions that Kleros computes itself because ONNX lacks them (the
incomplete gamma and beta functions, the normal cdf and its inverse, ...), and the
``log_prob``, ``cdf`` and quantiles of every head that SciPy also has. In float64 most
heads agree with SciPy to :math:`10^{-13}` or better; float32 stays within a few
roundings of its precision.

.. figure:: /auto_examples/images/sphx_glr_plot_numerical_accuracy_001.png
   :width: 100%

   Largest error against SciPy of the special functions (left) and of the heads, in
   float32 (middle) and float64 (right). The dashed lines mark each dtype's machine
   epsilon.

Convergence
~~~~~~~~~~~

A teacher network, a fixed random two-layer network whose raw outputs vary by about
:math:`\pm 1.5` over the inputs :math:`x \sim U(-1, 1)^4`, defines the true distribution
parameters of the same head; targets are drawn from it, 8000 for training and 4000 for
testing (draws that float32 rounds out of the support, such as a Dirichlet share below
:math:`10^{-45}`, are dropped and counted). A student MLP (two hidden layers of 64,
SiLU) ending in the same head, with ``estimate_target_stats_`` where the head has
statistics, trains with Adam (learning rate :math:`3 \cdot 10^{-3}`, batch 256) for 2000
steps. A head with weights of its own takes the student's, trained with the rest; the
teacher of :class:`~kleros.layers.AnyOrderCategorical` gets :math:`N(0, 1)` weights in its
conditioner, whose starting weights would give nearly uniform, independent labels. Every 25 steps the **excess test NLL**, the student's test NLL minus the
teacher's per target element, is recorded, for three seeds. A head that trains with
:class:`~kleros.losses.CRPSLoss` (:class:`~kleros.layers.IndependentSplineQuantile`) is
trained and measured with it instead: the table then gives the excess test CRPS, in
standardised units.

The table gives the median number of steps until 90 % of the initial excess is gone, the
initial excess and the excess left after 2000 steps. A relative criterion is used because the
families differ in how much one sample says about the parameters; the excess left at the end
is limited by the 8000 training samples, the same for every head. Verdicts: **fast** within
500 steps, **moderate** within 2000, **slow** otherwise (some seed did not get there).

Inference support
~~~~~~~~~~~~~~~~~

From the code: whether the cdf exists, how quantiles are computed (closed form, safeguarded
Newton, bisection, or a signed root for counts) and whether ``rsample`` exists. Measured on a small model with a
batch of 1024 rows, serving the head's default summaries and quantiles: the median latency of
the eager model, of the ONNX graph in onnxruntime (and its number of nodes), of the ``.pt2``
program and of the AOTInductor package. Every head exports to all three formats; the
latencies are those of CPU inference, on the machine recorded in the JSON file.

.. _evaluation-results:

Results
-------

.. include:: evaluation_table.inc

Reading the results
-------------------

* **stable to raw x10** (asymmetric Laplace, beta, gamma, hurdle gamma, log-logistic,
  Dagum, Kumaraswamy, Tweedie, negative binomial, zero-inflated negative binomial): at
  ``x30`` a ``positive_exp`` distribution parameter reaches its cap :math:`e^{80}` next to
  a scale or another shape at ``min_positive``, and the true gradient, about their ratio,
  exceeds the float32 range. The loss stays finite, except for the Dagum head, whose
  negative log likelihood itself exceeds float32 for a hundredth of the rows, where
  ``shape`` and ``concentration`` both reach :math:`10^{26}` or more, and the Tweedie
  head, for three rows in a thousand, where ``event_rate`` times ``y / rate`` leaves the
  float32 range. A trained network does
  not produce such outputs, and gradient clipping removes the overflow.
  :class:`~kleros.layers.GaussianCopulaLowRank` (with a gamma marginal) is stable to ``x10``
  for another reason: at ``x30`` the marginal's concentration reaches ``1e26`` or
  ``1e-6``, which gives normal scores of ``1e13``, while ``scale_diag`` at ``min_positive``
  makes the correlation nearly singular; the whitened scores then overflow when squared,
  as in :class:`~kleros.layers.MultivariateNormalTriL`, for 3 % of the losses.
* **limited: non-finite at raw x10** has two causes. For the Gumbel and Weibull heads the
  negative log likelihood itself exceeds float32, through :math:`e^{-z}` and
  :math:`(y / \text{scale})^k` (for example :math:`e^{5838}`), so the loss is ``inf``; only
  float64 holds such values. For :class:`~kleros.layers.MultivariateNormalTriL`, a diagonal
  of ``scale_tril`` at ``min_positive`` next to off-diagonal entries of order 1 makes the
  gradient overflow, and ``inf - inf`` gives ``NaN``.
* **slow** convergence has three causes. Mixtures have to separate their components first, which
  takes 1000 to 2000 steps. The Johnson SU and Weibull teachers reach shapes (``tailweight``
  0.14, ``concentration`` 0.05) whose targets span tens of orders of magnitude: the
  standardisation by the mean or standard deviation of ``y`` is then dominated by a few
  extreme targets, the bulk sits at a tiny scale in standardised units, and training stalls.
  For the Johnson SU head, ``estimate_target_stats_(y, robust=True)`` removes the stall: 90 %
  of the excess goes in 25 to 50 steps, and 0.04 to 0.07 nats remain instead of 8 to 26 (see
  :ref:`standardisation`). The Weibull head is scale-only and takes no robust statistics;
  dividing by the median instead of the mean made its training worse in this benchmark, so
  its slow convergence remains.
  The histogram head is not slow to learn: one seed of three removes 90 % of the excess
  within 250 steps, and the other two stay 0.001 and 0.012 nats above the threshold at
  their best. Its 32 bin probabilities per input are estimated from the samples, which
  leaves about 0.05 nats, and the excess grows again after 500 steps as the network fits
  the noise of the training set (design 0017).
* **Serving cost** follows the quantile method. Closed-form heads serve 1024 rows in under
  half a millisecond in every format, and onnxruntime is often the fastest; the truncated
  normal, whose quantiles work in log space so that a vanishing interval mass cannot
  underflow, takes about 3 ms eager and 9 ms in onnxruntime. Heads whose quantiles are
  found by root finding evaluate the cdf at every step. Newton's and Halley's methods
  need few steps: the gamma and hurdle gamma heads take about 5 ms, the beta head 12 ms
  and the Dirichlet head 32 ms. Bisection needs more steps but a cheaper cdf: the
  mixtures take 3 to 6 ms (the Student-t mixture bisects on a Chebyshev series of its
  cdf, design 0021). The count heads need no bisection beyond two steps: Newton on a
  signed root puts their quantile within one count (design 0024). The Poisson and
  binomial heads serve in 2 to 5 ms eager and 5 to 10 ms in onnxruntime, with 1 200 to
  2 300 nodes; the negative binomial heads, which first solve for a gamma quantile, in
  10 ms eager and 22 ms in onnxruntime, with about 4 000 nodes. onnxruntime is 1.6 to
  3.1 times slower than eager PyTorch for these heads. AOTInductor is 2.9 to 4.8 times
  faster than eager for the mixtures (not for the average of an ensemble) and up to 1.5
  times for the other heads that find a root. Serve fewer levels, or ``mean`` and
  ``stddev`` only, when latency matters.
* A negative excess NLL at the end (beta) is sampling noise of the 4000 test targets, about
  0.02 nats.
* The spline quantile head removes 90 % of its excess in 25 steps partly because it starts
  wide: at raw outputs of 0 its 19 knots span 12.5 standardised units, so the first steps
  only pull the knots in. Its ``wide`` quantile error, 3e-4, comes from gaps about
  a millionth of the spread wide: the cdf is nearly a jump there, so rounding a quantile
  next to it to float32 changes its level, while the quantile itself is right to rounding.
* The rational-quadratic spline head is slow because its teacher has 38 distribution
  parameters per input, whose random values give densities with many sharp modes. The
  network needs more than 500 steps to learn them even when it is fitted to the teacher's
  raw outputs directly, and from one target per input it learns them more slowly still:
  no learning rate, weight decay, CRPS warm start or smaller number of knots reached the
  threshold within 2000 steps. With four times the samples and four times the steps, all
  three seeds reach it (design 0035). Its ``wide`` errors come from its steepest pieces: raw values
  of scale 3 give derivative ratios in the thousands, where the log density changes by its
  slope times the rounding of ``y`` and the cdf is nearly a jump, so float32 keeps few
  digits of ``log_prob`` there, as of any density so steep.

Reproducing the numbers
-----------------------

From the repository root::

    python benchmarks/evaluate_heads.py                          # every head
    python benchmarks/evaluate_heads.py --only IndependentGamma  # one head
    python benchmarks/evaluate_heads.py --table-only             # the table from the JSON

The raw results, with the convergence curves of every seed and the machine they come from,
are in ``benchmarks/results/head_evaluation.json``.
