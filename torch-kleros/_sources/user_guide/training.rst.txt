.. _training:

Training
========

Train a head with :class:`kleros.losses.NLLLoss`, the negative log likelihood of the targets
under the predicted distribution (:class:`~kleros.layers.IndependentSplineQuantile` trains
with :class:`kleros.losses.CRPSLoss` instead, see :ref:`training-crps`):

.. code-block:: python

    loss_fn = kleros.losses.NLLLoss(head)
    for x, y in loader:
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()

Missing targets and weights
---------------------------

Pass ``mask`` (bool, ``True`` = observed) per sample, shape ``[B...]``, or per element,
shape ``[B..., *event_shape]``. Masked targets may be NaN: the loss replaces them with an
in-support value and removes their terms with ``torch.where``, so neither the loss nor the
gradients see a NaN. ``weight`` takes the same two shapes.

``reduction="mean"`` divides the weighted sum by the number of samples, even with weights,
so the loss scale does not depend on how many targets are observed. This differs from the
weighted mean of :class:`torch.nn.CrossEntropyLoss`.

With ``validate=True`` (the default) the loss checks eagerly that observed targets lie
in the head's support and names the bad positions. On its first call it also warns when
the targets are far from order one in standardised units, usually because
:meth:`~kleros.layers.DistributionHead.estimate_target_stats_` was not called (see
:ref:`standardisation-skipped`).

These two checks are the only training code that reads tensor values on the host. Such a
read waits for the device to finish (a sync), and it breaks
``torch.compile(fullgraph=True)``, so head methods never do it. The checks are a
deliberate exception, because a wrong target is cheaper to report where it enters than
to debug as a ``NaN`` later: the support check costs one sync per call and the scale
check one sync per loss. Pass ``validate=False`` under :func:`torch.compile` or when
every millisecond counts; the head methods then contain no Python branch on tensor
values.

.. _training-crps:

Training with the CRPS
----------------------

The likelihood judges a prediction by the density at the target. The continuous ranked
probability score (CRPS) judges it by the whole cdf:

.. math::

    \mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
        \bigl(F(x) - \mathbf{1}\{x \ge y\}\bigr)^2 \, dx .

It is zero for a point prediction on the target, grows with the distance of the predicted
mass from it, and is the absolute error when the prediction is a single point. Like the
likelihood it is a proper scoring rule [1]_: on average it is smallest for the true
distribution. It is in the units of the target.

:class:`kleros.losses.CRPSLoss` is used exactly as ``NLLLoss``, with the same masks,
weights, reductions and checks:

.. code-block:: python

    head = kleros.layers.IndependentSplineQuantile(event_shape=1)
    loss_fn = kleros.losses.CRPSLoss(head)
    loss = loss_fn(model(x), y)

**Which heads.** The loss needs a head with a closed-form score, ``head.has_crps``:
every ``Independent*`` head of a real, positive, bounded, count or ordinal target except
:class:`~kleros.layers.IndependentJohnsonSU`,
:class:`~kleros.layers.IndependentStudentTLearnedDf`,
:class:`~kleros.layers.IndependentStable`, the mixtures of logistic or Student's t
components and the right-censored heads, whose score would need the
censoring distribution. :class:`~kleros.layers.IndependentStudentT` needs
``df > 1/2`` and :class:`~kleros.layers.IndependentSkewStudentT` ``df > 1``; for
:class:`~kleros.layers.IndependentBernoulli` the score is the Brier score. For any other
head the loss raises ``NotImplementedError`` and names the loss that trains it. The score
is that of one real variable, so joint and nominal heads have none; of the directional
heads, :class:`~kleros.layers.IndependentVonMises` has the circular score below.

**Counts, ordered classes and angles.** On the integers the integral is the ranked
probability score [2]_, :math:`\sum_k (F(k) - \mathbf{1}\{y \le k\})^2`, which credits
probability placed on the classes or counts next to the observed one, where the
likelihood sees only the probability of the observed one. On the circle the integral has
no meaning; :class:`~kleros.layers.IndependentVonMises` uses the circular score [3]_,
:math:`\mathbb{E}\,d(X, y) - \tfrac12 \mathbb{E}\,d(X, X')` with :math:`d` the arc
distance, whose derivative in :math:`y` is also between -1 and 1. It is proper, and
strictly proper among von Mises distributions; it does not see the even harmonics of a
general distribution on the circle (for example two modes half a turn apart).

For :class:`~kleros.layers.IndependentOrdinalLogistic` on 6497 samples of 11 features
graded in 7 ordered classes (the data of the gallery example on ordered classes, the
same network, 1500 Adam steps, a fixed test set of 1625 samples, mean of three draws of
each training set), the score helps when labels are few and costs a little when they
are many:

.. list-table::
   :header-rows: 1
   :widths: 22 19 19 19 19

   * - Training labels
     - test NLL, ``NLLLoss``
     - test NLL, ``CRPSLoss``
     - test RPS, ``NLLLoss``
     - test RPS, ``CRPSLoss``
   * - 250
     - 1.665
     - 1.582
     - 0.553
     - 0.539
   * - 500
     - 1.355
     - 1.327
     - 0.456
     - 0.455
   * - 1000
     - 1.161
     - 1.156
     - 0.392
     - 0.393
   * - 4872
     - 1.055
     - 1.059
     - 0.351
     - 0.352

Without early stopping the likelihood overfits a few hundred labels, and the score,
whose gradient is bounded, overfits less: it wins even by the likelihood's own measure.
From about 1000 labels the two are equal within the spread of the draws.

**When to use it.** It is the only loss of
:class:`~kleros.layers.IndependentSplineQuantile`, whose step density maximum likelihood
cannot fit (:ref:`heads-spline-quantile`). For the other heads it is an alternative to the
likelihood. Both are proper, so both recover the true distribution when the head's family
contains it; they differ in what one target can do to the fit. The derivative of the
score in the target is :math:`2 F(y) - 1`, between -1 and 1, while that of the negative
log likelihood grows with the distance of the target (for the normal, as its square). So
a few distant targets widen a fit by the likelihood, and hardly move a fit by the score.

The table gives the error of the fitted quantiles at the levels 0.05 to 0.95, in units of
the interquartile range of the true distribution, on synthetic tasks whose conditional
quantiles are known (the same network, 2000 steps, three seeds):

.. list-table::
   :header-rows: 1
   :widths: 46 18 18

   * - Training data and head
     - ``NLLLoss``
     - ``CRPSLoss``
   * - Drawn from the head's own family (mean ratio over 10 heads)
     - 1
     - 1.05
   * - 5 % of the targets replaced by distant ones, ``IndependentNormal``
     - 1.02
     - 0.065
   * - The same, ``IndependentLaplace``
     - 0.33
     - 0.14
   * - The same, ``IndependentStudentT(df=3)``
     - 0.11
     - 0.11
   * - Noise with heavier tails than the head's, ``IndependentNormal``
     - 0.22
     - 0.093

- *The family fits*: use the likelihood. It is the efficient estimator: the quantiles of
  the score are 5 % further off after 2000 steps and 20 % after 250.
- *A few distant targets, and a family with light tails*: the score keeps the fit, where
  the likelihood widens every interval (its 90 % interval then covers 99.7 % of clean
  targets). A family with heavier tails absorbs them under either loss, and is the first
  choice when the head can be changed.
- *The family does not fit*: the score fits the centre and gives up the tails. In the last
  row its quantiles at 0.01 and 0.99 are twice as far off as the likelihood's, and its
  90 % interval covers 87 %. Check the coverage of the intervals that are served.

The score is also less sensitive to the learning rate: at a rate ten times larger the
likelihood of the second row no longer converges, and the score is unchanged.

**Units.** Because the score has the units of the target, a sum over target elements in
original units would be dominated by the element with the largest unit. The loss therefore
divides the score of each element by the head's ``target_scale``;
:meth:`~kleros.layers.DistributionHead.crps` itself returns original units, for
reporting. With :term:`per-row statistics` the loss does not see the scale of a row:
pass ``weight=1 / target_scale`` of each row. The statistics of
:class:`~kleros.layers.IndependentLogNormal`,
:class:`~kleros.layers.IndependentMixtureLogNormal` and
:class:`~kleros.layers.IndependentHurdleLogNormal` describe ``log y``; their unit of
``y`` is ``exp(target_loc) * target_scale``. The values of the two losses are not comparable:
compare models by one score on held-out data.

**Accuracy and cost.** The published formulas of the score subtract terms of the size of
the target to leave a result of the size of the spread, which costs float32 its digits
when the distribution is narrow: the published log-normal score is wrong by 7 % at a
relative spread of 1e-4, and negative for some targets at 1e-6. The library uses centred
forms, accurate to 1e-6 there. Two limits remain. The score of
:class:`~kleros.layers.IndependentLogNormal` and of
:class:`~kleros.layers.IndependentGamma` loses its digits where float32 no longer
resolves the spread of the target, as their ``log_prob`` does, and overflows where their
mean does. And the cost differs by head: per 4000 elements on one thread, the loss and
its gradient take 0.1 ms for the normal, Laplace, logistic, Cauchy, asymmetric Laplace
and Bernoulli heads, as the likelihood does; 0.5 to 2.4 ms for the Gumbel, mixture,
censored normal and log-normal heads; 0.65 ms for the Student's t head, whose incomplete
beta function per element has a Chebyshev form; 7 ms for the gamma head, which needs an
incomplete gamma function per element. Against
their own likelihood, the other heads cost less (ordinal), 3 to 4 times (discrete
Laplace, beta-binomial, Poisson, skew Student's t; the binomial 2.6 times and the
truncated normal 2.7 times with two bounds), 7 to 11 times (zero-inflated Poisson,
truncated normal with one bound, Laplace mixture), 20 to 40 times (negative
binomial, beta, zero-one inflated beta, hurdle, zero-inflated negative binomial,
von Mises), 75 times (log-normal mixture) and 100 times (Weibull). Each head's Notes
give its float32 accuracy and limits; the scores built on the incomplete beta function
(negative binomial, beta) share its float32 floor, about 1e-5 absolute.

**Without a closed form.** For a head without ``has_crps``, the score can be estimated
from two sets of draws — :meth:`~kleros.layers.DistributionHead.sample` for evaluation,
or ``rsample`` to train with gradients — as
:math:`\mathbb{E}|X - y| - \tfrac12 \mathbb{E}|X - X'|`. With 16 draws per set its
quantiles are 8 % further off than those of the closed form, at 8 to 19 times its cost
for the normal, Laplace, logistic, Cauchy and asymmetric Laplace heads, and it does not
converge for a distribution without a mean.

.. _training-weight-decay:

Optimizer and weight decay
--------------------------

The examples train with :class:`torch.optim.Adam`. kleros needs no particular optimizer:
whatever trains the network trains its layers. Weight decay is the part to watch.

Weight decay pulls every parameter it reaches towards 0, by ``lr * weight_decay`` of its
value per step. For the weights of a plain layer, 0 is a neutral value. For parameters
that kleros layers own, it is not:

- the posterior of the Bayesian modules and of the last-layer heads (``weight_rho``,
  ``scale_tril_raw``, ``noise_rho``, ...): decay moves the posterior, on top of the KL
  term that the ELBO already contains;
- the inducing points and lengthscales of the sparse GP heads and of
  :class:`~kleros.layers.RandomFourierFeatures`;
- the cutpoints of the ordinal heads, the learned ``df`` of
  :class:`~kleros.layers.IndependentStudentTLearnedDf`, and ``alpha`` and ``beta`` of
  :class:`~kleros.layers.IndependentStable`.

These parameters often receive weak gradients, so the decay can win against the data.
How far it moves them grows with ``lr * weight_decay * steps``. On a short run with many
rows (:class:`torch.optim.AdamW` with its default ``weight_decay=0.01``, 5000 steps at
``lr=3e-3``, 4000 rows) nothing measurable changed. With ``weight_decay=0.1`` on every
parameter, a network of :class:`~kleros.layers.BayesianLinear` layers reached a test NLL
of −0.006 instead of −0.149. Longer runs and smaller datasets lie further along this
scale.

**Do not decay the parameters of these layers.** With :class:`torch.optim.AdamW`, or any
optimizer with a decay term, decay the weight matrices of the plain layers only:

.. code-block:: python

    plain = (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)
    decay = [m.weight for m in model.modules() if isinstance(m, plain)]
    ids = {id(p) for p in decay}
    rest = [p for p in model.parameters() if id(p) not in ids]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
        lr=3e-3,
    )

No kleros layer subclasses a torch layer, so ``plain`` matches none of them. The
feature layers (numerical embeddings, spectral layers, the TabM backbone) own no
posterior and no distribution parameter; two gallery scripts train them with
``AdamW`` and a light decay.

Initialising the head
---------------------

A good starting point speeds up training and avoids early divergence.
:meth:`~kleros.layers.DistributionHead.init_bias_` sets the bias of ``proj`` so that the
head starts at given values, in original units:

.. code-block:: python

    head.init_bias_(proj, loc=y_train.mean(), scale=y_train.std())
    head.init_bias_(proj, zero_weight=True, loc=torch.tensor([-1.0, 0.0, 1.0]))  # mixtures

``zero_weight=True`` also zeroes the matching rows of ``proj.weight``, so the start is
exact for every input. For mixtures it then needs component values that differ, because
identical components receive identical gradients and never separate. Logits also accept
probabilities through their probs alias: ``probs=`` for ``logits``.

References
----------

.. [1] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction,
   and estimation. Journal of the American Statistical Association 102(477), 359-378.
   :doi:`10.1198/016214506000001437`
.. [2] Epstein, E. S. (1969). A scoring system for probability forecasts of ranked
   categories. Journal of Applied Meteorology 8(6), 985-987.
.. [3] Grimit, E. P., Gneiting, T., Berrocal, V. J. and Johnson, N. A. (2006). The
   continuous ranked probability score for circular variables and its application to
   mesoscale forecast ensemble verification. Quarterly Journal of the Royal
   Meteorological Society 132(621C), 2925-2942. :doi:`10.1256/qj.05.235`
