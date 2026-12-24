.. _metrics:

Evaluating predictive distributions
===================================

A head trained with the NLL or the CRPS reaches a low loss, but the loss does not say
*how* its predictive distributions are wrong: too narrow, too wide, biased, with the
wrong tails, or with the wrong dependence between targets. :mod:`kleros.metrics` answers
these questions on held-out targets.

The accepted standard is to *maximise sharpness subject to calibration* [1]_. A model is
:term:`calibrated <calibration>` when its probabilities match what happens: targets fall below the
predicted 0.9 quantile 90 % of the time, and events given probability 0.8 happen 80 % of
the time. :term:`Sharpness <sharpness>` is how concentrated its predictions are. A model that always
predicts the marginal distribution of ``y`` is calibrated and useless; among calibrated
models, the sharper one knows more. Models are compared with :term:`proper scoring
rules <proper scoring rule>`, whose expectation is best for the true distribution, so
that no model can gain by misreporting [2]_.

When to use which
-----------------

=============================================  =============================================
Question                                       Function
=============================================  =============================================
Is the whole distribution calibrated?          :func:`~kleros.metrics.pit`
Do the intervals hold their level?             :func:`~kleros.metrics.coverage`
How good are the intervals, width included?    :func:`~kleros.metrics.interval_score`
How good is each quantile, in the tails too?   :func:`~kleros.metrics.quantile_score`
How good is the distribution of a vector?      :func:`~kleros.metrics.energy_score`
Is the correlation between elements right?     :func:`~kleros.metrics.variogram_score`
Are a classifier's probabilities calibrated?   :func:`~kleros.metrics.reliability`
How good is the distribution overall?          :meth:`~kleros.layers.DistributionHead.nll`,
                                               :meth:`~kleros.layers.DistributionHead.crps`
=============================================  =============================================

Every function takes the head, its distribution parameters and the targets, in this
order, and returns a value per element or per row in the units of ``y``. Nothing is
averaged, so a mask or a weight is a mean over the entries you keep:

.. code-block:: python

    import torch
    import kleros

    head = kleros.layers.IndependentNegativeBinomial()
    with torch.no_grad():
        params = model(x_test)
    u = kleros.metrics.pit(head, params, y_test)             # a flat histogram is good
    hit = kleros.metrics.coverage(head, params, y_test, levels=(0.5, 0.9))
    print(hit.float().mean(0))                               # close to 0.5 and 0.9
    print(head.crps(params, y_test).mean())                  # lower is better

Calibration of the whole distribution: the PIT
----------------------------------------------

The :term:`PIT` of a target is its predictive cdf, :math:`u = F(y)`. If ``y`` is drawn
from :math:`F`, then :math:`u` is uniform on :math:`[0, 1]`, so a histogram of the PIT
values over held-out targets is a picture of calibration: flat when calibrated, U-shaped
when the predictions are too narrow (targets land in the tails too often), hump-shaped
when they are too wide, sloped when they are biased.

For counts, labels and other distributions with atoms, :math:`F(y)` alone is not uniform
even for the true model: with a Poisson rate of 0.3 most targets are 0 and all of them
get :math:`F(0) = 0.74`. :func:`~kleros.metrics.pit` then draws :math:`u` uniformly
between :math:`P(Y < y)` and :math:`F(y)` [3]_, using
:meth:`~kleros.layers.DistributionHead.cdf_below`. On 20,000 targets of a correct
Poisson model the Kolmogorov–Smirnov distance to the uniform is 0.74 at rate 0.3 and
0.07 at rate 30 without this step, and 0.005 with it (design 0025). The same holds for
the bounds of :class:`~kleros.layers.IndependentCensoredNormal`, the zero of the hurdle
and zero-inflated heads, and 0 and 1 of
:class:`~kleros.layers.IndependentZeroOneInflatedBeta`.

.. figure:: /auto_examples/images/sphx_glr_plot_overdispersed_counts_001.png
   :target: ../auto_examples/plot_overdispersed_counts.html
   :align: center

   PIT histograms of held-out hourly counts: U-shaped for a Poisson head, whose
   intervals are too narrow, and flat for a negative binomial head
   (:ref:`sphx_glr_auto_examples_plot_overdispersed_counts.py`).

A head written by a user whose distribution has atoms must implement ``_cdf_below``;
otherwise :meth:`~kleros.layers.DistributionHead.cdf_below` returns the cdf and the PIT
histogram of a correct model is not flat.

Intervals and quantiles
-----------------------

:func:`~kleros.metrics.coverage` checks whether each target lies in the closed central
interval between the quantiles at :math:`(1 - \text{level})/2` and
:math:`(1 + \text{level})/2`. Its mean should be close to the level, within about
:math:`2\sqrt{\text{level}(1 - \text{level})/N}` for :math:`N` targets. For a discrete
target the interval holds at least its level, so its coverage may exceed it. For
:class:`~kleros.layers.IndependentVonMises` the interval is an arc centred on the mean
direction, and a target is compared with it on the same branch of the circle, so arcs
that cross the cut at :math:`\pm\pi` count correctly.

Coverage alone rewards wide intervals. :func:`~kleros.metrics.interval_score` scores
the width and the misses together [2]_:

.. math::

    S(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)\,\mathbb{1}\{y < l\}
                 + \frac{2}{\alpha}(y - u)\,\mathbb{1}\{y > u\},
    \qquad \alpha = 1 - \text{level}.

:func:`~kleros.metrics.quantile_score` gives the pinball loss of each quantile; its
integral over the levels is half the CRPS, so scoring several levels shows where, body
or tails, a model gains or loses.

Vectors: energy and variogram scores
------------------------------------

The CRPS scores each element on its own, so it cannot tell a model with the right
correlation between elements from one without. The energy score [4]_ scores the joint
distribution,

.. math::

    \text{ES}(F, y) = \mathbb{E}\|X - y\| - \tfrac{1}{2}\,\mathbb{E}\|X - X'\|,

and equals the CRPS for a scalar. :func:`~kleros.metrics.energy_score` estimates it
from ``num_samples`` draws per row, with the unbiased estimator: the sum over pairs is
divided by :math:`m(m - 1)`. Dividing by :math:`m^2` instead overstates it by 6 % at
:math:`m = 10` and 1.5 % at :math:`m = 50`. The estimate of one row is noisy, a relative
standard deviation of about 0.14 at :math:`m = 50` and 0.07 at :math:`m = 200`, but
the mean over many rows is accurate.

The energy score is known to discriminate poorly between correlations; the variogram
score was proposed for that reason [5]_. It compares the differences
:math:`|y_i - y_j|^p` between elements with those the model predicts. It does not see a
shift common to all elements, so use it next to the energy score, not in place of it.

Classifiers: reliability and the ECE
------------------------------------

:func:`~kleros.metrics.reliability` groups the predictions into bins by their predicted
probability (:math:`P(y = 1)` for :class:`~kleros.layers.IndependentBernoulli`, the
largest class probability otherwise) and returns, per bin, the mean probability and the
observed frequency: the two axes of a reliability diagram [6]_. The expected calibration
error (ECE) is their mean absolute difference, weighted by the bin counts.

The binned ECE is biased upwards. With the default 15 equal-width bins, a perfectly
calibrated classifier gets about 0.02 on 2,000 predictions and 0.01 on 10,000 (design
0025), the size of the differences that are often reported as miscalibration. :func:`~kleros.metrics.reliability` therefore
returns ``ece_reference`` with every ``ece``: the error of a perfectly calibrated
classifier with the same predictions, estimated by drawing labels from the predicted
probabilities [7]_. An ``ece`` close to ``ece_reference`` is as calibrated as this sample
can tell.

.. _calibration-after-training:

Recalibrating after training
----------------------------

A network trained long on few rows fits the noise of its training rows. A classifier's
logits grow: on new rows it is overconfident, and the reliability diagram bends below the
diagonal at the top. A regression head learns too small a scale: its intervals hold fewer
new targets than their level, and its PIT piles up at 0 and 1. ``head.fit_calibration_``
keeps the network and fits a small map from its predictions to recalibrated ones, by
minimising the NLL of held-out rows. It takes the raw output of the network, so keep the
network without its head as a module of its own:

.. code-block:: python

    head = kleros.layers.IndependentCategorical(num_categories=10)
    body = nn.Sequential(backbone, nn.Linear(128, head.input_size))
    model = nn.Sequential(body, head)
    # ... train model ...
    with torch.no_grad():
        head.fit_calibration_(body(x_val), y_val)   # held-out rows, not training rows
        params = model(x_test)                      # now recalibrated

``method=`` chooses the map among ``head.calibration_methods``; the first is the default.
The map lives in buffers of the head: the ``state_dict`` saves them and the exported
graphs apply them. A fit resets the buffers of the other maps, and since it starts from
the raw output, fitting twice gives the same values.

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - ``method``
     - Heads
     - Map
   * - ``"temperature"``
     - :class:`~kleros.layers.IndependentBernoulli`,
       :class:`~kleros.layers.IndependentCategorical` (default)
     - The logits divided by one :math:`T > 0` [6]_. Never changes the most probable
       class.
   * - ``"platt"``
     - :class:`~kleros.layers.IndependentBernoulli`
     - :math:`a \ell + b` per element [8]_: the intercept moves the base rate.
   * - ``"vector"``
     - :class:`~kleros.layers.IndependentCategorical`
     - :math:`a_k \ell_k + b_k` per element and class [6]_. May change the most probable
       class.
   * - ``"sigma"``
     - every head with a location and a scale role (default)
     - Every distribution parameter of role scale times :math:`s > 0`, one per element,
       one per vector for a joint head [9]_. The location does not change.

The temperature has one number, convex in :math:`1/T`, which Newton's method finds in
float64. Platt and vector scaling are a logistic and a multinomial regression on the
fixed logits, also convex, fitted by Newton's method for every element at once. For the
Bernoulli head every map acts on ``logits`` after the link, so the temperature maps every
probability :math:`p` to :math:`\operatorname{sigmoid}(\operatorname{logit}(p)/T)`
whatever the link. σ-scaling multiplies the scales that the standardisation already
multiplies by ``target_scale``: a mixture widens each component around its own location,
and the log-normal heads scale log ``y``. Its NLL need not be convex in :math:`\log s`,
so a grid over :math:`[10^{-3}, 10^3]` and golden-section search find the minimum, about
160 passes of ``log_prob`` over the held-out rows. Heads whose scale also moves their
mean (gamma, Poisson, Weibull and the other scale-only heads) have no map, nor do the
other heads; ``fit_calibration_`` raises ``NotImplementedError`` for them.

Every fit runs in float64 on the CPU, whatever the device of the head: a head on a GPU
fits a copy of itself on the CPU and gets the fitted buffers back on its own device. So
the fit works on MPS too, which has no float64, and gives the same values on every
device. Its cost is that of its passes over the held-out rows, so it follows the cost of
``log_prob``: the :class:`~kleros.layers.IndependentStable` head, whose density is a
numerical integral, is much slower to fit than the others.

.. figure:: /auto_examples/images/sphx_glr_plot_binary_calibration_002.png
   :target: ../auto_examples/plot_binary_calibration.html
   :align: center

   An overfitted network before and after temperature and Platt scaling: on balanced
   classes both curves move close to the diagonal; on rare events the temperature makes
   the calibration worse, Platt scaling much less so
   (:ref:`sphx_glr_auto_examples_plot_binary_calibration.py`).

.. figure:: /auto_examples/images/sphx_glr_plot_regression_calibration_001.png
   :target: ../auto_examples/plot_regression_calibration.html
   :align: center

   An overfitted normal head before and after σ-scaling, and the same network stopped
   early (:ref:`sphx_glr_auto_examples_plot_regression_calibration.py`).

The fits minimise the NLL, not a calibration error. A temperature without an intercept
cannot correct errors that are not symmetric around equal probabilities: on rare events
dividing the logits also divides the log-odds of the base rate, and in the gallery the
calibration error grows while the NLL improves (design 0029). Platt scaling, which
moves the base rate with its intercept, reaches a lower NLL and a far lower error than
the temperature there, yet not the error of the network before the fit. One factor
:math:`s` cannot fix a scale that is too small in some places and right in others, nor
errors more heavy-tailed than the head: in the gallery σ-scaling brings the wide
intervals close to their level but leaves the narrow ones too wide, and the network
stopped early stays far ahead on the NLL. Check the reliability diagram or the coverage
after a fit, never only the NLL. Fit on rows the network has not seen: on its training
rows the fitted maps stay overconfident. ``fit_calibration_`` raises ``ValueError`` when
no map minimises the NLL: when the logits predict no better than equal probabilities, or
the opposite of the targets; when they separate the held-out targets perfectly; when a
Platt element has only one class among its targets, or a class of vector scaling none;
and when the best factor :math:`s` lies at an end of its grid.

Costs and limits
----------------

* All metrics run eagerly and are not exported; they use the head's own ``cdf``,
  ``quantiles`` and ``sample``, with the accuracy the head's Notes state.
* The energy score costs :math:`O(m^2 d)` per row, the variogram score
  :math:`O(m d^2)`, both in float64 and in chunks of rows or samples.
* Right-censored targets have no PIT: :func:`~kleros.metrics.pit` raises for them and
  asks for the uncensored rows.
* The energy and variogram scores measure differences on the real line, so they raise
  for :class:`~kleros.layers.IndependentVonMises`, whose angles wrap around; score
  angles with the NLL, the PIT, coverage and the interval score.
* Without a mean the energy score is infinite, and its estimate does not converge: for
  :class:`~kleros.layers.IndependentLevy` its median over rows grows as
  :math:`(4c/\pi) \log m` with the number of samples :math:`m` (about 2.9 times the
  scale per factor of 10), and a few rows with extreme draws dominate its mean. Compare
  such models with the NLL, the PIT and coverage.
* Calibration is marginal: a model can be calibrated on average and miscalibrated for a
  subgroup. Compute the metrics on subsets of the inputs to see it.

References
----------

.. [1] Gneiting, T., Balabdaoui, F. and Raftery, A. E. (2007). Probabilistic
   forecasts, calibration and sharpness. *Journal of the Royal Statistical Society B*,
   69(2), 243--268. :doi:`10.1111/j.1467-9868.2007.00587.x`
.. [2] Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
   prediction, and estimation. *Journal of the American Statistical Association*,
   102(477), 359--378. :doi:`10.1198/016214506000001437`
.. [3] Czado, C., Gneiting, T. and Held, L. (2009). Predictive model assessment for
   count data. *Biometrics*, 65(4), 1254--1261.
   :doi:`10.1111/j.1541-0420.2009.01191.x`
.. [4] Gneiting, T., Stanberry, L. I., Grimit, E. P., Held, L. and Johnson, N. A.
   (2008). Assessing probabilistic forecasts of multivariate quantities. *TEST*, 17(2),
   211--235. :doi:`10.1007/s11749-008-0114-x`
.. [5] Scheuerer, M. and Hamill, T. M. (2015). Variogram-based proper scoring rules for
   probabilistic forecasts of multivariate quantities. *Monthly Weather Review*,
   143(4), 1321--1334. :doi:`10.1175/MWR-D-14-00269.1`
.. [6] Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of
   modern neural networks. *Proceedings of the 34th International Conference on
   Machine Learning*, 1321--1330. :arxiv:`1706.04599`
.. [7] Bröcker, J. and Smith, L. A. (2007). Increasing the reliability of reliability
   diagrams. *Weather and Forecasting*, 22(3), 651--661. :doi:`10.1175/WAF993.1`
.. [8] Platt, J. C. (1999). Probabilistic outputs for support vector machines and
   comparisons to regularized likelihood methods. *Advances in Large Margin
   Classifiers*, 61--74. MIT Press.
.. [9] Laves, M.-H., Ihler, S., Fast, J. F., Kahrs, L. A. and Ortmaier, T. (2020).
   Well-calibrated regression uncertainty in medical imaging with deep learning.
   *Proceedings of the Third Conference on Medical Imaging with Deep Learning*, PMLR
   121, 393--412.
