.. _standardisation:

Standardisation
===============

Networks train best when their outputs are of order one. Targets in original units can be
anything: prices around 250000, concentrations around 1e-6. A head therefore predicts in
:term:`standardised units` and converts to :term:`original units` itself. You never
standardise ``y`` by hand: every head method takes and returns original units.

Each head with a ``location`` or ``scale`` distribution parameter owns float32 buffers of
shape ``event_shape``. The roles decide which:

======================================  ===================================  =================================
Kind                                    Buffers                              ``estimate_target_stats_(y)`` sets
======================================  ===================================  =================================
affine (a ``location`` role)            ``target_loc``, ``target_scale``     mean and standard deviation
scale-only (a ``scale`` role only)      ``target_scale``                     mean of ``y``
none (no role, e.g. Bernoulli)          none                                 raises ``TypeError``
======================================  ===================================  =================================

Scale-only heads model positive targets and counts, whose support a shift would leave. They
use the mean, which is defined for data with zeros and for constant data. Set the statistics
from training data:

.. code-block:: python

    head = kleros.layers.IndependentNormal(event_shape=3).estimate_target_stats_(y_train, mask=mask)

:meth:`~kleros.layers.DistributionHead.estimate_target_stats_` computes the population mean and
standard deviation per element in float64, ignoring masked entries and NaNs. Heads with their
own target transform apply it first: the log-normal head computes the statistics of
``log y``. You can also pass ``target_loc=`` and ``target_scale=`` to the constructor.

When a few targets are extreme, as with heavy tails or a skewed family whose targets span
orders of magnitude, they set the standard deviation, and the bulk of the data sits at a
tiny scale in standardised units, where training stalls. ``robust=True`` uses the median and
the interquartile range divided by 1.349 (the standard deviation of normal data) instead:

.. code-block:: python

    head = kleros.layers.IndependentJohnsonSU(event_shape=1)
    head.estimate_target_stats_(y_train, robust=True)

On the Johnson SU teacher of :ref:`evaluation`, whose tail weight reaches 0.14, it removes
90 % of the excess NLL in 25 to 50 steps instead of never, and leaves 0.04 to 0.07 nats
instead of 8 to 26; for the normal, Student's t and log-normal heads it changes little.
Scale-only heads take no ``robust=``: they only divide, and the mean keeps their
standardised mean at 1. :class:`~kleros.layers.IndependentLevy`, whose mean does not exist,
uses the harmonic mean, its maximum-likelihood scale (:ref:`heads-levy`), and
:class:`~kleros.layers.IndependentLogLogistic` and :class:`~kleros.layers.IndependentDagum`,
whose mean may not exist, the geometric mean, which always does
(:ref:`heads-loglogistic`).
:class:`~kleros.layers.IndependentStable` always uses the median and half the interquartile
range, with or without ``robust=True``, because its mean and variance need not exist
(:ref:`heads-stable`). :class:`~kleros.layers.IndependentHistogram` has no
standardisation: there ``robust=True`` sets ``bounds="auto"`` at the 0.5 % and 99.5 %
quantiles of the targets instead of their range (:ref:`heads-histogram`).

When rows carry their own scale, such as an exposure or the history of a series, pass
them to ``forward`` instead: see :ref:`per-row-stats`.

.. _standardisation-skipped:

Without statistics
------------------

A head that gets neither ``estimate_target_stats_`` nor statistics in the constructor
uses ``target_loc = 0`` and ``target_scale = 1``: standardised and original units are
the same, and the network has to produce the targets' scale itself. That is right when
the targets are already of order one, and for latent variables, whose prior fixes the
scale (see :ref:`latent`). Otherwise:

* **large targets** (prices around 250000): the last layer must output values of that
  order, so the first steps have huge losses and gradients and training is slow;
* **tiny targets** (concentrations around 1e-8): the scale floor ``min_positive``, which
  is relative to ``target_scale``, becomes an absolute 1e-6, wider than the targets
  themselves. The fit stays too wide and nothing reports an error.

:class:`~kleros.losses.NLLLoss` therefore checks the scale once, on its first call with
``validate=True`` (the default). It standardises the observed targets of that batch with
the head's statistics and warns when an element has a spread outside :math:`[10^{-3},
10^{3}]` or an affine head's mean beyond :math:`10^{3}`. The check also catches
statistics estimated in other units than the training targets::

    UserWarning: NLLLoss: the targets of IndependentNormal(event_shape=1) (element 0)
    have a mean of 2.01e+06 and a standard deviation of 2.82e+05 in standardised units,
    expected about 0 and 1, with target_loc=0, target_scale=1, so the network must
    output large values and training is slow. Call head.estimate_target_stats_(y_train)
    before training, or pass target_loc and target_scale to the constructor.
    NLLLoss(validate=False) skips this check

Reading tensor values on the host syncs the device, which training code otherwise never
does (:ref:`training` explains why). This check is a deliberate exception: it runs once
per loss, costs one sync, is skipped inside :func:`torch.compile`, and never reaches an
exported graph. ``validate=False`` turns it off with the support check.

Estimate the statistics **before** training. They are buffers that the network's weights
are learned against, saved in the ``state_dict`` and fixed in exported graphs: changing
them after training changes every prediction.

How each role is transformed
----------------------------

======================  ====================================
Role                    Original units
======================  ====================================
``"location"``          ``target_loc + target_scale * v``
``"scale"``             ``target_scale * v``
none (unitless)         ``v``, unchanged
======================  ====================================

A head with both roles also has the buffer ``calibration_scale`` (1 after construction),
which multiplies ``target_scale`` for the ``"scale"`` role only; ``fit_calibration_`` sets
it on held-out rows (:ref:`calibration-after-training`).

The NLL in original units equals the standardised NLL plus ``sum(log target_scale)`` over
observed elements, plus the log-Jacobian of the head's own transform (``sum(log y)`` for the
log-normal head). Gradients are the same up to rounding.

Limits
------

Float32 resolves ``|target_loc| * 2**-24`` in original units, 0.0156 at 250000. When
``|target_loc| / target_scale > 1e4``, use float64 inputs, or export with
``include_params=True`` and post-process the distribution parameters in float64.

Do not call ``model.half()``: fp16 overflows above 65504 and bf16 keeps about three
significant digits, so heads refuse half-precision buffers. Use :class:`torch.autocast`;
heads switch it off for their own computations and return float32.
