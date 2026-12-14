.. _links:

Constraints and links
=====================

A network outputs unconstrained numbers. Every distribution parameter has a **constraint**
that maps them to valid values: a scale must be positive, a probability lies in ``(0, 1)``.
In GLM terms the constraint is the inverse link function. The head applies it in
``forward``, so you never constrain anything by hand:

.. code-block:: python

    head = kleros.layers.IndependentNormal()
    head(torch.tensor([[0.0, -50.0]]))["scale"]   # 1e-6: softplus(-50) + min_positive, never <= 0

========================  ==================================  ==========================================
Constraint                Forward (raw to value)              Used for
========================  ==================================  ==========================================
``"real"``                identity                            locations, skewness
``"positive"``            ``softplus(x) + min_positive``      scales (role ``"scale"``)
``"positive_exp"``        ``exp(min(x, 80)) + min_positive``  unitless shape values: asymmetry, tail weight
``"logits_softmax"``      identity, then ``softmax``          mixture weights, classes
``"logits_sigmoid"``      identity, then ``sigmoid``          probabilities of binary events (logit link)
``"probit_logits"``       ``logit(Phi(x))``                   binary events (probit link)
``"cloglog_logits"``      ``logit(1 - exp(-e^x))``            binary events (complementary log-log link)
``"cauchit_logits"``      ``logit(1/2 + atan(x) / pi)``       binary events (cauchit link)
========================  ==================================  ==========================================

The last three return the logit of the probability, just like ``"logits_sigmoid"``, so
:class:`~kleros.layers.IndependentBernoulli` reads ``logits`` the same way whatever its
``link`` is, and rare events keep relative accuracy in ONNX.

Softplus or exp
---------------

Standardisation keeps scales near 1, where softplus is close to linear and its gradient is
well behaved. Shape values without a unit, such as the asymmetry of an asymmetric Laplace
distribution, can span orders of magnitude. With softplus the network would have to output
values up to hundreds linearly; with the log link of ``"positive_exp"`` it outputs their
logarithm. In a beta-regression experiment of the design document, the log link reached a
lower test NLL with a smaller gradient norm than softplus. The cap at 80 keeps ``exp`` finite
in float32.

Initial values
--------------

:meth:`~kleros.layers.DistributionHead.init_bias_` applies the inverse of each constraint,
so you pass values, not raw numbers. Logits also accept probabilities through their probs
alias (``logits`` becomes ``probs``):

.. code-block:: python

    head.init_bias_(proj, loc=0.0, scale=2.0)

Values must lie inside the constraint, for example ``scale > min_positive``; otherwise
``init_bias_`` raises ``ValueError`` and says which value is out of range.
