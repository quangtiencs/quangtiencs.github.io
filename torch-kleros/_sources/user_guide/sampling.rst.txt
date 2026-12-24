.. _sampling:

Sampling and bound distributions
================================

Sampling is split into a random step and a deterministic step, so that exported graphs stay
deterministic:

============================================  ================  ============================
Step                                          Random?           Gradient w.r.t. params
============================================  ================  ============================
``base_noise(params, sample_shape)``          yes               none
``transform_noise(params, noise)``            no                yes; ONNX-safe
``sample(params, sample_shape)``              yes               no
``rsample(params, sample_shape)``             yes               yes, reparameterisable heads
============================================  ================  ============================

Noise has shape ``[*sample_shape, B..., *event_shape]``; multi-part noise is a dict of such
tensors. Pass ``generator=`` for reproducible draws:

.. code-block:: python

    g = torch.Generator().manual_seed(0)
    samples = head.sample(params, (100,), generator=g)  # [100, B, *event_shape]

``rsample`` makes losses that need differentiable samples work, such as an estimate of
the CRPS for a head without a closed form (:ref:`training-crps`).
Heads whose samples are not differentiable in their distribution parameters raise
``NotImplementedError``. The Tweedie head has no ``base_noise`` or ``transform_noise``
either: it has no quantiles to turn noise into draws, so ``sample`` draws directly and an
exported graph serves no samples (:ref:`heads-tweedie`).

===============================================================  ================================================================================  ==============
Head                                                             Noise                                                                             ``rsample``
===============================================================  ================================================================================  ==============
:class:`~kleros.layers.IndependentNormal`                        standard normal                                                                   yes
:class:`~kleros.layers.IndependentLaplace`                       standard Laplace                                                                  yes
:class:`~kleros.layers.IndependentLogNormal`                     standard normal, then ``exp``                                                     yes
:class:`~kleros.layers.IndependentStudentT`                      standard Student's t                                                              yes
:class:`~kleros.layers.IndependentMixtureNormal`                 ``{"eps": normal, "u": uniform}``                                                 no
:class:`~kleros.layers.IndependentLogistic`                      standard logistic                                                                 yes
:class:`~kleros.layers.IndependentGumbel`                        standard Gumbel                                                                   yes
:class:`~kleros.layers.IndependentCauchy`                        standard Cauchy                                                                   yes
:class:`~kleros.layers.IndependentAsymmetricLaplace`             ``{"neg": Exp(1), "pos": Exp(1)}``                                                yes
:class:`~kleros.layers.IndependentJohnsonSU`                     standard normal, then ``sinh``                                                    yes
:class:`~kleros.layers.IndependentSplineQuantile`                ``U(0, 1)``, then the quantile function                                           yes
:class:`~kleros.layers.IndependentHistogram`                     ``U(0, 1)``, then the quantile function                                           no
:class:`~kleros.layers.IndependentBernoulli`                     ``U(0, 1)``                                                                       no
:class:`~kleros.layers.IndependentWeibull`                       standard exponential ``E``, then ``scale * E**(1 / k)``                           yes
:class:`~kleros.layers.IndependentLogLogistic`                   standard logistic ``L``, then ``scale * exp(L / concentration)``                  yes
:class:`~kleros.layers.IndependentDagum`                         ``log U``, ``U ~ U(0, 1)``, then the quantile at that level                       yes
:class:`~kleros.layers.IndependentLevy`                          standard normal ``Z``, then ``scale / Z**2``                                      yes
:class:`~kleros.layers.IndependentStable`                        standard S0 stable of the head's ``alpha``, ``beta`` (Chambers–Mallows–Stuck)     yes
:class:`~kleros.layers.IndependentGamma`                         ``U(0, 1)`` for ``transform_noise``; ``sample`` and ``rsample`` draw directly     yes (implicit)
:class:`~kleros.layers.IndependentBeta`                          ``U(0, 1)`` for ``transform_noise``; ``sample`` and ``rsample`` draw directly     yes (implicit)
:class:`~kleros.layers.IndependentKumaraswamy`                   ``log U``, ``U ~ U(0, 1)``, as ``log(1 - q)`` of the quantile                     yes
:class:`~kleros.layers.IndependentPoisson`                       ``U(0, 1)`` for ``transform_noise``; ``sample`` uses ``torch.poisson``            no
:class:`~kleros.layers.IndependentNegativeBinomial`              ``U(0, 1)`` for ``transform_noise``; ``sample`` draws gamma, then Poisson         no
:class:`~kleros.layers.IndependentCategorical`                   ``U(0, 1)``, through the cumulative probabilities                                 no
:class:`~kleros.layers.IndependentTruncatedNormal`               ``U(0, 1)``, inverse cdf; ``sample`` and ``rsample`` use ``torch.special.ndtri``  yes
:class:`~kleros.layers.IndependentCensoredNormal`                standard normal, then ``clip``                                                    yes
:class:`~kleros.layers.IndependentMixtureLaplace`                ``{"eps": Laplace, "u": uniform}``                                                no
:class:`~kleros.layers.IndependentMixtureLogistic`               ``{"eps": logistic, "u": uniform}``                                               no
:class:`~kleros.layers.IndependentMixtureLogNormal`              ``{"eps": normal, "u": uniform}``, then ``exp``                                   no
:class:`~kleros.layers.IndependentMixtureStudentT`               ``{"eps": Student's t, "u": uniform}``                                            no
:class:`~kleros.layers.IndependentHurdleLogNormal`               ``U(0, 1)`` for ``transform_noise``; ``sample`` draws gate and base               no
:class:`~kleros.layers.IndependentHurdleGamma`                   ``U(0, 1)`` for ``transform_noise``; ``sample`` draws gate and base               no
:class:`~kleros.layers.IndependentTweedie`                       none: ``sample`` draws the Poisson count and the gamma total                      no
:class:`~kleros.layers.IndependentZeroInflatedPoisson`           ``U(0, 1)`` for ``transform_noise``; ``sample`` draws gate and base               no
:class:`~kleros.layers.IndependentZeroInflatedNegativeBinomial`  ``U(0, 1)`` for ``transform_noise``; ``sample`` draws gate and base               no
:class:`~kleros.layers.MultivariateNormalTriL`                   standard normal ``(E,)``; ``loc + L @ eps``                                       yes
:class:`~kleros.layers.MultivariateNormalLowRank`                two parts, ``factor`` ``(R,)`` and ``diag`` ``(E,)``; ``loc + W e1 + d * e2``     yes
:class:`~kleros.layers.MixtureMultivariateNormalDiag`            two parts, ``u`` ``()`` per vector and ``eps`` ``(E,)``                           no
:class:`~kleros.layers.EnsembleAverageDistribution`              ``member`` ``U(0, 1)`` picks a member per element, then that member's noise       no
:class:`~kleros.layers.Dirichlet`                                ``U(0, 1)`` of shape ``(E - 1,)``; stick-breaking beta quantiles                  yes (implicit)
:class:`~kleros.layers.IndependentVonMises`                      ``U(0, 1)``; inverse cdf. ``sample``: torch's rejection sampler                   no
===============================================================  ================================================================================  ==============

Samples always lie in the support, also in float32. A draw of the exact distribution can
lie beyond the largest float, or nearer to a bound than the smallest one: a beta draw
within :math:`3 \cdot 10^{-8}` of 1 rounds to 1 in float32, and a gamma draw at a concentration of
0.001 often rounds to 0. Every sample, from ``sample``, ``rsample`` and
``transform_noise``, is therefore rounded to the nearest float inside the support: into
``[tiny, 1 - eps / 2]`` on :math:`(0, 1)`, into ``[tiny, max]`` on :math:`(0, \infty)`,
and to ``±max`` on the real line, with ``tiny``, ``eps`` and ``max`` those of
:class:`torch.finfo`. So ``log_prob`` of a sample is finite, which a Monte Carlo ELBO
or an importance weight needs. The rounding moves a value by at most one float and leaves
``rsample`` gradients unchanged elsewhere.

Bound distributions
-------------------

``head.bind(params)`` pairs a head with its distribution parameters, so the methods need no
``params`` argument; ``mean`` and ``stddev`` become properties:

.. code-block:: python

    d = head.bind(model(x))
    d.quantile(0.9)
    d.mean

It is a plain Python object. Inside compiled or exported code, call the head methods
directly. ``head.to_torch(params)`` builds the equivalent :mod:`torch.distributions` object
for research.
