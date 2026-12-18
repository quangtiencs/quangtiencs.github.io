.. _bayesian:

Bayesian layers
===============

A distribution head models the noise of the data, the **aleatoric** uncertainty, which
more data does not remove. It says nothing about the uncertainty of the network's own
weights, the **epistemic** uncertainty, which is large where training data is scarce and
shrinks as data grows. Bayesian layers model it: each weight has a posterior distribution
instead of one value, and predictions averaged over weight samples disagree where the data
does not pin the weights down.

.. code-block:: python

    head = kleros.layers.IndependentNormal(event_shape=1).estimate_target_stats_(y_train)
    proj = kleros.layers.BayesianLinear(in_features=64, out_features=head.input_size)
    model = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), proj, head)

    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    loss = loss_fn(model(x), y)                  # training: sampled weights

    model.eval()
    params = kleros.infer.mc_predict(model, x_new, num_samples=100)   # [100, B, 1] each
    draws = head.sample(params, (10,))           # the predictive distribution
    epistemic = params["loc"].std(0)             # the spread across weight samples

When to use them
----------------

Use a Bayesian layer when the decisions depend on knowing where the model has not seen
enough data: inputs outside the training range, rare regions of the input space, active
learning or exploration, or a flag for predictions to review. When only the noise of the
target matters, a head alone is enough and cheaper.

The cheapest form, and often the most useful, is a **Bayesian last layer**: make only the
projection that feeds the head Bayesian. It costs almost nothing, keeps the fit of the
deterministic network near the data, and its weight samples disagree away from the data.
Making every layer Bayesian multiplies the number of variational parameters; with little
data the prior then dominates and the fit becomes too wide everywhere (see Limits).

The layers
----------

=========================================  =======================================================
Layer                                      Replaces
=========================================  =======================================================
:class:`~kleros.layers.BayesianLinear`     :class:`torch.nn.Linear`
:class:`~kleros.layers.BayesianConv1d`     :class:`torch.nn.Conv1d`
:class:`~kleros.layers.BayesianConv2d`     :class:`torch.nn.Conv2d`
:class:`~kleros.layers.BayesianEmbedding`  :class:`torch.nn.Embedding`
=========================================  =======================================================

Each layer keeps a mean-field Gaussian posterior :math:`q(w) = \mathcal{N}(\mu, \sigma^2)`
per weight, with :math:`\sigma = \operatorname{softplus}(\rho) + 10^{-6}\sigma_p`, and a
fixed prior :math:`\mathcal{N}(0, \sigma_p^2)`. The default
:math:`\sigma_p = 1/\sqrt{\text{fan-in}}` is the scale of a standard initialisation, so the
prior favours pre-activations of order one. The posterior starts at the usual
initialisation of the plain layer, with :math:`\sigma = 0.1\,\sigma_p`, close to a
deterministic network, which keeps early training stable.

In training the layer samples with the **local reparameterisation trick** [1]_: instead of
drawing weights, it draws each pre-activation from its Gaussian, with mean
:math:`\sum_i \mu_{ij} x_i + \mu_{b,j}` and variance
:math:`\sum_i \sigma_{ij}^2 x_i^2 + \sigma_{b,j}^2`. This costs about two matrix products,
draws independent noise for every sample of the batch, and gives lower-variance gradients
than sampled weights. In a convolution the outputs at different positions of one sample
share weights; drawing them independently keeps the distribution of each output but not
their joint distribution, so there the loss is not an unbiased estimate of the ELBO. The variance is computed in at least float32, also under
:class:`torch.autocast`, because ``x**2`` overflows float16.

Training: the ELBO
------------------

:class:`~kleros.losses.ELBOLoss` minimises the negative evidence lower bound per training
sample,

.. math::

    L = \frac{1}{B} \sum_{n} -\log p(y_n \mid x_n, w) + \beta\,
        \frac{\mathrm{KL}(q(w) \,\|\, p(w))}{N},

with :math:`w` drawn by the layers, :math:`N` = ``num_train`` and :math:`\beta` =
``kl_weight``. The divergence is closed form and centred,
:math:`\tfrac12 \sum (\phi(\sigma^2/\sigma_p^2) + \mu^2/\sigma_p^2)` with
:math:`\phi(r) = r - 1 - \log r \ge 0`, so it is exact, also in float32, when the posterior
is close to the prior. A ``kl_weight`` that rises from 0 to 1 over the first epochs (KL
warm-up) lets the network fit the data before the prior pulls the posterior in.

Prediction
----------

``model.eval()`` makes every Bayesian layer use its posterior mean: the model is
deterministic, and :func:`~kleros.serving.export_onnx` and
:func:`~kleros.serving.export_pt2` export it as a plain network, also when called inside
:func:`kleros.infer.mc_sample`. To sample weights at prediction time, use
:func:`kleros.infer.mc_sample` as a context, or :func:`kleros.infer.mc_predict`, which
runs the model several times and stacks the distribution parameters on a new leading dim.
The head's methods then work on the stacked parameters: ``head.sample(params, (k,))``
draws from the predictive distribution, and the spread of ``params["loc"]`` across the
leading dim is the epistemic uncertainty.

.. figure:: ../auto_examples/images/sphx_glr_plot_bayesian_regression_001.png
   :target: ../auto_examples/plot_bayesian_regression.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_bayesian_regression.py`, a plain head's interval is
whatever its ``scale`` extrapolates to: many times too wide in a gap of the data and
narrower than the noise beyond it. With a Bayesian last layer, the epistemic spread of
``loc`` is small near the data and grows in the gap and beyond it.

Limits
------

* A mean-field posterior understates the uncertainty between clusters of data [2]_: read
  the epistemic spread as a lower bound, larger where the data is far than where it is
  between.
* With few data and many Bayesian weights, the KL term dominates and the posterior stays
  near the prior: the fit is too wide everywhere. The gallery example keeps its other
  layers plain for that reason: with every layer Bayesian (4 400 weights, 400 points),
  the interval was far wider than the noise even near the data. Prefer a Bayesian last
  layer, fewer units, or KL warm-up.
* Sampling at prediction time costs one forward pass per weight sample; exported graphs
  contain only the posterior mean.
* Randomness uses the torch global generator; fix it with :func:`torch.manual_seed`.

References
----------

.. [1] D. P. Kingma, T. Salimans and M. Welling, "Variational dropout and the local
   reparameterization trick", NeurIPS 2015. :arxiv:`1506.02557`
.. [2] A. Y. K. Foong, Y. Li, J. M. Hernández-Lobato and R. E. Turner, "'In-between'
   uncertainty in Bayesian neural networks", 2019. :arxiv:`1906.11537`
