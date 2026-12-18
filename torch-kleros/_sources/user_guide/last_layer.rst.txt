.. _last-layer:

Variational last layers
=======================

A :ref:`Bayesian layer <bayesian>` gives epistemic uncertainty by sampling its weights:
predictions of several forward passes disagree where the data does not constrain the
weights. A **last-layer head** keeps a posterior over the weights of the last layer
only, and integrates over it in closed form. One forward pass returns the predictive
distribution, training needs no weight samples, and an exported graph serves the
epistemic uncertainty deterministically.

.. code-block:: python

    head = kleros.layers.VariationalRegressionNormal(in_features=64, event_shape=1)
    head.estimate_target_stats_(y_train)
    body = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
    model = nn.Sequential(body, head)

    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    loss = loss_fn(model(x), y)                   # deterministic: no weight samples

    params = model(x_new)                         # loc, noise_scale, epistemic_scale
    head.quantiles(params, (0.05, 0.95))          # the predictive interval
    head.epistemic_stddev(params)                 # grows away from the training data

The heads replace both the projection and the head: their input is the features of the
layer below (``in_features``), and they own the last linear layer.

When to use them
----------------

Use a last-layer head when the uncertainty about the model matters at prediction time
and must be cheap or exported: out-of-distribution flags, active learning, decisions
that abstain. Compared with :class:`~kleros.layers.BayesianLinear`, it costs one pass
instead of one per weight sample and has no sampling noise. Compared with a plain head,
it adds a quadratic cost in the number of features and the KL term of
:class:`~kleros.losses.ELBOLoss`.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Head
     - Use for
   * - :class:`~kleros.layers.VariationalRegressionNormal`
     - regression; noise and epistemic scales served
   * - :class:`~kleros.layers.VariationalRegressionStudentT`
     - regression with few samples: the noise level is uncertain too
   * - :class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical`
     - classification, logits with a posterior
   * - :class:`~kleros.layers.VariationalGenerativeClassificationCategorical`
     - classification by class-conditional Gaussians, exact predictive and a fitted
       feature density

The model
---------

In standardised units, with features :math:`\phi` and :math:`\tilde\phi = (\phi, 1)`, a
weight row has the prior :math:`N(0, D_s^2)`, :math:`D_s = \operatorname{diag}(s)`, with
``prior_scale`` for the weights and ``bias_prior_scale`` for the bias, and the posterior

.. math::

    q(w) = N(m, D_s \tilde L \tilde L^\top D_s),

where :math:`\tilde L` is lower triangular (``covariance="dense"``) or diagonal. It is
unit-free: :math:`\tilde L = I` is the prior. The KL divergence is then a sum of
non-negative terms, :math:`\tfrac12 [\sum_i \varphi(\tilde d_i^2) + \sum_{i>k} \tilde
L_{ik}^2 + \|m \oslash s\|^2]` with :math:`\varphi(r) = r - 1 - \log r`, accurate in
float32 near the prior, and the epistemic variance of an output is the sum of squares
:math:`\|\tilde L^\top (s \odot \tilde\phi)\|^2`.

For regression, the expected log likelihood under the posterior is exact,

.. math::

    E_q \log N(y \mid w^\top\tilde\phi, \sigma^2) = \log N(y \mid \mu, \sigma^2)
    - \tfrac12 e^2 / \sigma^2,

so ``train_nll`` is a deterministic bound, and the predictive distribution is
:math:`N(\mu, \sqrt{\sigma^2 + e^2})`. With several outputs, ``shared_covariance=True``
shares :math:`\tilde L` and learns one scale per output, at :math:`E` times less cost.
It is as accurate as one covariance per output when the outputs have equal noise levels;
otherwise their exact posterior covariances differ by more than a scale, and the shared
one approximates them. At the optimum of the bound, the posterior is the exact Bayesian
linear regression posterior of the features (with a shared covariance, for equal noise
levels), which the tests check.

:class:`~kleros.layers.VariationalRegressionStudentT` adds a Gamma posterior over the
noise precision. Its shape has a closed-form optimum, :math:`a_0 + n / (2 w)` for
``num_train`` :math:`n` and ``kl_weight`` :math:`w`, so the predictive is a Student-t
with :math:`2 a_0 + n/w` degrees of freedom: wide tails with few samples, a normal one
with many. It is not a model for heavy-tailed noise; use
:class:`~kleros.layers.IndependentStudentT` for that.

For classification,
:class:`~kleros.layers.VariationalDiscriminativeClassificationCategorical` shares one
covariance among the logits, trains with the Jensen bound :math:`-\bar z_y +
\operatorname{logsumexp}(\bar z) + \tfrac12 v`, and serves the mean-field probabilities
[2]_ :math:`\operatorname{softmax}(\bar z/\sqrt{1 + \lambda_K v})`, :math:`\lambda_K =
\tfrac{\pi}{8}\tfrac{K}{K - 1}`, the probit approximation for two classes.
:class:`~kleros.layers.VariationalGenerativeClassificationCategorical` models
:math:`\phi \mid y = k \sim N(\mu_k, \Sigma)` with a posterior over the means, and its
probabilities are exact under the posterior.

Choosing ``prior_scale``
------------------------

``prior_scale=None`` means :math:`1/\sqrt{D}`, which assumes features of order 1 per
dimension, so that the prior spread of the output is about one target spread. Features
of another scale need their own: random Fourier features
:math:`\sqrt{2/R}\,a\cos(\cdot)` need :math:`1/a`, as a Gaussian process of amplitude 1,
so a head on :class:`~kleros.layers.RandomFourierFeatures` takes ``prior_scale=1.0``
(:ref:`random-features`). On the regression example of [1]_ with such features, the
default underfits (test NLL 0.46) and ``prior_scale=1`` fits best (−1.41), with an
epistemic spread that grows in a gap of the data. The first call of the loss warns when
the prior spread on the batch is outside :math:`[0.1, 10]` and suggests a value.

.. _last-layer-fit:

Fitting the posterior for fixed features
----------------------------------------

For fixed features and a fixed noise level, the bound of
:class:`~kleros.losses.ELBOLoss` is a quadratic in the posterior mean of
:class:`~kleros.layers.VariationalRegressionNormal` and a convex function of its
covariance, so its optimum is known: the posterior of Bayesian linear regression [4]_,
with the prior scaled by ``kl_weight``. Gradient descent approaches it slowly, the
covariance most of all.
:meth:`~kleros.layers.VariationalRegressionNormal.fit_posterior_` computes it from the
features in one pass over the data:

.. code-block:: python

    model.eval()
    with torch.no_grad():
        head.fit_posterior_((backbone(x), y) for x, y in train_loader)

It writes the existing posterior parameters (``weight_loc``, ``bias_loc``,
``scale_tril_raw``, ``cov_log_scale``) and nothing else: no parameter is added, the
``state_dict`` and the exported graph keep their layout. It is one natural-gradient step
of size 1 [5]_.

* **After training**, on the training features: optional, and cheap (0.03 to 0.16 s
  for 4000 rows). In design 0016 it lowered the test NLL in 39 of 40 runs, by medians
  of 0.003 to 0.06 nats per task, most after short training. Fit again whenever the
  layers below change.
* **In place of training the head**, when the features are fixed: a
  :class:`~kleros.layers.RandomFourierFeatures` layer with a set lengthscale, or a
  frozen backbone. On 256 random features of 4000 rows it took 0.04 s, and Adam had
  not reached it after 16 000 steps (58 s, test NLL 0.360 against 0.337). Pass
  ``fit_noise=True`` to set the noise level too, by alternating with the posterior
  (EM).
* **Not during training**: refitting every epoch was worse than Adam alone after 500
  steps.

``fit_noise`` is off by default because a backbone trained with the head fits its
training features, and the noise refitted on them came out below its true value (0.289
against 0.30 in design 0016). ``num_train`` and ``kl_weight`` are those of the loss;
``num_train=None`` takes the rows of the batches. Masks work as in the loss. Targets are
standardised with the head's statistics: per-row statistics passed to ``forward`` and
per-sample weights are not supported. The statistics are float64 on the CPU, even for a
head on MPS, which has no float64: in float32 the solve failed for nearly collinear
features. They hold :math:`E\,n^2` floats, with :math:`n` the number of features plus
one, and the solve costs :math:`O(E\,n^3)`. The sparse GP heads have their own
(:ref:`sparse-gp-fit`).

The other heads fit the same way, with the same call (design 0020):

* :meth:`~kleros.layers.VariationalRegressionStudentT.fit_posterior_` uses the head's
  own ``num_train`` and ``kl_weight``. Its weights are fitted as above; with
  ``fit_noise=True`` the noise alternates with them in closed form, the Gamma prior of
  the noise precision counting as :math:`2 a_0` rows (variational EM [6]_).
* :meth:`~kleros.layers.VariationalDiscriminativeClassificationCategorical.fit_posterior_`
  has no closed form for its means, but its bound is convex in them and its
  covariance is closed form, :math:`C^{-1} = I + G / (\beta E K)` with :math:`G` the
  sum of :math:`u u^\top` over the features of the head. The means are found by
  majorize-minimize steps: Böhning's bound on the curvature of the cross-entropy [7]_
  turns each step into a quadratic with a fixed matrix, so the bound never rises, and
  SQUAREM extrapolation [8]_ cuts the steps to 15 to 40. The features of the batches are
  kept for the call, :math:`N n` floats (2.5 MB for 10 000 rows of 64 float32
  features). It warns if ``max_iter=1000`` steps do not converge.

In design 0020, after joint training, the classification fit lowered the test NLL in 36
of 40 runs (spirals and MNIST, both classification heads), by up to 0.05 nats; on fixed
features it reached a lower bound than Adam after 16 000 steps in every run, in 0.01 to
0.1 s against 20 to 72 s, with a test NLL within 0.025 nats of Adam's. The generative
head has no fit: its conditional bound has no tractable optimum, and refitting its
class Gaussians to the features' likelihood made it overconfident (design 0020, D5).

.. _last-layer-density:

Out-of-distribution scores
--------------------------

.. figure:: ../auto_examples/images/sphx_glr_plot_variational_classification_001.png
   :target: ../auto_examples/plot_variational_classification.html
   :align: center

Each classification head has scores that rank out-of-distribution inputs below the data,
where the maximum probability of a plain softmax fails (in
:ref:`sphx_glr_auto_examples_plot_variational_classification.py`, it is exactly 1 on
most of the data and on every point outside it, no better than chance):

* the discriminative head's ``epistemic_stddev``, the distance from one ellipsoid around
  the training features. It needs enough features: with 16 features it missed points
  between the classes, and the export warns below 64.
* the generative head's ``feature_log_density``, a mixture with one Gaussian per class,
  fitted after training by maximum likelihood, as deep deterministic uncertainty [3]_:

  .. code-block:: python

      with torch.no_grad():
          head.estimate_feature_density_((backbone(x), y) for x, y in train_loader)
      kleros.serving.export_onnx(
          model, x[:2], "clf.onnx", summaries=("probs", "feature_log_density")
      )

  On MNIST against FashionMNIST its AUROC is 0.97–0.98, the best score measured in
  design 0002. The density is fitted after training because conditional training does
  not fit it: the trained ``logsumexp`` of the logits ranked FashionMNIST above MNIST
  (AUROC 0.31). Fit it again whenever the layers below change. Without it, ``probs`` and
  ``mode`` work as usual.

Regression
----------

.. figure:: ../auto_examples/images/sphx_glr_plot_variational_last_layer_001.png
   :target: ../auto_examples/plot_variational_last_layer.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_variational_last_layer.py`, the variational head
and a :class:`~kleros.layers.BayesianLinear` last layer agree with a plain head near the
data and widen beyond it, where the plain head stays narrow and confidently wrong; the
variational head does it in one pass.

Costs and limits
----------------

* A dense covariance has :math:`D(D + 1)/2` weights, :math:`O(D^2)` work per sample, and
  one matmul against the factors side by side, so no :math:`B \times D \times D` tensor
  is formed. With ``shared_covariance=False`` each output has its own: :math:`E\,D^2/2`
  weights, two billion for :math:`D = 2048` and :math:`E = 1000`. Use the shared or the
  diagonal covariance for wide outputs.
* The generative head computes :math:`\phi - m_k` for every class, :math:`B K D` floats,
  and its fitted density stores :math:`K D^2`.
* Every last-layer method measures how far the features are from the training features.
  Where the features interpolate linearly, in a gap between clusters of data, the
  epistemic spread grows little; distance-aware features fix this:
  :ref:`spectral layers <spectral>` in the backbone, and
  :ref:`random Fourier features <random-features>` between it and the head.
* The discriminative probabilities are an approximation: mean KL to Monte Carlo of 3e-4
  to 3e-3 for up to 10 classes, up to 0.1 for 100 classes with logit variances above 1,
  where the export warns. Its served draws (``noise_input=True``) are exact.
* One covariance shared by the classes gives every class the same epistemic width, so
  rare classes look more certain than they are; the first loss call warns when a batch
  is very imbalanced. The generative head has one covariance per class.
* :class:`~kleros.losses.NLLLoss` refuses these heads: without the KL divergence their
  covariance collapses. :func:`kleros.infer.mc_predict` refuses a model whose only
  Bayesian modules are last-layer heads, because every pass agrees.

References
----------

.. [1] J. Harrison, J. Willes and J. Snoek, "Variational Bayesian last layers", ICLR
   2024. :arxiv:`2404.11599`
.. [2] Z. Lu, E. Ie and F. Sha, "Mean-field approximation to Gaussian-softmax integral
   with application to uncertainty estimation", 2020. :arxiv:`2006.07584`
.. [3] J. Mukhoti, A. Kirsch, J. van Amersfoort, P. H. S. Torr and Y. Gal, "Deep
   deterministic uncertainty: a new simple baseline", CVPR 2023. :arxiv:`2102.11582`
.. [4] C. E. Rasmussen and C. K. I. Williams, "Gaussian Processes for Machine
   Learning", MIT Press, 2006, §2.1.1. :doi:`10.7551/mitpress/3206.001.0001`
.. [5] H. Salimbeni, S. Eleftheriadis and J. Hensman, "Natural gradients in practice:
   non-conjugate variational inference in Gaussian process models", AISTATS 2018.
   :arxiv:`1803.09151`
.. [6] C. M. Bishop, "Pattern Recognition and Machine Learning", Springer, 2006, §10.1.
.. [7] D. Böhning, "Multinomial logistic regression algorithm", Annals of the Institute
   of Statistical Mathematics 44, 1992. :doi:`10.1007/BF00048682`
.. [8] R. Varadhan and C. Roland, "Simple and globally convergent methods for
   accelerating the convergence of any EM algorithm", Scandinavian Journal of
   Statistics 35, 2008. :doi:`10.1111/j.1467-9469.2007.00585.x`
