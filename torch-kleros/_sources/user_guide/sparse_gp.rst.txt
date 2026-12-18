.. _sparse-gp:

Sparse GP last layers and OOD scores
====================================

A model is often asked about inputs unlike its training data: a new kind of customer,
a sensor reading outside its range, an image from another camera. Its prediction there
is a guess. A **sparse GP last layer** replaces the last layer of the network by a
Gaussian process on the features. Its uncertainty grows with the distance from the
training features in every direction, and it serves an **OOD score** next to the
prediction, from one deterministic forward pass that exports to ONNX. Data scientists
can reuse the score downstream: to filter inputs, to defer them to a human, or to
monitor drift.

.. code-block:: python

    backbone = nn.Sequential(
        kleros.layers.SpectralLinear(in_features=8, out_features=128, coeff=0.95),
        *[Block(128) for _ in range(4)],          # x + relu(SpectralLinear(x))
    )
    head = kleros.layers.SparseGPRegressionNormal(in_features=128, event_shape=1)
    head.estimate_target_stats_(y_train)
    with torch.no_grad():
        head.init_inducing_(backbone(x_train[:5000]))
    model = nn.Sequential(backbone, head)

    loss_fn = kleros.losses.ELBOLoss(head, model, num_train=len(y_train))
    loss = loss_fn(model(x), y)

    params = model.eval()(x_new)
    head.quantiles(params, (0.05, 0.95))          # the predictive interval
    head.ood_score(params)                        # 0 on the data, 1 far from it

When to use them
----------------

Use a sparse GP head when inputs may fall outside the training data and the model must
say so, from a single forward pass. It is the method of DUE [1]_: a residual backbone of
:ref:`spectral layers <spectral>`, which keeps distances between inputs in the features,
and a GP last layer, which turns the distance to the training features into
uncertainty.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Head
     - Use for
   * - :class:`~kleros.layers.SparseGPRegressionNormal`
     - regression with an OOD score; noise and epistemic scales served
   * - :class:`~kleros.layers.SparseGPClassificationCategorical`
     - classification with the predictive entropy and a fitted feature density

Compared with :class:`~kleros.layers.VariationalRegressionNormal`, whose epistemic term
is the distance from one ellipsoid around all the training features, the GP measures
the distance to the nearest training features, so inputs between clusters of data score
higher too. It costs :math:`O(MD + M^2)` per sample instead of :math:`O(D^2)`.
:ref:`Random Fourier features <random-features>` under a variational head are a third
option: they also widen between clusters and need no inducing points, but their
uncertainty does not return to the prior far from the data, and they serve no OOD score.

.. figure:: ../auto_examples/images/sphx_glr_plot_sparse_gp_regression_001.png
   :target: ../auto_examples/plot_sparse_gp_regression.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_sparse_gp_regression.py`, on DUE's toy regression,
both heads rank every input in a gap between the clusters and beyond them above the test
inputs. The GP head's score in the gap is tens of times its median on the data, where
the variational head's epistemic scale grows a few times, and beyond the data it
approaches 1, the prior. What the GP head adds is this score, not a better fit: there
the variational head has the lower test NLL.

.. _sparse-gp-classification:

Classification: unfamiliar or ambiguous
---------------------------------------

A classifier that is unsure may face an ambiguous input, between classes whose labels
overlap, or an unfamiliar one, unlike the training data.
:class:`~kleros.layers.SparseGPClassificationCategorical` serves both signals from one
forward pass:

* :meth:`~kleros.layers.SparseGPClassificationCategorical.entropy` of the predictive
  probabilities, high for both kinds of input;
* :meth:`~kleros.layers.SparseGPClassificationCategorical.feature_log_density`, after
  :meth:`~kleros.layers.SparseGPClassificationCategorical.estimate_feature_density_`
  has fitted one Gaussian per class to the training features, as deep deterministic
  uncertainty [3]_: low only for unfamiliar inputs.

.. code-block:: python

    head = kleros.layers.SparseGPClassificationCategorical(
        in_features=128, num_categories=10
    )
    with torch.no_grad():
        head.init_inducing_(backbone(x_train[:5000]))
    model = nn.Sequential(backbone, head)
    # ... train with kleros.losses.ELBOLoss(head, model, num_train=len(y_train)) ...
    model.eval()
    with torch.no_grad():
        head.estimate_feature_density_([(backbone(x), y) for x, y in train_loader])
    params = model(x_new)
    head.entropy(params), head.feature_log_density(params)

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Feature density
     - Entropy
     - Reading
   * - low
     - any
     - unfamiliar input: do not trust the prediction
   * - high
     - high
     - familiar but ambiguous: defer to a human
   * - high
     - low
     - trustworthy prediction

Choose both thresholds on held-out data; :ref:`ood_rank <sparse-gp-rank>` makes the
density threshold a share of validation inputs. The head's ``ood_score`` is served too,
but on MNIST against FashionMNIST the feature density separated the two better (AUROC
0.99 against 0.94, design 0006).

``expected_nll`` chooses the training objective; prediction and export are the same.
``"jensen"`` (the default) is a bound on the expected log likelihood that penalises the
latent variance everywhere, so the features cover the training data tightly: the better
density score. ``"delta"``, a second-order approximation that is not a bound, leaves the
variance free where the prediction is confident, as Monte Carlo training does: the
better entropy (AUROC 0.94 against 0.86 on the same task).

.. figure:: ../auto_examples/images/sphx_glr_plot_sparse_gp_classification_001.png
   :target: ../auto_examples/plot_sparse_gp_classification.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_sparse_gp_classification.py` the variational
discriminative head stays confident outside the data, while the GP head's entropy rises
there and its feature density separates both the outside and the hole between the
classes.

The model
---------

In standardised units, each output of the regression head is a Gaussian process
:math:`f_j \sim GP(c_j, k)` plus Gaussian noise; each logit of the classification head
is a Gaussian process. The kernel is :math:`k(\phi, \phi') = \sigma_0^2
\rho(\lVert \phi - \phi' \rVert / \ell)`, with the correlation :math:`\rho` chosen by
``kernel=``: the RBF (the default) or a Matérn kernel (see
:ref:`sparse-gp-kernel` below).

An exact GP costs :math:`O(N^3)` in the training set size. A sparse variational GP [2]_
keeps a posterior over the values :math:`u_j = f_j(Z)` at :math:`M` **inducing points**
:math:`Z` only, whitened as :math:`u_j = L v_j` with :math:`L L^\top = K_{ZZ}` and
:math:`q(v_j) = N(m_j, S)`. With :math:`a = L^{-1} k(Z, \phi)`,

.. math::

    \mu_j(\phi) = c_j + a^\top m_j, \qquad
    \sigma_f^2(\phi) = \sigma_0^2 - \lVert a \rVert^2 + \lVert L_S^\top a \rVert^2,

and the score is

.. math::

    \text{ood\_score}(\phi) = \min\left(1, \sigma_f^2(\phi) / \sigma_0^2\right),

the share of the prior variance that the training data has not explained: 0 on
well-covered training features, 1 where only the prior remains. It has no units.
:class:`~kleros.losses.ELBOLoss` maximises the evidence lower bound, which learns the
inducing points, :math:`\ell`, :math:`\sigma_0`, the noise and :math:`q` together: the
expected log likelihood is exact, and the KL divergence is
:math:`\tfrac{J}{2}(\operatorname{tr} S - M - \log |S|) + \tfrac12 \sum_j \lVert m_j
\rVert^2`.

The outputs and the logits share :math:`\ell`, :math:`\sigma_0` and :math:`S`, so they
share one score; for the classification head it also keeps the mean-field probabilities
:math:`\mathrm{softmax}(\mu / \sqrt{1 + \lambda_K \sigma_f^2})` accurate.
The lengthscale is isotropic: a lengthscale per feature would let the head ignore
directions, and inputs that differ only along them would look familiar.

**Inducing points** are variational parameters, not a model choice: the model stays
the full GP, and more points never lower the optimal bound. They only need to start
where the features are.
:meth:`~kleros.layers.SparseGPRegressionNormal.init_inducing_` draws
``num_inducing`` training features at random and sets :math:`\ell` to their mean
distance. A point that lands far from the data keeps the prior there: it wastes
capacity but creates no false confidence. Random draws were as good as k-means in
design 0006, and need no clustering.

.. _sparse-gp-kernel:

Choosing the kernel
-------------------

The kernel says how quickly the function may change between two features. With
:math:`r = \lVert \phi - \phi' \rVert / \ell`, the three choices are [4]_

.. math::

    \rho_{\text{rbf}}(r) = e^{-r^2 / 2}, \qquad
    \rho_{5/2}(r) = (1 + \sqrt{5} r + \tfrac53 r^2) e^{-\sqrt{5} r}, \qquad
    \rho_{3/2}(r) = (1 + \sqrt{3} r) e^{-\sqrt{3} r}.

The RBF (``kernel="rbf"``) describes infinitely differentiable functions,
``"matern52"`` twice and ``"matern32"`` once differentiable ones: those may bend
sharply, as a target with kinks does. The Matérn kernels cost the same, and their
:math:`K_{ZZ}` is far better conditioned (10 to 10⁶ times in design 0014).

.. code-block:: python

    head = kleros.layers.SparseGPRegressionNormal(
        in_features=64, event_shape=1, kernel="matern52"
    )

What design 0014 measured, with the same training for each kernel:

- **Behind a spectral backbone**, the use these heads are built for, ``"matern52"``
  had a test NLL of −0.47 against −0.28 for the RBF over ten seeds, and an RMSE of
  0.107 against 0.156; ``"matern32"`` had −0.36, with the smallest spread between
  seeds, and twice the epistemic spread of the RBF in the gap between two clusters.
- **On raw inputs**, the RBF fitted a smooth target best (NLL 0.95 against 0.99 and
  1.02, on every seed), and the Matérn kernels a target with kinks and a jump (0.31
  against 0.34, on every seed). On a tabular dataset the three agreed.
- **Out-of-distribution inputs.** On raw two-dimensional inputs the Matérn kernels
  raised the AUROC of ``ood_score`` for the hole between three classes from 0.82 to
  0.92, and lowered that of the entropy outside the data from 0.98 to 0.88–0.93.
  Behind a backbone ``ood_score`` was the same for the three, and the Matérn kernels
  raised the AUROC of the entropy outside overlapping classes from 0.59 to 0.67–0.72.

So try ``"matern52"`` behind a backbone, and keep ``"rbf"`` for smooth functions of a
few raw inputs. The default stays ``"rbf"``. The kernel is not saved in the
``state_dict``: build the head with the same ``kernel`` before loading one.

.. _sparse-gp-fit:

Fitting ``q(u)`` for fixed features
-----------------------------------

As for the variational regression head (:ref:`last-layer-fit`), the bound of the
regression head is maximised in closed form over :math:`q(u)` and the constant when the
features, the inducing points, the kernel hyper-parameters and the noise are fixed [5]_.
:meth:`~kleros.layers.SparseGPRegressionNormal.fit_posterior_` computes it after
training, on the training features, and writes ``inducing_loc``, ``constant`` and
``scale_tril_raw``:

.. code-block:: python

    model.eval()
    with torch.no_grad():
        head.fit_posterior_([(backbone(x_train), y_train)])

In design 0016 it lowered the test NLL in all 20 runs behind a spectral backbone, by
medians of 0.02 to 0.06 nats per task. On raw inputs with the hyper-parameters fixed,
Adam needed 16 000 steps (13 s) to come within 0.01 nats of it; the fit took 0.03 s. The
inducing points, the lengthscale and the output scale have no closed form and stay with
gradient descent; ``fit_noise=True`` also sets the noise, as for the linear head. It
costs :math:`O(N M^2)` for the statistics and :math:`O(J M^3)` for the solve.

:meth:`~kleros.layers.SparseGPClassificationCategorical.fit_posterior_` takes the same
call. With ``expected_nll="jensen"`` the covariance of :math:`q(u)` is closed form, and
its means and the constant minimise a convex function, by the majorize-minimize steps of
the discriminative head (:ref:`last-layer-fit`); ``"delta"`` is not a bound and raises.
In design 0020 it lowered the test NLL in 19 of 20 runs after joint training, by up to
0.05 nats, most after short training; with the hyper-parameters fixed it took 0.01 s
where Adam needed 4000 steps to come within 0.001 nats of its bound.

.. _sparse-gp-rank:

Reading the score: ``ood_rank``
-------------------------------

The raw scores depend on the model. The scale of ``ood_score`` follows the learned
lengthscale: inputs in a short gap between clusters may score a few percent, yet far
above every training input. ``feature_log_density`` is in nats of a fitted density whose
level depends on the width of the features. A threshold chosen for one model does not
transfer to the next, and training inputs score more familiar than new inputs from the
same distribution.

``ood_rank`` turns either score into a share of held-out validation inputs:

.. math::

    \text{ood\_rank}(\phi) = \tfrac12 \left(
    \frac{1}{R}\sum_i [r(\phi) > q_i] + \frac{1}{R}\sum_i [r(\phi) \ge q_i] \right),

with :math:`q_1 \le \dots \le q_R` the :math:`R = 1001` quantiles of the raw score
:math:`r` (``ood_score`` for regression, ``-feature_log_density`` for classification)
that :meth:`~kleros.layers.SparseGPRegressionNormal.estimate_ood_reference_` stores. A
rank of 0.99 means "more unfamiliar than 99 % of validation inputs", for every model and
both heads; a typical validation input ranks about 0.5. Ties count half, so the inputs
at the clamp of ``ood_score`` (0 or 1) get the middle of their range.

.. code-block:: python

    model.eval()
    with torch.no_grad():
        head.estimate_feature_density_(...)            # classification only, first
        head.estimate_ood_reference_(backbone(x_val))  # held-out, not training data
    flagged = head.ood_rank(model(x_new)) > 0.99

* Use validation inputs: training features score more familiar than new inputs, and
  every new input would rank high.
* The rank has steps of :math:`1/1001`, and it saturates at 1: it says that an input is
  more unfamiliar than all validation inputs, not by how much. Read ``ood_score`` or
  ``feature_log_density`` for that.
* Estimate the reference again whenever the model changes;
  ``estimate_feature_density_`` drops it, since it ranked the old density.
* ``epistemic_stddev`` (regression) is the uncertainty in the units of the target, and
  ``stddev`` adds the noise: use them for intervals, and ``ood_rank`` for decisions
  about unfamiliar inputs.

Costs and limits
----------------

* A forward pass costs :math:`O(MD + M^2)` per sample and stores :math:`M D + M^2`
  weights; the default ``num_inducing=50`` is cheap for any width. Training also
  factorises :math:`K_{ZZ}` once per step, :math:`O(M^3)`.
* :math:`K_{ZZ}` is factorised in float64 with the fixed jitter
  :math:`10^{-6}\sigma_0^2`. MPS has no float64: there it is float32 with
  :math:`10^{-4}\sigma_0^2`, accurate to about :math:`10^{-4}`.
* ONNX has no Cholesky: :func:`kleros.serving.export_onnx` and
  :func:`kleros.serving.export_pt2` compute :math:`L^{-1}` once and export it as a
  constant. Retrain or move the inducing points, and export again.
* The score is only as good as the features. Without spectral layers a backbone may map
  unfamiliar inputs onto familiar features; with them, the guarantee holds for residual
  blocks with ``coeff < 1``, and only empirically for larger ``coeff``.
* The heads warn on the first loss and at export when ``init_inducing_`` has not run,
  and at export when the lengthscale exceeds the largest distance between inducing
  points (every input then looks close). The classification head also warns at export
  when ``num_inducing < 2 * num_categories``.
* The feature density costs :math:`O(K D^2)` per sample and stores :math:`K D^2`
  floats; fit it again whenever the backbone changes.

References
----------

.. [1] J. van Amersfoort, L. Smith, A. Jesson, O. Key and Y. Gal, "On feature collapse
   and deep kernel learning for single forward pass uncertainty", 2021.
   :arxiv:`2102.11409`
.. [2] J. Hensman, A. Matthews and Z. Ghahramani, "Scalable variational Gaussian process
   classification", AISTATS 2015. :arxiv:`1411.2005`
.. [3] J. Mukhoti, A. Kirsch, J. van Amersfoort, P. H. S. Torr and Y. Gal, "Deep
   deterministic uncertainty: a new simple baseline", CVPR 2023. :arxiv:`2102.11582`
.. [4] C. E. Rasmussen and C. K. I. Williams, "Gaussian Processes for Machine Learning",
   MIT Press, 2006, §4.2.1. :doi:`10.7551/mitpress/3206.001.0001`
.. [5] J. Hensman, N. Fusi and N. D. Lawrence, "Gaussian processes for big data", UAI
   2013. :arxiv:`1309.6835`
