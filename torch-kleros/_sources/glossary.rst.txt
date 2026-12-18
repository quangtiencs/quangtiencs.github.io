Glossary
========

These words have one meaning everywhere in the code and the documentation (``SPEC.md`` §2).

.. glossary::

   head
      A module that maps the network output to the parameters of the conditional
      distribution ``p(y | x)``. Its ``forward`` returns :term:`params`. Base class:
      :class:`kleros.layers.DistributionHead`.

   raw
      The unconstrained input of a head, ``[B..., input_size]``. Usually the output of an
      ``nn.Linear`` named ``proj``.

   params
   distribution parameters
      The plain ``dict[str, Tensor]`` returned by a head, constrained and in
      :term:`original units`. Not the network weights returned by ``model.parameters()``.

   batch shape
      All dims of the head's input except the last, written ``B...``.

   event shape
      The shape of one target. ``event_shape=()`` means one scalar target per sample.

   original units
      The units of ``y``. Everything a user passes in or gets back is in original units.

   standardised units
      ``(y - target_loc) / target_scale``: what the network predicts internally.

   per-row statistics
      ``target_loc`` and ``target_scale`` passed to the head's ``forward`` for each row,
      of shape ``(*batch_shape, *event_shape)``, in place of the head's buffers: an
      exposure, a baseline prediction, the scale of a row's own history. Computed only
      from what is known when predicting, never from the row's own target. See
      :ref:`per-row-stats`.

   summary
      A served quantity: ``mean``, ``stddev``, ``p50``, ...

   bound distribution
      ``head.bind(params)``: a plain Python view pairing a head with params, so its methods
      need no ``params`` argument.

   noise
      Standard random draws that do not depend on params; ``transform_noise`` maps them to
      samples.

   Bayesian module
      A module with a posterior over its weights. It returns a plain tensor (or params, if
      it is also a head) and has ``kl()``.

   spectral layer
      A drop-in replacement for ``nn.Linear``, ``nn.Conv1d``, ``nn.Conv2d``,
      ``nn.BatchNorm1d`` or ``nn.BatchNorm2d`` that divides its weight by
      ``max(1, sigma / coeff)``, with ``sigma`` its Lipschitz constant, so that the
      layer never stretches distances by more than ``coeff``. It has no posterior: not
      a :term:`Bayesian module`. See :ref:`spectral`.

   almost-orthogonal layer
      A drop-in replacement for ``nn.Linear``, ``nn.Conv1d`` or ``nn.Conv2d`` that
      rescales each input column (channel) of its weight by a closed form computed from
      the weight, so that the layer never stretches distances by more than ``coeff``.
      The bound is a theorem, not an estimate: it holds for every weight and, for a
      convolution, every input size. It is not a :term:`spectral layer` and has no
      posterior. See :ref:`spectral-aol`.

   last-layer head
      A head that owns the last layer of the network and a posterior over its weights: a
      head and a Bayesian module at once. Its input is the features, not raw, and it
      integrates over its posterior in closed form instead of sampling.

   inducing points
      The ``M`` points in feature space at which a sparse Gaussian-process head keeps
      its posterior. They are trained with the other weights, and more of them never
      lower the best bound the head can reach. ``init_inducing_`` sets them to training
      features. See :ref:`sparse-gp`.

   OOD score
      A summary that grows with the distance of an input from the training data.
      ``ood_score`` of the sparse Gaussian-process heads is
      ``min(1, sigma_f**2 / sigma_0**2)``: 0 on well-covered training features and 1
      where only the prior remains. ``feature_log_density`` of the classification heads
      is one with the opposite sign: lower is further. See :ref:`sparse-gp`.

   OOD rank
      ``ood_rank`` of the sparse Gaussian-process heads: the rank of a raw
      :term:`OOD score` among its values on held-out validation data, in ``[0, 1]``, so
      that a threshold means the same for every model and both heads. See
      :ref:`sparse-gp-rank`.

   numerical embedding
      A layer that maps numerical features ``(*batch_shape, num_features)`` to one vector
      per feature, ``(*batch_shape, num_features, embedding_dim)``, before the backbone
      mixes the features. Deterministic. See :ref:`numerical-embeddings`.

   random features
      The output of a layer that applies fixed random projections and a nonlinearity,
      ``(*batch_shape, in_features)`` to ``(*batch_shape, out_features)``, such that the
      inner product of two outputs estimates a kernel of the two inputs. The projections
      are never trained. Deterministic once drawn. See :ref:`random-features`.

   ensemble member
      One of the ``k`` networks of an ensemble module, such as
      :class:`~kleros.layers.TabMBackbone`. The member dim is dim −2,
      ``(*batch_shape, k, features)``; a head on top treats it as one more batch dim, so
      its distribution parameters are ``(*batch_shape, k, ...)``. See :ref:`tabm`.

   nested size
      One of the sizes ``m_1 < ... < m_g = in_features`` of a
      :class:`~kleros.layers.MatryoshkaLinear`: output ``i`` reads the first ``m_i``
      features of its input. The nested dim is dim −2 of the output,
      ``(*batch_shape, g, out_features)``; the layers and the head after it treat it as
      one more batch dim. See :ref:`matryoshka`.

   bin edges
      The quantiles of each training feature that split its range into the bins of a
      piecewise-linear embedding: set by ``estimate_bins_`` and saved in the
      ``state_dict``.

   calibration
      Agreement between predicted probabilities and observed frequencies: events given
      probability 0.8 happen 80 % of the time, and targets fall below the predicted 0.9
      quantile 90 % of the time. Checked on held-out targets with
      :func:`kleros.metrics.pit`, :func:`~kleros.metrics.coverage` and
      :func:`~kleros.metrics.reliability`. See :ref:`metrics`.

   sharpness
      How concentrated the predictive distributions are: a property of the predictions
      alone, such as the mean width of their 90 % intervals. Among calibrated models,
      prefer the sharpest.

   proper scoring rule
      A score of a predictive distribution and an observed target whose expectation is
      best when the prediction is the true distribution, so a model cannot improve it
      by reporting something else: the NLL (log score), the CRPS, and the scores of
      :mod:`kleros.metrics`.

   PIT
      The probability integral transform: the predictive cdf at the observed target,
      ``F(y)``, drawn uniformly between ``P(Y < y)`` and ``F(y)`` where the
      distribution has an atom. Uniform on ``[0, 1]`` for a calibrated model. See
      :func:`kleros.metrics.pit`.
