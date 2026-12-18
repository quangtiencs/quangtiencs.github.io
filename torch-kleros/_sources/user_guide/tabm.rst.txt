.. _tabm:

TabM: ensembles in one model
============================

A distribution head learns how noisy the data is (aleatoric uncertainty), but a single
network is as confident far from its training data as near it. An **ensemble** of
networks adds what the members disagree on (epistemic uncertainty): trained from
different starts, they agree where the data was dense and drift apart where it was not.
A plain deep ensemble costs ``k`` trainings and ``k`` models to serve. TabM [1]_ packs
the ``k`` MLPs of a tabular ensemble into one module whose members share most of their
weights: they train together, in one forward pass, and the sharing regularises them. On
tabular benchmarks TabM is among the most accurate deep models [1]_.

.. code-block:: python

    member = kleros.layers.IndependentNormal(event_shape=1)
    member.estimate_target_stats_(y_train)
    head = kleros.layers.EnsembleAverageDistribution(member=member, ensemble_size=32)
    backbone = kleros.layers.TabMBackbone(in_features=8)        # k = 32 members
    proj = kleros.layers.LinearEnsemble(
        in_features=backbone.hidden_size, out_features=head.input_size, ensemble_size=32
    )
    model = nn.Sequential(backbone, proj, head)   # [B, 8] -> params [B, 32, 1]

    loss_fn = kleros.losses.NLLLoss(head.member)
    loss = loss_fn(model(x), head.member_target(y))   # the mean of the 32 member losses

:class:`~kleros.layers.TabMBackbone` returns one feature vector per member,
``[B, k, hidden_size]``; :class:`~kleros.layers.LinearEnsemble` is the output layer of
each member, and the member head sees the member dim as one more batch dim.
:class:`~kleros.layers.EnsembleAverageDistribution` wraps the member head: the params
are the member's, ``[B, k, ...]``, and its methods and the exported model give the
average of the members' distributions (:ref:`ensemble-average`). Without it, every head
works behind :class:`~kleros.layers.LinearEnsemble` and returns one distribution per
member. Behind
:ref:`numerical embeddings <numerical-embeddings>`, pass ``nn.Flatten(-2)`` and
``feature_sizes=embedding_dim``:

.. code-block:: python

    embeddings = kleros.layers.PiecewiseLinearEmbeddings(
        num_features=8, embedding_dim=12
    )
    backbone = kleros.layers.TabMBackbone(in_features=8 * 12, feature_sizes=12)
    model = nn.Sequential(embeddings, nn.Flatten(-2), backbone, proj, head)

When to use it
--------------

Use it as the backbone of tabular models, numerical columns (embedded or not) and
encoded categorical columns, whenever a plain MLP would do: it is usually more accurate,
and it gives an epistemic uncertainty for free. It is not for images or sequences, whose
backbones are not MLPs.

.. figure:: ../auto_examples/images/sphx_glr_plot_classifier_comparison_002.png
   :target: ../auto_examples/plot_classifier_comparison.html
   :align: center

In :ref:`sphx_glr_auto_examples_plot_classifier_comparison.py`, TabM with piecewise
linear embeddings and an :class:`~kleros.layers.IndependentBernoulli` member is
compared with seven other classifiers on four 2-D tasks of 400 training points. On the
checkerboard, whose cells have axis-aligned edges, it reaches a lower test NLL than an
MLP. On points in a ring outside the data, the spread of its member logits tells them
from the test points almost perfectly on all four tasks, where the probability of the
MLP, on average, ranks them as more familiar than the test points. Its own
probabilities, like those of the MLP,
stay confident there: read the spread, not the probability.

Train the members, not the ensemble
-----------------------------------

.. important::

   The loss is the **mean of the members' losses**, each member on its own prediction.
   Never train on the loss of the ensemble's prediction (the averaged probabilities, the
   mixture density or the averaged mean).

Why: the ensemble's prediction is a combination of the members, so its loss rewards
members that make up for each other. Each one stops fitting the data on its own: one
predicts too high where another predicts too low, and they spread apart even on the
training rows. Their disagreement then no longer says where the model lacks data, which
is the point of the ensemble.

With Kleros, the right loss is the loss of the member head: give the params
``[B, k, ...]`` and the target repeated for every member, ``head.member_target(y)`` of
shape ``[B, k, *event_shape]``, to :class:`~kleros.losses.NLLLoss` of ``head.member``
with ``reduction="mean"``, which averages over rows and members. A per-sample ``weight``
or ``mask`` is expanded the same way, ``mask[:, None].expand(-1, k)``.

.. code-block:: python

    params = model(x)                                    # [B, k, 1]
    loss = loss_fn(params, head.member_target(y))        # right: mean of member losses

    # WRONG: the loss of the ensemble's prediction
    loss = head.nll(params, y).mean()

Every loss of :mod:`kleros.losses` raises ``TypeError`` when given
:class:`~kleros.layers.EnsembleAverageDistribution` itself, and ``head.log_prob`` and
``head.nll`` warn when their params require gradients in training mode, which is what a
loss written by hand looks like. What *is* computed on the ensemble is the evaluation:
early stopping and model selection look at the ensemble's validation score,
``head.nll(params, y).mean()`` under ``torch.no_grad()`` on validation rows.

One batch per member
--------------------

By default every member sees the same rows at each step. In the main experiments of TabM
[1]_, each member has its own batch, as the networks of a real deep ensemble have their
own order of the data; this makes the members more different. With
``per_member_batches=True`` the backbone takes ``[B, k, in_features]`` in training mode,
row ``i`` of dim −2 for member ``i``, and ``[B, in_features]`` in eval mode, so
validation and serving are unchanged. The batches are one permutation of the rows per
member:

.. code-block:: python

    n = len(x_train)
    perm = torch.stack([torch.randperm(n) for _ in range(k)], dim=1)   # [N, k]
    for idx in perm.split(256):                         # idx [B, k]
        loss = loss_fn(model(x_train[idx]), y_train[idx])   # x [B, k, in], y [B, k, 1]

``y_train[idx]`` is already the target of each member: it goes to the loss without
``member_target``.

Use ``nn.Flatten(-2)`` after embeddings, which flattens ``[B, k, F, d]`` to
``[B, k, F·d]`` here and ``[B, F, d]`` to ``[B, F·d]`` in eval mode.

.. _ensemble-average:

The ensemble's prediction
-------------------------

The prediction of an ensemble is the average of its members' distributions [3]_,
:math:`p(y \mid x) = \frac1k \sum_i p_i(y \mid x)`, whose mean and variance are

.. math::

    \mathbb E[y] = \frac1k \sum_i \mu_i, \qquad
    \operatorname{Var}[y] = \underbrace{\frac1k \sum_i \sigma_i^2}_{\text{noise}}
    + \underbrace{\frac1k \sum_i (\mu_i - \mathbb E[y])^2}_{\text{epistemic}},

with :math:`\mu_i` and :math:`\sigma_i` the mean and standard deviation of member
:math:`i`. :class:`~kleros.layers.EnsembleAverageDistribution` computes it from the
members' params: ``log_prob`` (the ``logsumexp`` of the members' log densities minus
:math:`\log k`), ``nll``, ``cdf``, ``mean``, ``stddev``, quantiles and samples, all
without the member dim, and the two parts of the variance as ``noise_stddev``, the
noise the members predict, and ``epistemic_stddev``, their disagreement. Its quantiles
are not the mean of the members' quantiles: they solve
:math:`\frac1k \sum_i F_i(q) = \alpha`, by bisection on an
``IndependentMixture*`` head of the members' family. For classes it averages the
probabilities, never the logits, and serves ``probs`` and ``mode``.

.. code-block:: python

    model.eval()
    with torch.no_grad():
        params = model(x_val)                     # the members' params, [B, k, 1]
        val_nll = head.nll(params, y_val).mean()  # the ensemble's NLL
        upper = head.quantile(params, 0.95)       # [B, 1]
        spread = head.epistemic_stddev(params)    # [B, 1]: the members' disagreement

    kleros.serving.export_onnx(model, x[:8], "model.onnx")   # serves the average

The members can be categorical, ordinal, Bernoulli, histogram, normal, Laplace,
logistic, log-normal or Student's t heads, mixtures of these, or multivariate normal and
Student's t heads, whose ``log_prob`` averages the members' joint densities.

**Rules**, so that the head is not misused:

1. **Train the members, never the average**: ``NLLLoss(head.member)`` with
   ``head.member_target(y)``. A loss built on ``head.nll`` or ``head.log_prob`` trains
   the members as the components of one mixture: they split the data between them, and
   their disagreement stops measuring what the model does not know (above).
2. **A mixture head is not an ensemble.** ``IndependentMixtureNormal`` behind
   :class:`~kleros.layers.LinearEnsemble` gives each member a mixture of its own,
   trained on one loss. For an ensemble of normals, use
   :class:`~kleros.layers.EnsembleAverageDistribution` with an
   :class:`~kleros.layers.IndependentNormal` member.
3. **Models trained separately**, the deep ensemble of [3]_, combine only to evaluate
   and serve. Train each with the member head alone, on its own loss, initialisation
   and order of the data; then stack their raw outputs into ``[B, k, input_size]``
   before the head. Every model needs the same member configuration and the same
   standardisation statistics, estimated once on the training targets, because the
   head maps the ``k`` raw vectors with the buffers of its one member.
4. **Targets**: ``head.member_target(y)``, or with ``per_member_batches=True`` the rows
   ``y_train[idx]`` of each member as they are.
5. **What the spread means**: ``epistemic_stddev`` grows where training data is sparse,
   but TabM members share most weights and disagree less than separate models. In the
   design measurements, 88 to 90% of the targets fell in the nominal 90% intervals
   where the training data had a gap; check the coverage on held-out data before
   reading the intervals as calibrated.
6. **Not for last-layer heads** (``Variational*``, ``SparseGP*``), which have their own
   ``epistemic_stddev``.

Fewer members for serving
-------------------------

Serving cost grows with ``k``. After training, :func:`~kleros.layers.select_members_`
keeps a subset of the members, in every ensemble module of the model at once, so that
each member keeps its own output layer. Choose the members on held-out validation rows,
never on the training rows, where the members that overfit look best and all members
agree more than on new data. A greedy choice, adding at each step the member that lowers
the ensemble's validation NLL the most, works well. Pruning is optional: a model that is
not pruned serves the full ensemble, at ``k`` times the cost of one member. Training
with ``k=32`` and keeping 8 members gives a better model than training with ``k=8`` [1]_.

The math
--------

With ``sharing="batch"`` (TabM), block :math:`l` of member :math:`i` is a BatchEnsemble
layer [2]_:

.. math::

    h_l = \phi\big(s_{l,i} \odot (W_l (r_{l,i} \odot h_{l-1})) + b_{l,i}\big),

a linear layer of weight :math:`W_l \circ (s_{l,i} r_{l,i}^\top)`: the members share
:math:`W_l` and own the vectors :math:`r_{l,i}`, :math:`s_{l,i}`, :math:`b_{l,i}`. At
the start, :math:`r_{1,i}` is random, one draw per member and feature (``feature_sizes``
groups the columns of one feature), and everything else is equal across members, so the
members differ only in how they scale the input. With ``sharing="mini"`` (TabM-mini),
member :math:`i` is one shared MLP applied to :math:`r_i \odot x`: lighter and faster,
and sometimes better because it regularises more. The order matters: the members must
differ before the first layer mixes the features, which both variants do.

The defaults are those of the authors: ``ensemble_size=32``, ``num_layers=3``,
``hidden_size=512``, ``dropout=0.1``, ReLU. ``activation`` also accepts
``"leaky_relu"``, ``"gelu"`` and ``"silu"`` for experiments; TabM was only evaluated
with ReLU.

Costs and limits
----------------

- **Compute**: every layer processes ``k`` rows per input row, so training and serving
  cost about ``k`` times one MLP of the same width; the sharing saves weights and
  memory, not compute. :func:`~kleros.layers.select_members_` lowers the serving cost.
- **Weights**: ``"batch"`` adds three vectors per member and layer to one MLP,
  ``"mini"`` one vector per member.
- **The average** costs ``k`` member evaluations for ``log_prob``, the moments and
  samples. Quantiles bisect the cdf of the ``k`` members: cheap for normal members, slow
  for Student's t members, whose cdf is a series of up to a few hundred terms. Without
  :class:`~kleros.layers.EnsembleAverageDistribution`, an exported model serves one
  summary per member, ``[B, k, ...]``.
- **Not provided**: a last-layer head shared by the members, and sparse GP heads on
  TabM, whose distance-awareness would need a spectrally normalised TabM.

References
----------

.. [1] Y. Gorishniy, A. Kotelnikov and A. Babenko, "TabM: Advancing tabular deep
   learning with parameter-efficient ensembling", ICLR 2025. :arxiv:`2410.24210`
.. [2] Y. Wen, D. Tran and J. Ba, "BatchEnsemble: an alternative approach to efficient
   ensemble and lifelong learning", ICLR 2020. :arxiv:`2002.06715`
.. [3] B. Lakshminarayanan, A. Pritzel and C. Blundell, "Simple and scalable predictive
   uncertainty estimation using deep ensembles", NeurIPS 2017. :arxiv:`1612.01474`
