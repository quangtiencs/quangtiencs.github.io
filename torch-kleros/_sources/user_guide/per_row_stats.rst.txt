.. _per-row-stats:

Per-row statistics
==================

:ref:`standardisation` gives a head one ``target_loc`` and one ``target_scale`` for the
whole dataset. Some rows carry their own: a policy in force for three years expects
three times the claims of a one-year policy, and a shop that sells a thousand times more
than another has a thousand times larger demand. Passing these as
:term:`per-row statistics` lets the network predict in the same standardised units for
every row, instead of learning the scale of each one:

.. code-block:: python

    params = head(raw)                                     # the buffers, for every row
    params = head(raw, target_loc=loc, target_scale=scale) # each row's own statistics

``target_loc`` and ``target_scale`` are tensors of exactly ``[B..., *event_shape]``.
Each replaces only its own buffer, so pass one or both. The distribution parameters come
back in original units, so ``log_prob``, :class:`~kleros.losses.NLLLoss`, quantiles,
sampling and export need no change: in an exported graph each statistic is one more
named input.

When to use them
----------------

Use per-row statistics when the scale or the offset of a row is **known before its
target is**, from the row's inputs or from training data only:

* an **exposure**: claims per policy-year, cases per population, clicks per impressions,
  the ``offset`` of a generalised linear model;
* the **history** of a time series: the mean and spread of a window that ends before the
  target;
* a **group**: the mean and spread of a shop, a sensor or a hospital, estimated on
  training data;
* a **baseline**: the prediction of another model, around which the head learns the
  correction and its uncertainty.

For independent rows whose targets share one scale, keep
:meth:`~kleros.layers.DistributionHead.estimate_target_stats_`; it is enough.

The three examples below go from the simplest to the one that needs the most care.

Example 1: an exposure
----------------------

Each policy has features ``x``, a time in force ``exposure`` in years, and a number of
claims ``y``. With a Poisson head, ``target_scale = claim_rate * exposure`` makes the
rate proportional to the exposure, and the network learns only how much riskier than
average the policy is:

.. code-block:: python

    head = kleros.layers.IndependentPoisson().estimate_target_stats_(y_train)
    claim_rate = y_train.sum() / exposure_train.sum()  # training split only: one number


    class ClaimsModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head
            self.body = nn.Sequential(nn.Linear(3, 32), nn.SiLU(),
                                      nn.Linear(32, head.input_size))
            self.register_buffer("claim_rate", claim_rate)

        def forward(self, x, exposure):                     # exposure: [B]
            return self.head(self.body(x), target_scale=self.claim_rate * exposure)


    loss = kleros.losses.NLLLoss(head)(model(x, exposure), y)  # y stays whole counts
    head.mean(model(x_new, torch.tensor([0.5])))               # one new 6-month policy

The exposure is known before any claim, so it cannot leak the target. Dividing ``y`` by
the exposure instead would not work: the result is no longer a count. The gallery
example :ref:`sphx_glr_auto_examples_plot_exposure.py` compares this with the log
exposure as an input feature, which levels off beyond the exposures seen in training:

.. figure:: ../auto_examples/images/sphx_glr_plot_exposure_001.png
   :target: ../auto_examples/plot_exposure.html
   :align: center

Example 2: the history of a time series
---------------------------------------

To forecast tomorrow's sales of each shop from its last 28 days, standardise each row
with the mean and spread of its own window. The computation sits inside ``forward``, so
an exported graph computes it the same way for new data. Shops with less than a week of
history fall back to the head's buffers:

.. code-block:: python

    head = kleros.layers.IndependentNormal(event_shape=1)
    head.estimate_target_stats_(y_train)


    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head
            self.body = nn.Sequential(nn.Linear(28, 64), nn.SiLU(),
                                      nn.Linear(64, head.input_size))

        def forward(self, past, n_observed):          # past: [B, 28], before the target
            loc = past.mean(-1, keepdim=True)         # over time, within each row
            scale = past.std(-1, keepdim=True).clamp(min=1e-3)
            short = (n_observed < 7)[:, None]
            loc = torch.where(short, self.head.target_loc, loc)
            scale = torch.where(short, self.head.target_scale, scale)
            raw = self.body((past - loc) / scale)
            return self.head(raw, target_loc=loc, target_scale=scale)

``mean(-1)`` reduces over the time axis of each row. A reduction over the batch axis,
``mean(0)``, would mix the shops; the exact shape rule of ``forward`` rejects its ``[1,
28]`` result.

The windows must be built within each shop and end before the target day. Sliding one
window over all shops sorted one after the other mixes the last days of one shop into
the first windows of the next, and no shape check sees it:

.. code-block:: python

    # Wrong: windows slide across shop boundaries
    series = df.sort_values(["shop", "day"])["sales"].to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(series, 29)

    # Right: windows within each shop, 28 past days then the target day
    pasts, targets = [], []
    for shop, g in df.sort_values("day").groupby("shop"):
        w = torch.tensor(g["sales"].to_numpy(), dtype=torch.float32).unfold(0, 29, 1)
        pasts.append(w[:, :28])
        targets.append(w[:, 28:])
    past, y = torch.cat(pasts), torch.cat(targets)

Example 3: groups without a history in the input
------------------------------------------------

When rows carry only a group id, look the statistics up in a table estimated on training
data. This is target encoding, with its leak: the statistics of a group contain each
row's own target, and a group of one row gets ``target_loc = y``. Estimate them **out of
fold** for the training rows, give groups with few rows the global statistics, and keep
a fallback row for unseen groups:

.. code-block:: python

    def group_table(y, group, num_groups, loc0, scale0, min_count=20):
        """Mean and std per group; groups under min_count rows get (loc0, scale0)."""
        ones = torch.ones_like(y[:, 0])
        n = torch.zeros(num_groups).index_add_(0, group, ones)
        mean = torch.zeros(num_groups).index_add_(0, group, y[:, 0]) / n.clamp(min=1)
        dev2 = (y[:, 0] - mean[group]) ** 2  # centred: no cancellation
        var = torch.zeros(num_groups).index_add_(0, group, dev2) / n.clamp(min=1)
        std = var.sqrt()
        own = (n >= min_count) & (std > 0)
        return (torch.where(own, mean, loc0)[:, None],
                torch.where(own, std, scale0)[:, None])


    loc0, scale0 = head.target_loc, head.target_scale  # from estimate_target_stats_
    # Training rows: each fold's statistics come from the other folds only.
    fold = torch.randint(0, 5, (len(y_train),))
    loc_tr, scale_tr = torch.empty_like(y_train), torch.empty_like(y_train)
    for k in range(5):
        out = fold != k
        loc_k, scale_k = group_table(y_train[out], g_train[out], G + 1, loc0, scale0)
        loc_tr[~out], scale_tr[~out] = loc_k[g_train[~out]], scale_k[g_train[~out]]
    # Serving: one table from all training rows; id G is the row for unseen groups.
    table_loc, table_scale = group_table(y_train, g_train, G + 1, loc0, scale0)
    table_loc[G], table_scale[G] = loc0, scale0

    params = head(body(x_train), target_loc=loc_tr, target_scale=scale_tr)   # training
    g = torch.where(g_new < G, g_new, G)                                     # serving
    params = head(body(x_new), target_loc=table_loc[g], target_scale=table_scale[g])

The out-of-fold statistics of a training row never contain its own target, and they are
noisier than the serving table, much as predictions are noisier for new rows.

Avoiding target leakage
-----------------------

``forward`` takes no target, so the head cannot leak one. Leakage can only come from how
the statistics are computed. Ask one question: **can this statistic be computed for a
new row, at prediction time, without its target?** Compute it the same way during
training.

=========================  ====================================  ===========================
Source                     Leaks the target                      Safe
=========================  ====================================  ===========================
exposure                   (known before the outcome)            pass it as an input
history window             the window includes the target time   end the window before it
group table                estimated on all data, or in sample   out of fold, training only
group of few rows          its statistics are its own target     the global statistics
baseline model             in-sample predictions                 out-of-fold predictions
the row's own target       ``target_scale = y.abs()``            never
=========================  ====================================  ===========================

Rows without statistics
-----------------------

A new group, a series with a short history, or a baseline that cannot predict needs a
fallback. Use the head's buffers, from
:meth:`~kleros.layers.DistributionHead.estimate_target_stats_` on training targets, and
choose them inside the model with :func:`torch.where`, as in examples 2 and 3.
Prediction for a single row works like any other batch: each row's statistics depend
only on that row.

Limits
------

* Values are not checked: a check would read tensor values on the serving path. Pass a
  positive, finite ``target_scale``.
* A model with per-row statistics takes more than one input, so it needs its own
  ``forward`` instead of ``nn.Sequential(..., proj, head)``. Export it with
  ``input_names=("x", "exposure")``, for example.
* Scale-only heads (positive targets and counts) take ``target_scale`` only: shifting
  the target would leave its support.
* The target-scale check of :class:`~kleros.losses.NLLLoss` and
  :meth:`~kleros.layers.DistributionHead.init_bias_` use the head's buffers, never the
  per-row statistics. Estimate the buffers as usual, and give ``init_bias_`` values for
  a typical row.
