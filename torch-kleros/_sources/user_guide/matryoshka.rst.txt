.. _matryoshka:

Nested features
===============

A network spreads what it knows over every coordinate of its features, so cutting a
vector of features or a latent code to its first :math:`m` numbers ruins the
prediction made from it, and a model that must run with fewer numbers has to be
trained again at that size. **Matryoshka representation learning** [1]_ trains one
vector whose prefixes are usable on their own: for a few sizes
:math:`m_1 < \dots < m_g` fixed in advance, a layer of its own reads each prefix, and
the loss of the model is computed on every prefix at once. The network learns to put
what matters most in the first coordinates. With a distribution head or a decoder
after the layer, each prefix gives a full predictive distribution, wider when it holds
less information.

.. code-block:: python

    latent = kleros.layers.IndependentNormal(event_shape=16)
    encoder = nn.Sequential(
        nn.Linear(784, 256), nn.SiLU(), nn.Linear(256, latent.input_size), latent
    )
    pixels = kleros.layers.IndependentBernoulli(event_shape=784)
    sizes = (2, 4, 8, 16)
    nested = kleros.layers.MatryoshkaLinear(
        in_features=16, out_features=256, nested_sizes=sizes
    )
    decoder = nn.Sequential(                 # rows [B, 4, 256], logits [B, 4, 784]
        nested, nn.SiLU(), nn.Linear(256, pixels.input_size), pixels
    )

    q = encoder(x)
    prior = {"loc": torch.zeros_like(q["loc"]), "scale": torch.ones_like(q["scale"])}
    z = latent.rsample(q)
    x_rows = x[:, None].expand(-1, len(sizes), -1)                   # one per size
    reconstruction = pixels.nll(decoder(z), x_rows)                  # [B, 4]
    kl = latent.kl_divergence(q, prior).cumsum(-1)                   # [B, 16]
    kl = kl[:, [m - 1 for m in sizes]]                               # [B, 4]
    loss = (reconstruction + kl).mean()      # the negative ELBO of every size

When to use it
--------------

Use :class:`~kleros.layers.MatryoshkaLinear` when the vector before it is **kept or
sent**, and the number of its coordinates that can be afforded is decided after
training, or differs between uses of one model:

* the code of a VAE, stored per sample to compress data, and decoded later from as many
  numbers as were kept;
* features computed once per sample and stored, then read by a head at a size that fits
  a budget;
* one model served at several sizes, without one training per size.

The layer goes wherever a linear layer reads the vector: as the first layer of a
decoder, or as the projection before a head, ``out_features=head.input_size``. Its
output has one row per size, ``[B..., g, out_features]``, and the layers and head after
it treat ``g`` as one more batch dim, as they do the members of an ensemble.

It does **not** make one forward pass cheaper. The network before the layer computes
every coordinate whatever the size; a shorter prefix saves only the layer itself. A
network that must run faster is a smaller network.

It brings little when the head needs few numbers. A head with a location and a scale
needs two numbers per target, and a backbone trained without nesting already puts them
into whatever coordinates it has. In design 0019, nested features before an
``IndependentNormal`` head of one target gave the best held-out NLL with one
coordinate; more did not help.
A decoder of many pixels, or a head of many targets, needs many numbers, and there the
prefixes differ.

Training
--------

Any loss on the output trains every size: expand the target over the nested dim,
``y[:, None].expand(-1, g, *y.shape[1:])``, as for an ensemble. The mean over the nested
dim is the objective of [1]_ with equal weights, divided by :math:`g`. Its
predecessor, nested dropout [2]_, trains one random size per step; here every size is
trained at every step.

Equal weights spread the cost of nesting over the sizes. To favour the size that will
be used most, weight it more: pass a per-sample ``weight`` of shape ``[B, g]`` to the
loss, ``c[None].expand(B, -1)``, or multiply the negative ELBO of each size by its
:math:`c_i`. Weights move the cost between the sizes, they do not remove it: in design
0019, :math:`c = (1, 1, 1, 4)` brought the full size of a VAE within 3 nats per image of
a plain VAE, and put the smallest size 13 nats behind a VAE of that size instead of 8.

A VAE adds the KL term of each prefix: with a diagonal normal latent and a standard
normal prior, the KL is a sum over coordinates, and the KL of the first :math:`m_i`
coordinates is the ``cumsum`` of the per-coordinate KL, taken at :math:`m_i`. Each size
then has a valid ELBO of a VAE with :math:`m_i` numbers per code.

``init_bias_`` sets the bias of every size when the layer feeds a head:
``head.init_bias_(proj, loc=..., scale=...)``.

Serving one size
----------------

``select_size_(m)`` keeps the weights of one size and drops the nested dim, in place:

.. code-block:: python

    nested.select_size_(4)                     # weight [4, 256]; output [B, 256]
    stored = encoder(x)["loc"][:, :4]          # what is kept per sample
    params = decoder(stored)                   # the layer takes [B, 4] or [B, 16]

The selected layer takes either the prefix itself, as stored, or the full vector, whose
first :math:`m` coordinates it reads. The model exports to ONNX and ``.pt2`` like any
other, with or without a selected size; without one, every output has the nested dim.
The weights of the other sizes are gone after ``select_size_``: call it after training,
on a copy if other sizes will be served, and before ``load_state_dict`` of a state saved
after it.

Tied weights
------------

[1]_ also describes a variant, MRL-E, in which the sizes share one weight matrix and
one bias, size :math:`m_i` using its first :math:`m_i` rows. kleros provides only
separate weights. With tied weights, the output of a long prefix is that of a short one
plus the term of the added coordinates, so the same weights must give the wide
distribution of the short prefix and the narrow one of the long prefix. In design 0019,
tied weights were 1.5 to 2.6 nats per image worse at the middle sizes of a VAE of
handwritten digits, and equal at the smallest and largest. Separate weights cost
:math:`\sum_i m_i` rows, about twice one linear layer for sizes in powers of two.

Costs and limits
----------------

* Every layer after ``MatryoshkaLinear`` runs once per size: ``g`` times the cost of a
  decoder, in training and when every size is served. Those layers are shared by the
  sizes; one whole decoder per size, built by the user, was 1 to 3 nats per image better
  at every size in design 0019, for ``g`` times the parameters of the decoder.
* Nesting has a price that training longer does not remove. In design 0019 the nested
  VAE was 4 to 10 nats per image behind a VAE trained at each size alone, 8 at the full
  size, after 20 epochs and again after 100, most likely because one encoder serves
  every size. After 20 epochs, at 2 and 4 numbers it was about 100 and 55 nats ahead of
  the plain VAE of 16 numbers cut to its most informative coordinates, at 8 numbers 4
  ahead, and at 16 the plain VAE, uncut, was 8 ahead: the KL term had already pushed
  most of the plain VAE's coordinates to the prior, so a cut to 8 removed little.
* That price belongs to tight codes. On a classifier of MNIST digits whose backbone
  ends in 64 features, the regime of [1]_, the nested model was as accurate as a model
  trained at each size alone from 4 features on, and its NLL matched from 16 features
  on until the models overfit; it overfit somewhat more after 20 epochs, so stop early
  on held-out rows as for any model. At 2 features one start in 3 fell 10 points
  behind.
* Avoid a ReLU right before ``MatryoshkaLinear`` when the smallest size is a few
  features. A feature that is negative before the ReLU for every input is 0 for good:
  no gradient reaches it, and it is lost to every size. In design 0019 one model of 2
  features in 3 lost both after a ReLU and predicted a single class; none did after a
  SiLU.
* The sizes are fixed at construction; a size that was not trained is not a code.

.. figure:: /auto_examples/images/sphx_glr_plot_matryoshka_vae_001.png
   :target: ../auto_examples/plot_matryoshka_vae.html
   :align: center

   One nested VAE against a plain VAE cut to fewer numbers and a plain VAE trained at
   each size (:ref:`sphx_glr_auto_examples_plot_matryoshka_vae.py`).

References
----------

.. [1] A. Kusupati, G. Bhatt, A. Rege, M. Wallingford, A. Sinha, V. Ramanujan,
   W. Howard-Snyder, K. Chen, S. Kakade, P. Jain and A. Farhadi, "Matryoshka
   representation learning", NeurIPS 2022. :arxiv:`2205.13147`
.. [2] O. Rippel, M. A. Gelbart and R. P. Adams, "Learning ordered representations with
   nested dropout", ICML 2014. :arxiv:`1402.0915`
