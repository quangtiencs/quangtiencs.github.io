``kleros.layers``
=================

.. automodule:: kleros.layers
   :no-members:

Distribution heads
------------------

.. currentmodule:: kleros.layers

.. autosummary::
   :toctree: generated
   :nosignatures:

   IndependentNormal
   IndependentLaplace
   IndependentLogistic
   IndependentGumbel
   IndependentCauchy
   IndependentAsymmetricLaplace
   IndependentJohnsonSU
   IndependentSplineQuantile
   IndependentRationalQuadraticSpline
   IndependentHistogram
   IndependentBernoulli
   IndependentCategorical
   AnyOrderCategorical
   IndependentOrdinalLogistic
   IndependentBinomial
   IndependentBetaBinomial
   IndependentTruncatedNormal
   IndependentCensoredNormal
   IndependentHurdleLogNormal
   IndependentHurdleGamma
   IndependentTweedie
   IndependentZeroInflatedPoisson
   IndependentZeroInflatedNegativeBinomial
   MultivariateNormalTriL
   MultivariateNormalLowRank
   MultivariateStudentTTriL
   MultivariateStudentTLowRank
   GaussianCopulaLowRank
   StudentTCopulaLowRank
   MixtureMultivariateNormalDiag
   EnsembleAverageDistribution
   Dirichlet
   IndependentLogNormal
   IndependentWeibull
   IndependentLevy
   IndependentLogLogistic
   IndependentDagum
   IndependentVonMises
   VonMisesFisher
   PowerSpherical
   IndependentGamma
   IndependentBeta
   IndependentKumaraswamy
   IndependentPoisson
   IndependentNegativeBinomial
   IndependentStudentT
   IndependentStudentTLearnedDf
   IndependentStable
   IndependentSkewStudentT
   IndependentDiscreteLaplace
   IndependentRightCensoredWeibull
   IndependentRightCensoredLogNormal
   IndependentZeroOneInflatedBeta
   Wishart
   InverseWishart
   IndependentMixtureNormal
   IndependentMixtureLaplace
   IndependentMixtureLogistic
   IndependentMixtureDiscretizedLogistic
   IndependentMixtureLogNormal
   IndependentMixtureStudentT

Bayesian modules
----------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   BayesianLinear
   BayesianConv1d
   BayesianConv2d
   BayesianEmbedding

Spectral and almost-orthogonal layers
-------------------------------------

Drop-in layers whose Lipschitz constant is at most ``coeff``. See :ref:`spectral`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   SpectralLinear
   SpectralConv1d
   SpectralConv2d
   SpectralBatchNorm1d
   SpectralBatchNorm2d
   AOLLinear
   AOLConv1d
   AOLConv2d

Numerical embeddings
--------------------

Layers that map each numerical feature to a vector before the backbone. See
:ref:`numerical-embeddings`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   LinearEmbeddings
   LinearReLUEmbeddings
   PeriodicEmbeddings
   PiecewiseLinearEncoding
   PiecewiseLinearEmbeddings

Random features
---------------

Layers whose output is a fixed random map of their input, such that inner products of
outputs estimate a kernel. See :ref:`random-features`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   RandomFourierFeatures

Ensemble layers
---------------

A backbone that holds an ensemble of MLPs, the output layer of each member, and the
pruning of members after training. See :ref:`tabm`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   TabMBackbone
   LinearEnsemble
   select_members_

Nested features
---------------

A linear layer whose nested input prefixes each give an output, so that its input can be
cut to a smaller size after training. See :ref:`matryoshka`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   MatryoshkaLinear

Last-layer heads
----------------

Heads that own a Bayesian last layer: their input is the features, and their forward pass
integrates over the posterior of their weights. See :ref:`last-layer`, and
:ref:`sparse-gp` for the Gaussian-process heads and their OOD score.

.. autosummary::
   :toctree: generated
   :nosignatures:

   VariationalRegressionNormal
   VariationalRegressionStudentT
   VariationalDiscriminativeClassificationCategorical
   VariationalGenerativeClassificationCategorical
   SparseGPRegressionNormal
   SparseGPClassificationCategorical

Base classes
------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   DistributionHead
   ParamSpec
   BayesianModule
