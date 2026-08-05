# Methodology

## 1. Research question

Can a joint neural operator learn the implied-volatility chart, Dupire local
variance, conditional variance moment, and LSV leverage while preserving the
structural identities that connect those fields?

## 2. Controlled research design

Version 0.1.0 uses a deterministic variance backbone. This gives an exact
projection benchmark and isolates errors caused by:

- quote encoding;
- coordinate differentiation;
- Dupire reconstruction;
- multi-field approximation;
- structural residual coupling.

The stochastic fixed-point problem is intentionally postponed until the
controlled pipeline has passed deterministic verification.

## 3. Data-generating process

A market state contains a smooth implied-volatility surface

\[
I(T,k)
=
\sigma_0
+\beta_T(1-e^{-T})
+\beta_k k e^{-0.3T}
+\beta_{kk}\frac{k^2}{1+0.5T}.
\]

Parameters are sampled from bounded ranges. A state is retained only if its
computed fields satisfy:

- finite positive local variance;
- a positive butterfly margin;
- a positive calendar margin;
- bounded local variance over the full grid.

A sparse bid-ask quote book is then sampled from the retained surface.

## 4. Target fields

The targets are:

\[
q=\log I^2,
\qquad
 a_D=\frac{e^q(1+Tq_T)}{G_q[q]},
\qquad
 m=v_0,
\qquad
 \ell^2=\frac{a_D}{m}.
\]

## 5. Neural operator

The quote book is encoded with a weighted Deep Sets map. The pooled quote
state is concatenated with the backbone descriptor and decoded by four
DeepONet heads.

The network uses smooth activations so that automatic differentiation can
produce \(q_T\), \(q_k\), and \(q_{kk}\).

## 6. Objective

The training objective combines:

- supervised field losses;
- bid-ask interval distance;
- butterfly and calendar penalties;
- the division-free Dupire residual;
- the projection residual.

Loss magnitudes are normalized where necessary to reduce unit imbalance.

## 7. Evaluation

The test split is made by complete market state. Reported metrics include:

- implied-volatility RMSE in basis points;
- local-variance RMSE;
- conditional-moment RMSE;
- leverage RMSE;
- normalized Dupire residual;
- normalized projection residual;
- independent flux error;
- observed no-arbitrage violations.

## 8. Claim discipline

A low residual is evidence of internal consistency under the evaluated grid.
It is not a universal proof of model correctness. Production claims require
historical rolling books, independent solvers, uncertainty intervals, and
frozen validation thresholds.
