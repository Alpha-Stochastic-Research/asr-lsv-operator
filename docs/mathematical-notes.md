# Mathematical notes

## Normalized call surface

Let

\[
X_t=\log\frac{S_t}{F_0(t)},
\qquad
k=\log\frac{K}{F_0(T)}.
\]

The normalized call is

\[
c(T,k)=\mathbb E[(e^{X_T}-e^k)^+].
\]

Log-strike differentiation yields

\[
\Gamma_c=c_{kk}-c_k=e^k r(T,k),
\]

where \(r(T,\cdot)\) is the density of \(X_T\).

## Local-volatility generator

The log-forward local-volatility process is

\[
dX_t=-\frac12a_D(t,X_t)dt+\sqrt{a_D(t,X_t)}dW_t.
\]

Its option-price equation is

\[
c_T=\frac12a_D(c_{kk}-c_k).
\]

## Gatheral density factor

With \(w=Te^q\),

\[
G_q[q]
=
\left(1-\frac{kq_k}{2}\right)^2
+\frac{Te^q}{2}q_{kk}
+\frac{Te^q}{4}q_k^2
-\frac{T^2e^{2q}}{16}q_k^2.
\]

This repository verifies the formula numerically by comparing the resulting
local variance with the flat-volatility special case.

## Flat-volatility test

For constant implied volatility \(I(T,k)=\sigma\),

\[
q_T=q_k=q_{kk}=0,
\qquad
G_q[q]=1,
\qquad
 a_D=\sigma^2.
\]

This is the first deterministic unit test for the Dupire module.

## Constant-backbone projection

For \(V_t=v_0\),

\[
m(t,x)=\mathbb E[V_t\mid X_t=x]=v_0.
\]

Therefore,

\[
\ell^2(t,x)=\frac{a_D(t,x)}{v_0}.
\]

The projection residual must be zero up to floating-point error.
