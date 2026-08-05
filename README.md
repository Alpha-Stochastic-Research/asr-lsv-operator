# ASR LSVGuard

## A Projection-Consistent Neural Operator Research Prototype for Local-Stochastic Volatility Calibration

**Alpha Stochastic Research**
Research · Modelling · Analysis · Impact

[ASR website](https://www.asr-lab.online) ·
[Main notebook](notebooks/01_projection_consistent_lsv_operator.ipynb) ·
[Rendered notebook](notebooks/01_projection_consistent_lsv_operator.html) ·
[Methodology](docs/methodology.md) ·
[Limitations](docs/limitations.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)
![Organization](https://img.shields.io/badge/organization-Alpha%20Stochastic%20Research-black)

**Author:** Alpha Kabinet TOURE
**Research organization:** Alpha Stochastic Research
**Version:** 0.1.0
**Date:** 5 August 2026

---

## 1. Project overview

`ASR LSVGuard` is an independent, auditable research implementation inspired
by the paper:

> Xiaozhen Wang, Anaïs Després, Martin Dureau, and Francois Buet-Golfouse,
> **"Amortizing the Calibration Triple: A Projection-Consistent Neural
> Operator for Local-Stochastic Volatility,"** arXiv:2608.01217v1, 2026.

The original paper studies how to replace a repeated local-stochastic
volatility calibration loop with a conditional neural operator. Given a finite
option quote book `Q` and a stochastic-volatility backbone descriptor
`theta`, the operator jointly returns four fields:

```
(Q, theta)  -->  (q, a_D, m, ell^2)
```

where:

- `q = log(I^2)` is log implied variance;
- `a_D` is Dupire local variance;
- `m(t, x) = E[V_t | X_t = x]` is the conditional variance moment;
- `ell` is the LSV leverage function.

The fields are coupled through the Markovian-projection identity:

```
ell^2(t, x) * m(t, x) = a_D(t, x)
```

The central research idea is therefore not merely to predict several surfaces.
It is to learn a **joint calibration operator whose outputs are checked against
the financial identities that define the model**.

---

## 2. What this repository contributes

This repository turns the paper's central mechanism into a transparent,
step-by-step research workflow designed for learning, verification, extension,
and peer review.

It provides:

- forward-normalized Black call pricing and implied-volatility inversion;
- a controlled synthetic implied-volatility family;
- Dupire local variance in log-implied-variance coordinates;
- the division-free Dupire residual;
- a deterministic-variance backbone with an exact leverage benchmark;
- sparse finite bid-ask quote books;
- a permutation-invariant Deep Sets quote encoder;
- a compact multi-head DeepONet;
- quote-fit, no-arbitrage, Dupire, and projection losses;
- independent flux validation;
- governed `ACCEPT / POLISH / REJECT` inference logic;
- an extensive Jupyter notebook written as a complete quantitative-research
  study;
- unit tests, documentation, configuration, and GitHub Actions CI.

### Important scope statement

This is **not** the official code of Wang et al. and it does not claim exact
reproduction of the paper's benchmark tables. The paper's full data-generation
pipeline, production infrastructure, exact training artifacts, and all random
replications are not supplied here. The repository instead provides an
independent educational prototype that reproduces the **mathematical logic and
research design** on a controlled synthetic experiment.

---

## 3. Why LSV calibration is difficult

A local-volatility model can reproduce vanilla option marginals, but it often
produces unrealistic smile dynamics. A stochastic-volatility model produces
richer dynamics, but it does not generally reproduce the observed vanilla
surface exactly. Local-stochastic volatility combines both components:

```
dX_t = -0.5 * ell^2(t, X_t) * V_t * dt  +  ell(t, X_t) * sqrt(V_t) * dW_t
```

For the LSV process to share the same one-dimensional marginals as the Dupire
local-volatility model, Gyongy's projection requires:

```
ell^2(t, x) * E[V_t | X_t = x] = a_D(t, x)
```

The difficulty is circular:

1. leverage requires the conditional moment;
2. the conditional moment must be estimated under the LSV dynamics;
3. those dynamics already contain the unknown leverage.

Classical particle methods therefore solve a sequential McKean–Vlasov fixed
point. This introduces simulation noise, kernel-estimation error, interpolation
choices, and repeated online cost.

The neural-operator approach moves the expensive mapping offline. Online
calibration becomes one operator evaluation, followed by residual diagnostics
and, when necessary, a short conventional correction.

---

## 4. Mathematical core

### 4.1 Forward-normalized Black call

For log-moneyness `k = log(K / F_0(T))`, the normalized call price is:

```
c(T, k) = C(T, F_0(T) * e^k) / (P(0, T) * F_0(T))
```

Under Black's model:

```
c(T, k) = N(d1) - e^k * N(d2)
```

with

```
d1 = -k / (I * sqrt(T)) + 0.5 * I * sqrt(T)
d2 = d1 - I * sqrt(T)
```

### 4.2 Dupire local variance

In log-forward coordinates:

```
a_D(T, k) = 2 * dc/dT  /  (d2c/dk2 - dc/dk)
```

The denominator is related to the risk-neutral density and must remain
positive on the trusted domain.

### 4.3 Log-implied-variance coordinates

Define:

```
b = I^2
q = log(b)
w = T * e^q
```

The butterfly-density factor is:

```
G_q[q] = (1 - k*q_k/2)^2
         + (T*e^q/2) * q_kk
         + (T*e^q/4) * q_k^2
         - (T^2*e^(2q)/16) * q_k^2
```

The Dupire identity becomes:

```
a_D = e^q * (1 + T*q_T) / G_q[q]
```

Instead of dividing during training, the repository uses the residual:

```
R_D(q, a_D) = a_D * G_q[q] - e^q * (1 + T*q_T)
```

The no-static-arbitrage margins monitored in the notebook are:

```
G_q[q] > 0
1 + T*q_T > 0
```

### 4.4 Projection residual

The joint operator is constrained by:

```
R_proj = ell^2 * m - a_D
```

A small endogenous projection residual is not sufficient for validation,
because all three predicted fields can drift together. The notebook therefore
also reports the independent flux score:

```
Flux(ell_hat) = || ell_hat^2 * m_star - a_D_star ||  /  || a_D_star ||
```

---

## 5. Repository structure

```text
asr-lsv-operator/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── docs/
│   ├── limitations.md
│   ├── mathematical-notes.md
│   ├── methodology.md
│   └── reproducibility.md
├── notebooks/
│   └── 01_projection_consistent_lsv_operator.ipynb
├── results/
├── scripts/
│   └── run_demo.py
├── src/asr_lsv_operator/
│   ├── black.py
│   ├── data.py
│   ├── diagnostics.py
│   ├── dupire.py
│   ├── lsv.py
│   ├── neural_operator.py
│   ├── plotting.py
│   └── surfaces.py
├── tests/
├── CITATION.cff
├── LICENSE
├── NOTICE
├── pyproject.toml
└── README.md
```

---

## 6. Installation

### 6.1 Clone the repository

```bash
git clone https://github.com/Alpha-Stochastic-Research/asr-lsv-operator.git
cd asr-lsv-operator
```

### 6.2 Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 6.3 Install the project

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

A Conda environment is also supplied:

```bash
conda env create -f environment.yml
conda activate asr-lsv-operator
```

---

## 7. Run the complete notebook

```bash
jupyter lab notebooks/01_projection_consistent_lsv_operator.ipynb
```

The notebook is the main scientific deliverable. It explains and implements:

1. normalized Black pricing;
2. implied-volatility inversion;
3. synthetic smile construction;
4. finite-difference derivatives;
5. Dupire local variance;
6. butterfly and calendar checks;
7. exact constant-backbone leverage;
8. sparse bid-ask quote books;
9. market-state dataset generation;
10. Deep Sets encoding;
11. multi-head DeepONet construction;
12. structural residual losses;
13. training by market state;
14. held-out evaluation;
15. surface visualization;
16. independent flux scoring;
17. OOD diagnostics;
18. governed inference;
19. limitations and next research steps.

For a quick script-level check:

```bash
python scripts/run_demo.py
```

---

## 8. Research experiment

### Controlled benchmark

The first implementation deliberately uses a deterministic variance backbone:

```
V_t = v_0
```

Therefore:

```
m(t, x) = v_0
```

and the exact leverage is known:

```
ell(t, x) = sqrt(a_D(t, x) / v_0)
```

This removes Monte Carlo noise and allows every stage of the pipeline to be
verified independently before introducing a Heston or rough-volatility
backbone.

### Synthetic states

Each market state varies:

- implied-volatility level;
- term slope;
- skew;
- curvature;
- deterministic backbone variance `v_0`.

States are accepted only when the full research grid satisfies positive
butterfly and calendar margins and finite positive local variance.

### Split discipline

Training and test splits are performed by **market state**, not by individual
`(T, k)` nodes. Splitting nodes from the same surface across train and test
would create severe information leakage.

---

## 9. Neural-operator architecture

The quote book is encoded as an unordered set:

```
z_i = (T_i, k_i, c_i_bid, c_i_ask, omega_i)
```

A Deep Sets representation is used:

```
s_Q = sum_i( alpha_i * phi_Q(z_i) )
alpha_i = omega_i / sum_j(omega_j)
```

The quote representation is combined with the backbone descriptor `theta`.
Four branch-trunk heads return:

```
q, a_D, m, ell^2
```

The compact training objective is:

```
L = L_sup + lambda_Q*L_quote + lambda_A*L_arb + lambda_D*L_Dupire + lambda_P*L_proj
```

The notebook keeps supervised labels because its purpose is to validate the
joint architecture on a small controlled dataset. A larger research version
can anneal teacher supervision and increase the weight of structural
residuals.

---

## 10. Governed inference

Every prediction should be accompanied by diagnostics. The notebook constructs
an educational diagnostic vector containing:

- quote distance;
- minimum butterfly margin;
- minimum calendar margin;
- normalized Dupire residual;
- normalized projection residual;
- OOD distance.

The prediction is then routed to one of three states:

| Decision | Interpretation |
|---|---|
| `ACCEPT` | Residuals and margins pass the frozen validation thresholds. |
| `POLISH` | The marginal chart is admissible, but projection consistency requires a short conventional correction. |
| `REJECT` | The output is not certified for use under the current thresholds. |

The supplied thresholds are illustrative. Production thresholds require
rolling historical validation, selective-risk analysis, independent pricing
checks, and governance approval.

---

## 11. Tests

Run the complete test suite:

```bash
pytest
```

The tests verify:

- normalized Black inversion;
- flat-volatility Dupire recovery;
- positivity margins on a controlled surface;
- the exact constant-backbone projection identity;
- the `ACCEPT / POLISH / REJECT` routing logic.

Lint the project:

```bash
ruff check src tests scripts
```

---

## 12. Expected extensions

The repository is structured for the following research sequence.

### Phase 1 — deterministic benchmark

Completed in version 0.1.0:

- smooth synthetic quotes;
- exact Dupire field;
- exact constant-backbone leverage;
- compact projection-consistent operator.

### Phase 2 — particle Heston-LSV labels

Add:

```
dV_t = kappa*(v_bar - V_t)*dt + xi*sqrt(V_t)*dB_t
d<W,B>_t = rho * dt
```

Estimate:

```
m_hat(t, x) = sum_i( V_t_i * K_h(X_t_i - x) )  /  sum_i( K_h(X_t_i - x) )
```

and iterate:

```
ell_hat^2(t, x) = a_D(t, x) / m_hat(t, x)
```

### Phase 3 — historical rolling books

Add real, licensed option data with:

- timestamped bid-ask quotes;
- forward and discount reconstruction;
- cleaning conventions;
- rolling train/validation/test windows;
- market-regime labels;
- stress and OOD evaluation.

### Phase 4 — exotic validation

Compare the learned dynamics on:

- forward-start options;
- cliquets;
- barriers;
- path-dependent portfolios;
- Greeks and scenario stability.

### Phase 5 — selective risk and production governance

Estimate the error-coverage curve:

```
R(tau) = E[E | C in A_tau]
C(tau) = P(C in A_tau)
```

then freeze thresholds before the final test period.

---

## 13. Limitations

The current version has deliberate restrictions:

- the principal dataset is synthetic;
- the backbone variance is deterministic;
- there is no McKean–Vlasov particle solver yet;
- there is no historical option-book validation;
- the neural network is intentionally small;
- the notebook does not reproduce the paper's published latency or accuracy
  table;
- the governed thresholds are demonstrations rather than calibrated confidence
  certificates;
- no production pricing or risk claim is made.

See [`docs/limitations.md`](docs/limitations.md) for the complete statement.

---

## 14. Reproducibility

The default random seed is:

```text
20260805
```

The repository records:

- package dependencies;
- configuration values;
- synthetic parameter ranges;
- train/test split logic;
- model architecture;
- loss weights;
- evaluation metrics;
- known limitations.

Hardware-dependent results, especially neural-network training times, should be
reported with device, precision, thread count, batch size, and software
versions.

---

## 15. Scientific attribution

When using this repository, cite both the software and the original paper.
GitHub can generate the software citation directly from `CITATION.cff`.

### Original methodological source

```bibtex
@article{wang2026amortizing,
  title   = {Amortizing the Calibration Triple: A Projection-Consistent
             Neural Operator for Local-Stochastic Volatility},
  author  = {Wang, Xiaozhen and Despr\'{e}s, Ana\"{i}s and Dureau, Martin and
             Buet-Golfouse, Francois},
  journal = {arXiv preprint arXiv:2608.01217},
  year    = {2026}
}
```

### ASR software

```bibtex
@software{toure2026asrlsvguard,
  author       = {Alpha Kabinet TOURE},
  title        = {ASR LSVGuard: A Projection-Consistent Neural Operator
                  Research Prototype},
  organization = {Alpha Stochastic Research},
  version      = {0.1.0},
  year         = {2026},
  url          = {https://github.com/Alpha-Stochastic-Research/asr-lsv-operator}
}
```

---

## 16. License

The code is released under the MIT License. See [`LICENSE`](LICENSE).

The original paper and any external datasets remain subject to their own
licenses and terms. This repository does not transfer rights over third-party
material.

---

## 17. Contact

**Alpha Kabinet TOURE**
Founder & Researcher
**Alpha Stochastic Research**
Website: https://www.asr-lab.online
Email: research@asr-lab.online

---

**Alpha Stochastic Research**
Building auditable and reproducible quantitative-finance research.
