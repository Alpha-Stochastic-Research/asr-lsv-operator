# Limitations and risk statement

## Scientific limitations

1. The default data are synthetic.
2. The variance backbone is deterministic.
3. The repository does not yet solve a McKean–Vlasov fixed point.
4. The synthetic smile family is a controlled benchmark, not a production
   arbitrage-free parameterization.
5. The neural architecture is intentionally small.
6. The notebook uses a limited number of market states for practical runtime.
7. No exotic payoff solver is included in version 0.1.0.
8. No confidence interval is attached to neural-network errors.
9. The OOD diagnostic is illustrative and not a calibrated certificate.
10. Numerical differentiation near boundaries is less reliable than in the
    trusted interior.

## Reproduction limitations

This repository is not the original authors' source code. It cannot reproduce
unpublished implementation details, datasets, hardware configurations, or
random replications. Any comparison with the paper must therefore distinguish:

- conceptual reproduction;
- numerical reproduction;
- independent extension.

Version 0.1.0 is a conceptual and computational prototype.

## Financial-use warning

The project is not investment advice and is not approved for trading,
valuation, regulatory capital, model-risk management, or client reporting.
Any production use requires independent validation, legal review, data-license
review, numerical benchmarking, and formal governance.
