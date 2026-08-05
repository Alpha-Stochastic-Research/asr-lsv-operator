from asr_lsv_operator.diagnostics import governed_decision


def test_accept_decision() -> None:
    assert governed_decision(
        quote_rmse=0.001,
        butterfly_margin=0.20,
        calendar_margin=0.30,
        dupire_residual=0.01,
        projection_residual=0.02,
        ood_distance=1.0,
    ) == "ACCEPT"


def test_polish_decision() -> None:
    assert governed_decision(
        quote_rmse=0.001,
        butterfly_margin=0.20,
        calendar_margin=0.30,
        dupire_residual=0.01,
        projection_residual=0.10,
        ood_distance=1.0,
    ) == "POLISH"


def test_reject_decision() -> None:
    assert governed_decision(
        quote_rmse=0.001,
        butterfly_margin=-0.01,
        calendar_margin=0.30,
        dupire_residual=0.01,
        projection_residual=0.02,
        ood_distance=1.0,
    ) == "REJECT"
