import pytest

from dsal.calibration import binary_brier_loss, binary_log_loss, equal_width_ece


def test_binary_losses_handle_exact_probability_endpoints():
    assert binary_brier_loss(0.0, 0) == 0.0
    assert binary_brier_loss(1.0, 1) == 0.0
    assert binary_log_loss(0.0, 0) == 0.0
    assert binary_log_loss(1.0, 1) == 0.0
    assert binary_log_loss(0.0, 1) > 30
    assert binary_log_loss(1.0, 0) > 30


@pytest.mark.parametrize("loss", [binary_brier_loss, binary_log_loss])
@pytest.mark.parametrize(
    "probability",
    [True, -0.01, 1.01, float("nan"), float("inf"), 10**400, "0.5"],
)
def test_binary_losses_reject_invalid_probabilities(loss, probability):
    with pytest.raises(ValueError, match="probability"):
        loss(probability, 1)


@pytest.mark.parametrize("loss", [binary_brier_loss, binary_log_loss])
@pytest.mark.parametrize("outcome", [True, -1, 2, 1.0])
def test_binary_losses_reject_invalid_outcomes(loss, outcome):
    with pytest.raises(ValueError, match="outcome must be integer 0 or 1"):
        loss(0.5, outcome)


def test_equal_width_ece_includes_lower_edges_and_probability_one():
    ece, bins = equal_width_ece([0.0, 0.1, 1.0], [0, 1, 1], include_empty=True)

    assert len(bins) == 10
    assert ece == pytest.approx(0.3)
    assert bins[0] == {
        "lower": 0.0,
        "upper": 0.1,
        "count": 1,
        "confidence": 0.0,
        "accuracy": 0.0,
    }
    assert bins[1]["count"] == 1
    assert bins[1]["accuracy"] == 1.0
    assert bins[9]["count"] == 1
    assert bins[9]["confidence"] == 1.0


def test_equal_width_ece_can_return_all_empty_bins():
    ece, bins = equal_width_ece([], [], bins=4, include_empty=True)

    assert ece is None
    assert len(bins) == 4
    assert all(row["count"] == 0 and row["confidence"] is None for row in bins)


@pytest.mark.parametrize(
    ("probabilities", "outcomes", "bins", "message"),
    [
        ([0.5], [], 10, "equal lengths"),
        ([True], [1], 10, "finite numbers"),
        ([10**400], [1], 10, "finite numbers"),
        ([1.1], [1], 10, "finite numbers"),
        ([float("nan")], [1], 10, "finite numbers"),
        ([0.5], [True], 10, "integer 0 or 1"),
        ([0.5], [1], 0, "positive integer"),
    ],
)
def test_equal_width_ece_rejects_invalid_values(probabilities, outcomes, bins, message):
    with pytest.raises(ValueError, match=message):
        equal_width_ece(probabilities, outcomes, bins)
