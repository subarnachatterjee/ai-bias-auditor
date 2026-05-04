# tests/test_engine.py
import numpy as np
import pytest
from auditor.engine import BiasEngine, GroupMetrics


class TestGroupMetrics:

    def test_positive_rate_zero_division(self):
        gm = GroupMetrics("empty", n_total=0, n_positive_pred=0, n_positive_actual=0)
        assert gm.positive_rate == 0.0

    def test_tpr_calculation(self):
        gm = GroupMetrics("g1", 100, 60, 50, tp=45, fp=15, tn=35, fn=5)
        assert gm.tpr == pytest.approx(45 / 50)

    def test_fpr_calculation(self):
        gm = GroupMetrics("g1", 100, 60, 50, tp=45, fp=15, tn=35, fn=5)
        assert gm.fpr == pytest.approx(15 / 50)


class TestBiasEngine:

    @pytest.fixture
    def engine(self):
        return BiasEngine(dpd_threshold=0.1, dir_threshold=0.8, eod_threshold=0.1)

    @pytest.fixture
    def biased_data(self):
        rng = np.random.default_rng(0)
        n = 500
        gender = np.array(["male"] * (n // 2) + ["female"] * (n // 2))
        y_true = rng.integers(0, 2, n)
        # Males get 70% positive rate, females 40%
        probs = np.where(gender == "male", 0.70, 0.40)
        y_pred = (rng.random(n) < probs).astype(int)
        return y_pred, y_true, gender

    def test_audit_returns_result(self, engine, biased_data):
        y_pred, y_true, gender = biased_data
        result = engine.audit(y_pred, y_true, gender, axis_name="gender")
        assert result.axis == "gender"
        assert "male" in result.group_metrics
        assert "female" in result.group_metrics

    def test_biased_data_flags_dpd(self, engine, biased_data):
        y_pred, y_true, gender = biased_data
        result = engine.audit(y_pred, y_true, gender, axis_name="gender")
        flag_types = [f.split(":")[0] for f in result.flags]
        assert "DEMOGRAPHIC_PARITY_VIOLATED" in flag_types

    def test_fair_data_no_flags(self, engine):
        rng = np.random.default_rng(1)
        n = 1000
        gender = np.array(["male"] * 500 + ["female"] * 500)
        y_true = rng.integers(0, 2, n)
        y_pred = (rng.random(n) < 0.55).astype(int)  # same rate for all
        result = engine.audit(y_pred, y_true, gender, axis_name="gender")
        assert result.severity == "low"

    def test_input_validation_length_mismatch(self, engine):
        with pytest.raises(ValueError, match="Length mismatch"):
            engine.audit(
                np.array([0, 1, 0]),
                np.array([1, 0]),
                np.array(["a", "b", "a"]),
                axis_name="test",
            )

    def test_input_validation_non_binary(self, engine):
        with pytest.raises(ValueError, match="binary"):
            engine.audit(
                np.array([0, 1, 2]),
                np.array([0, 1, 1]),
                np.array(["a", "b", "a"]),
                axis_name="test",
            )

    def test_disparate_impact_ratio_correct(self, engine, biased_data):
        y_pred, y_true, gender = biased_data
        result = engine.audit(y_pred, y_true, gender, axis_name="gender", privileged_group="male")
        male_rate  = result.group_metrics["male"].positive_rate
        female_rate = result.group_metrics["female"].positive_rate
        expected_dir = female_rate / male_rate
        assert result.disparate_impact_ratio == pytest.approx(expected_dir, abs=0.01)
