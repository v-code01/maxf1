"""Tests: lighteval binary corpus F1 returns max-over-classes, not the GLUE positive-class F1."""
from f1score import lighteval_binary_f1, glue_f1, per_class_f1
from consequence import inflation, null_model, ranking_flip, balanced_base_case
from excerpt import (BINARY_F1_RETURNS_MAX_OVER_CLASSES,
                     LOGLIKELIHOOD_F1_USES_AVERAGE_NONE)


def test_lighteval_returns_max_of_per_class():
    golds = [1] * 20 + [0] * 80
    preds = [1] * 11 + [0] * 9 + [1] * 8 + [0] * 72
    assert lighteval_binary_f1(golds, preds) == max(per_class_f1(golds, preds))


def test_glue_is_positive_class():
    golds = [1] * 20 + [0] * 80
    preds = [1] * 11 + [0] * 9 + [1] * 8 + [0] * 72
    assert glue_f1(golds, preds) == per_class_f1(golds, preds)[1]


def test_inflation_upward():
    r = inflation()
    # negative-class F1 is the larger; lighteval reports it above the GLUE positive-class F1
    assert r["lighteval"] > r["glue"]
    assert abs(r["lighteval"] - max(r["per_class"])) < 1e-12
    assert abs(r["glue"] - r["per_class"][1]) < 1e-12


def test_null_model_scores_high():
    n = null_model()
    assert n["glue"] == 0.0                    # never predicts positive -> true F1 zero
    assert n["lighteval"] > 0.8                # but lighteval reports the negative-class F1


def test_ranking_flips():
    f = ranking_flip()
    # A is the better model by the real GLUE metric, B by lighteval
    assert f["A"]["glue"] > f["B"]["glue"]
    assert f["A"]["lighteval"] < f["B"]["lighteval"]
    assert f["glue_winner"] == "A" and f["lighteval_winner"] == "B"


def test_balanced_base_case_matches():
    b = balanced_base_case()
    assert abs(b["lighteval"] - b["glue"]) < 1e-12


def test_excerpt_flags():
    assert BINARY_F1_RETURNS_MAX_OVER_CLASSES is True
    assert LOGLIKELIHOOD_F1_USES_AVERAGE_NONE is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
