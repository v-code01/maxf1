"""The consequences: inflated F1, a null model that scores high, and flipped rankings.

On MRPC and QQP the negative class is the majority, so its F1 is usually the larger of the
two, and np.max reports it in place of the positive-class F1 the benchmark asks for. The score
is inflated, a degenerate model that never predicts the positive class scores as high as a real
one, and two models can be ranked in the wrong order.
"""
from __future__ import annotations

from f1score import lighteval_binary_f1, glue_f1, per_class_f1


def inflation():
    golds = [1] * 20 + [0] * 80
    preds = [1] * 11 + [0] * 9 + [1] * 8 + [0] * 72
    return {"per_class": per_class_f1(golds, preds),
            "glue": glue_f1(golds, preds),
            "lighteval": lighteval_binary_f1(golds, preds)}


def null_model():
    """A model that never predicts the positive class has true F1 0 but scores high."""
    golds = [1] * 20 + [0] * 80
    preds = [0] * 100
    return {"glue": glue_f1(golds, preds), "lighteval": lighteval_binary_f1(golds, preds)}


def ranking_flip():
    """Model A is better at the actual task (positive-class F1) but lighteval prefers B."""
    golds = [1] * 25 + [0] * 75
    a_preds = [1] * 18 + [0] * 7 + [1] * 14 + [0] * 61
    b_preds = [1] * 7 + [0] * 18 + [1] * 1 + [0] * 74
    a = {"glue": glue_f1(golds, a_preds), "lighteval": lighteval_binary_f1(golds, a_preds)}
    b = {"glue": glue_f1(golds, b_preds), "lighteval": lighteval_binary_f1(golds, b_preds)}
    return {"A": a, "B": b,
            "glue_winner": "A" if a["glue"] > b["glue"] else "B",
            "lighteval_winner": "A" if a["lighteval"] > b["lighteval"] else "B"}


def balanced_base_case():
    """When the two per-class F1s are equal, np.max equals the positive-class F1."""
    golds = [1, 1, 1, 1, 0, 0, 0, 0]
    preds = [1, 1, 0, 0, 1, 1, 0, 0]
    return {"glue": glue_f1(golds, preds), "lighteval": lighteval_binary_f1(golds, preds)}


if __name__ == "__main__":
    r = inflation()
    print(f"inflation: per-class {[round(x,3) for x in r['per_class']]}, "
          f"GLUE {r['glue']:.3f}, lighteval {r['lighteval']:.3f}")
    n = null_model()
    print(f"null model (never predicts positive): GLUE {n['glue']:.3f}, lighteval {n['lighteval']:.3f}")
    f = ranking_flip()
    print(f"ranking: A GLUE {f['A']['glue']:.3f}/lite {f['A']['lighteval']:.3f}, "
          f"B GLUE {f['B']['glue']:.3f}/lite {f['B']['lighteval']:.3f} -> "
          f"GLUE picks {f['glue_winner']}, lighteval picks {f['lighteval_winner']}")
    b = balanced_base_case()
    print(f"balanced base case: GLUE {b['glue']:.3f}, lighteval {b['lighteval']:.3f}")
