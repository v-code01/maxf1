"""The binary corpus F1 as lighteval computes it, and as GLUE defines it.

lighteval_binary_f1 is the exact operative logic of compute_corpus for the binary,
average=None path: sklearn returns the per-class array and the code returns its max. glue_f1
is the metric GLUE MRPC and QQP actually report: the positive-class (label 1) F1, which is
what sklearn returns by default with average='binary'.
"""
from __future__ import annotations

import numpy as np
import sklearn.metrics as skm


def lighteval_binary_f1(golds, preds):
    """The current-main logic: max over the per-class F1 array (metrics_corpus.py:102-103)."""
    fscore = skm.f1_score(golds, preds, average=None)
    return float(np.max(fscore))


def glue_f1(golds, preds):
    """The GLUE MRPC/QQP metric: positive-class F1 (average='binary', pos_label=1)."""
    return float(skm.f1_score(golds, preds))


def per_class_f1(golds, preds):
    """The full [F1_negative, F1_positive] array, for inspection."""
    return [float(x) for x in skm.f1_score(golds, preds, average=None)]


if __name__ == "__main__":
    golds = [1] * 20 + [0] * 80
    preds = [1] * 11 + [0] * 9 + [1] * 8 + [0] * 72
    print("per-class [neg, pos] =", np.round(per_class_f1(golds, preds), 3))
    print("GLUE positive-class  =", round(glue_f1(golds, preds), 3))
    print("lighteval np.max     =", round(lighteval_binary_f1(golds, preds), 3))
