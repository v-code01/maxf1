# maxf1

lighteval reports the binary corpus F1 for GLUE MRPC and QQP as the maximum of the two
per-class F1 scores instead of the positive-class F1 the benchmark defines. On these
majority-negative tasks the negative class usually has the higher F1, so the reported number
is the negative-class score: it is inflated, a model that never predicts the positive class
scores as high as a real classifier, and two models can be ranked in the wrong order.

## The code

`src/lighteval/metrics/metrics_corpus.py`, `CorpusLevelF1Score.compute_corpus`, current main:

```python
        # Single f1
        if self.num_classes == 2:
            fscore = sklearn.metrics.f1_score(golds, preds, average=self.average)
            return np.max(fscore)
```

The metric that reaches this branch for MRPC and QQP is configured in
`src/lighteval/metrics/metrics.py` as `CorpusLevelF1Score(None)`, so `average=None`. With
`average=None`, `sklearn.metrics.f1_score` returns the per-class array
`[F1_negative, F1_positive]`. GLUE defines the MRPC and QQP metric as the positive-class F1
(label 1 is paraphrase or duplicate), i.e. `fscore[1]`. `np.max(fscore)` returns the larger of
the two classes. The `macro` and `micro` variants pass a string and get a scalar back, so
`np.max` is a no-op for them; only the `average=None` path that `loglikelihood_f1` uses is
affected.

## What it does

```
inflation: per-class [0.894, 0.564], GLUE 0.564, lighteval 0.894
null model (never predicts positive): GLUE 0.000, lighteval 0.889
ranking: A GLUE 0.632/lite 0.853, B GLUE 0.424/lite 0.886 -> GLUE picks A, lighteval picks B
balanced base case: GLUE 0.500, lighteval 0.500
```

The reported score is the negative-class F1, inflated above the positive-class F1 the
benchmark asks for. A degenerate model that never predicts the positive class has a true
positive-class F1 of zero but is reported at 0.889, so the metric cannot tell a trained model
from one that always answers "not a paraphrase." And because the two classes can be ordered
differently across models, the model that is actually better on the benchmark metric (A, with
the higher positive-class F1) is reported below a worse one (B), flipping the ranking. The
balanced base case confirms the harness: when the two per-class F1 scores are equal, `np.max`
equals the positive-class F1 and the buggy and correct values agree, so the divergence is
exactly the class-imbalance that MRPC and QQP have.

## Scope

Both defects are on current main. `np.max` is not a documented aggregation: the class docstring
lists `average` as "weighted, macro, micro" and the library already exposes `f1_score_macro`
and `f1_score_micro` for those, so the max is a workaround for the array return of
`average=None` that selects the wrong element. The fix is to return `fscore[1]`, the
positive-class F1, for the binary path.

## Layout

- `excerpt.py`: the `np.max` binary branch and the `average=None` config quoted with the flags
  (MIT).
- `f1score.py`: the current-main max-over-classes value, the GLUE positive-class F1, and the
  per-class array.
- `consequence.py`: the inflation, the null model, the ranking flip, and the balanced base case.
- `test_maxf1.py`: lighteval returns the max, GLUE returns the positive class, the inflation is
  upward, the null model scores high, the ranking flips, and the balanced base case matches.

## Reproduce

```
python f1score.py
python consequence.py
python test_maxf1.py
```

The branch and config are quoted from current main; the fix is to index the positive class
(`fscore[1]`) rather than take the max over the per-class F1 array.
