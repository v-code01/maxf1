"""The lighteval binary corpus-F1 computation, quoted from the source.

lighteval (HuggingFace), MIT. File src/lighteval/metrics/metrics_corpus.py, class
CorpusLevelF1Score, method compute_corpus, current main.

For a binary task the score is computed as:

    def compute_corpus(self, items):
        golds = [i.golds for i in items]
        preds = [i.preds for i in items]
        # Single f1
        if self.num_classes == 2:
            fscore = sklearn.metrics.f1_score(golds, preds, average=self.average)
            return np.max(fscore)

The metric that reaches this branch for GLUE MRPC and QQP is configured in
src/lighteval/metrics/metrics.py as:

    loglikelihood_f1 = CorpusLevelMetric(..., corpus_level_fn=CorpusLevelF1Score(None))

so average is None. With average=None, sklearn.metrics.f1_score returns the per-class array
[F1_negative, F1_positive]. GLUE defines the MRPC and QQP metric as the positive-class F1
(label 1 is paraphrase or duplicate), i.e. fscore[1]. The code returns np.max instead, the
larger of the two classes. The class docstring lists average as "weighted, macro, micro" and
documents no max-over-classes semantics; the macro and micro variants pass a string and get a
scalar back, so np.max is a no-op for them and only the None path is affected.
"""

# The binary branch returns np.max over the per-class F1 array.
BINARY_F1_RETURNS_MAX_OVER_CLASSES = True

# The GLUE metric that hits this branch is configured with average=None (per-class array).
LOGLIKELIHOOD_F1_USES_AVERAGE_NONE = True
