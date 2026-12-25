"""Small compatibility helpers for cross-version scikit-learn APIs."""

from inspect import signature

from sklearn.linear_model import LogisticRegression


def make_logistic_regression(C, **kwargs):
    """Build LogisticRegression with L2 strength C across sklearn versions."""
    params = signature(LogisticRegression.__init__).parameters
    kwargs = dict(kwargs)
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / float(C)
    else:
        kwargs["C"] = float(C)
    return LogisticRegression(**kwargs)
