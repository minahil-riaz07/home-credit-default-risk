"""Phase 2: EDA helper functions."""
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns


def class_imbalance_summary(y):
    """Return class distribution and ROC-AUC justification."""
    vc = y.value_counts(normalize=True)
    return {
        'class_0': vc.get(0, 0),
        'class_1': vc.get(1, 0)
    }


def top_correlations(X, y, n=10):
    """Top n positive and negative correlations with y."""
    corrs = X.corrwith(y).sort_values(ascending=False)
    return corrs.head(n), corrs.tail(n)


def chi_square_test(X, col, y):
    """Chi-square test for categorical vs target. Returns (p_value, cramers_v)."""
    ct = pd.crosstab(X[col], y)
    chi2, p_val, dof, expected = chi2_contingency(ct)
    n = len(X)
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else np.nan
    return p_val, cramers_v


def mann_whitney_test(X, col, y):
    """Mann-Whitney U test for numeric vs target. Returns (p_value, rank_biserial)."""
    class_0 = X.loc[y == 0, col].dropna()
    class_1 = X.loc[y == 1, col].dropna()
    if len(class_0) > 0 and len(class_1) > 0:
        stat, p_val = mannwhitneyu(class_0, class_1)
        # Rank-biserial correlation: r = 1 - (2*U) / (n0 * n1)
        n0, n1 = len(class_0), len(class_1)
        rank_biserial = 1 - (2 * stat) / (n0 * n1)
        return p_val, abs(rank_biserial)
    return np.nan, np.nan


def default_rate_by_category(X, col, y):
    """Default rate (% with y=1) by category."""
    return X.groupby(col)[col].size().to_frame(name='count').join(
        y.groupby(X[col]).mean().to_frame(name='default_rate') * 100
    ).sort_values('default_rate', ascending=False)
