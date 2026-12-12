"""Model building and fitting functions."""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import LOGISTIC_C_VALUES, RANDOM_STATE, RF_MAX_DEPTH, RF_N_ESTIMATORS
from features import get_feature_groups
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, TargetEncoder


def get_preprocessor(X):
    """Build an unfitted preprocessor for numeric and categorical features."""
    numeric_features, low_card_cats, high_card_cats = get_feature_groups(X)

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler()),
    ])
    low_card_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    high_card_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("target_encoder", TargetEncoder(random_state=RANDOM_STATE)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("low_cat", low_card_transformer, low_card_cats),
            ("high_cat", high_card_transformer, high_card_cats),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_features, low_card_cats, high_card_cats


def build_pipeline(preprocessor, model):
    """Build a pipeline with the preprocessor fitted inside cross-validation."""
    if isinstance(model, LogisticRegression):
        model_name = "logistic"
    elif isinstance(model, LinearRegression):
        model_name = "linear"
    elif isinstance(model, DecisionTreeClassifier):
        model_name = "tree"
    elif isinstance(model, RandomForestClassifier):
        model_name = "rf"
    else:
        model_name = "model"

    return Pipeline([
        ("preprocessor", preprocessor),
        (model_name, model),
    ])


def _get_preprocessor(X_train, preprocessor):
    if preprocessor is not None:
        return preprocessor
    return get_preprocessor(X_train)[0]


def _get_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def _search_scores(search, best_index):
    scores = np.array([
        search.cv_results_[f"split{fold}_test_score"][best_index]
        for fold in range(search.n_splits_)
    ])
    return {
        "test_roc_auc": scores,
        "mean_test_roc_auc": scores.mean(),
        "std_test_roc_auc": scores.std(),
    }


def fit_ols(X_train, y_train, preprocessor=None):
    """Fit ordinary least squares and return predictions and residuals."""
    pipeline = build_pipeline(
        _get_preprocessor(X_train, preprocessor),
        LinearRegression(),
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_train)
    residuals = y_train - y_pred

    return {
        "model": pipeline,
        "y_pred": y_pred,
        "residuals": residuals,
        "n_below_0": int((y_pred < 0).sum()),
        "n_above_1": int((y_pred > 1).sum()),
        "pct_below_0": 100 * (y_pred < 0).mean(),
        "pct_above_1": 100 * (y_pred > 1).mean(),
    }


def fit_logistic(X_train, y_train, preprocessor=None, penalty="l2", C_grid=None):
    """Tune and fit logistic regression using five-fold ROC-AUC."""
    if penalty not in (None, "l1", "l2"):
        raise ValueError("penalty must be None, 'l1', or 'l2'")

    model = LogisticRegression(
        penalty=penalty,
        C=1.0,
        solver="saga",
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline(_get_preprocessor(X_train, preprocessor), model)

    if penalty is None:
        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=_get_cv(),
            scoring="roc_auc",
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        return {"model": pipeline, "cv_results": cv_results}

    if C_grid is None:
        C_grid = LOGISTIC_C_VALUES
        if penalty == "l1":
            C_grid = [value for value in C_grid if value < 1]

    model_name = pipeline.steps[-1][0]
    search = GridSearchCV(
        pipeline,
        {f"{model_name}__C": C_grid},
        cv=_get_cv(),
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return {
        "model": search.best_estimator_,
        "cv_results": _search_scores(search, search.best_index_),
        "best_params": search.best_params_,
    }


def fit_tree(
    X_train,
    y_train,
    preprocessor=None,
    max_depth_grid=(3, 5, 8),
    min_samples_leaf_grid=(1,),
):
    """Tune and fit a decision tree using five-fold ROC-AUC."""
    pipeline = build_pipeline(
        _get_preprocessor(X_train, preprocessor),
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
    )
    model_name = pipeline.steps[-1][0]
    search = GridSearchCV(
        pipeline,
        {
            f"{model_name}__max_depth": list(max_depth_grid),
            f"{model_name}__min_samples_leaf": list(min_samples_leaf_grid),
        },
        cv=_get_cv(),
        scoring="roc_auc",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return {
        "model": search.best_estimator_,
        "cv_results": _search_scores(search, search.best_index_),
        "best_params": search.best_params_,
    }


def fit_forest(
    X_train,
    y_train,
    preprocessor=None,
    max_depth_grid=(8, 12),
    n_estimators_grid=(100,),
    min_samples_leaf_grid=(1,),
):
    """Tune a forest on a stratified 20% subsample, then refit on all training data."""
    X_sample, _, y_sample, _ = train_test_split(
        X_train,
        y_train,
        train_size=0.2,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline(
        _get_preprocessor(X_train, preprocessor),
        RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    )
    model_name = pipeline.steps[-1][0]
    search = GridSearchCV(
        pipeline,
        {
            f"{model_name}__max_depth": list(max_depth_grid),
            f"{model_name}__n_estimators": list(n_estimators_grid),
            f"{model_name}__min_samples_leaf": list(min_samples_leaf_grid),
        },
        cv=_get_cv(),
        scoring="roc_auc",
        n_jobs=-1,
        refit=False,
    )
    search.fit(X_sample, y_sample)

    pipeline.set_params(**search.best_params_)
    pipeline.fit(X_train, y_train)
    return {
        "model": pipeline,
        "cv_results": _search_scores(search, search.best_index_),
        "best_params": search.best_params_,
    }


def fit_linear_regression(X_train, y_train):
    """Compatibility helper for the modeling notebook."""
    return fit_ols(X_train, y_train)


def fit_logistic_regression(X_train, y_train, penalty="l2", C=1.0, solver="saga"):
    """Compatibility helper for the modeling notebook."""
    if solver != "saga":
        raise ValueError("Logistic regression uses solver='saga'")
    if penalty == "none":
        penalty = None
    return fit_logistic(X_train, y_train, penalty=penalty, C_grid=[C])


def fit_logistic_with_smote(X_train, y_train, C=1.0):
    """Fit the notebook's SMOTE comparison model with five-fold ROC-AUC."""
    preprocessor = get_preprocessor(X_train)[0]
    pipeline = ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("logistic", LogisticRegression(
            penalty="l2",
            C=C,
            solver="saga",
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=_get_cv(),
        scoring="roc_auc",
        n_jobs=-1,
    )
    pipeline.fit(X_train, y_train)
    return {"model": pipeline, "cv_results": cv_results, "method": "SMOTE"}


def fit_decision_tree(X_train, y_train, max_depth=5, min_samples_leaf=1):
    """Compatibility helper for the modeling notebook."""
    return fit_tree(
        X_train,
        y_train,
        max_depth_grid=[max_depth],
        min_samples_leaf_grid=[min_samples_leaf],
    )


def fit_random_forest(
    X_train,
    y_train,
    n_estimators=RF_N_ESTIMATORS,
    max_depth=RF_MAX_DEPTH,
    min_samples_leaf=1,
):
    """Compatibility helper for the modeling notebook."""
    result = fit_forest(
        X_train,
        y_train,
        max_depth_grid=[max_depth],
        n_estimators_grid=[n_estimators],
        min_samples_leaf_grid=[min_samples_leaf],
    )
    return result
