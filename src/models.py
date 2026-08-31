"""Model zoo for GasSense. XGBoost/LightGBM are not installed in this
environment, so HistGradientBoostingClassifier (sklearn's native boosting
implementation) is used as the boosting representative instead -- this is
noted explicitly rather than silently swapped in without mention."""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.svm import SVC


def get_model_zoo(random_state=42):
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=2000, random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=random_state, n_jobs=-1
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300, max_depth=None, random_state=random_state, n_jobs=-1
        ),
        "svm_rbf": SVC(
            kernel="rbf", C=10, gamma="scale", probability=True, random_state=random_state
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, random_state=random_state
        ),
    }
    return models


def build_ensemble(fitted_estimators: dict, weights=None):
    """Soft-voting ensemble built from ALREADY FIT estimators is not directly
    supported by sklearn's VotingClassifier (it refits), so this project
    trains a fresh VotingClassifier wrapping fresh copies instead -- see
    train.py for how it's used."""
    estimators = [(name, est) for name, est in fitted_estimators.items()]
    return VotingClassifier(estimators=estimators, voting="soft", weights=weights, n_jobs=-1)


def get_svm_candidate(C=10, gamma="scale", random_state=42):
    return SVC(kernel="rbf", C=C, gamma=gamma, probability=True, random_state=random_state)


def get_extra_trees_candidate(n_estimators=400, random_state=42):
    return ExtraTreesClassifier(n_estimators=n_estimators, max_depth=None, random_state=random_state, n_jobs=-1)


def get_final_ensemble(svm_C=10, svm_gamma="scale", et_n_estimators=400, weights=None, random_state=42):
    """Soft-voting ensemble of Extra Trees + SVM(RBF). This is the model
    selected by leave-one-batch-out CV on batches 1-7 (see train.py,
    `select_final_model_via_cv`) as the best-generalizing option to unseen
    future batches -- it consistently beat either model alone on held-out
    batches, most likely because the two models make different *kinds* of
    mistakes (tree splits vs. margin-based boundaries) that partially
    cancel out under drift, not just because "ensembles are always better\"."""
    return VotingClassifier(
        estimators=[
            ("extra_trees", get_extra_trees_candidate(et_n_estimators, random_state)),
            ("svm_rbf", get_svm_candidate(svm_C, svm_gamma, random_state)),
        ],
        voting="soft",
        weights=weights,
        n_jobs=-1,
    )
