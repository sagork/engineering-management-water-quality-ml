from __future__ import annotations
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier


def benchmark_models(seed=42):
    return {
        "Dummy classifier": DummyClassifier(strategy="most_frequent"),
        "Multinomial logistic regression": LogisticRegression(max_iter=800, class_weight="balanced", random_state=seed),
        "SGD classifier": SGDClassifier(loss="log_loss", max_iter=1500, class_weight="balanced", random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "Extra Trees": ExtraTreesClassifier(n_estimators=180, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=seed),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=.08, max_leaf_nodes=31, random_state=seed),
        "LightGBM": LGBMClassifier(n_estimators=180, num_leaves=31, learning_rate=.08, min_child_samples=20, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=seed),
        "K-nearest neighbours": KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
        "Multilayer perceptron": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, validation_fraction=.15, max_iter=180, random_state=seed),
    }


def make_pipeline(model, features, numeric_features):
    num = [f for f in features if f in numeric_features or f == "Year"]
    cat = [f for f in features if f not in num]
    pre = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])


def selected_lightgbm(seed=42):
    return LGBMClassifier(n_estimators=180, num_leaves=31, learning_rate=.08,
        min_child_samples=20, class_weight="balanced", verbosity=-1, n_jobs=-1, random_state=seed)
