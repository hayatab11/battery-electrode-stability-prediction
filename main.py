import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
DATA_PATH = "data_mp_battery.csv"
TARGET = "stability_charge"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

ELECTROCHEM_COLS = [
    "average_voltage",
    "capacity_grav",
    "capacity_vol",
    "energy_grav",
    "energy_vol",
    "max_delta_volume",
    "num_steps",
    "stability_discharge",
]

# Elemental properties lookup table used for FS3 and FS4.
# Format: {symbol: (electronegativity, atomic_radius_Å, 1st_ionization_eV, valence_e, period, group)}
# Values sourced from WebElements and NIST Chemistry WebBook.
# Median imputation is used for elements not listed here.
ELEM_PROPS = {
    "Li": (0.98, 1.52, 5.39,  1, 2,  1),
    "Na": (0.93, 1.86, 5.14,  1, 3,  1),
    "K":  (0.82, 2.27, 4.34,  1, 4,  1),
    "Mg": (1.31, 1.60, 7.65,  2, 3,  2),
    "Ca": (1.00, 1.97, 6.11,  2, 4,  2),
    "Al": (1.61, 1.43, 5.99,  3, 3, 13),
    "Ti": (1.54, 1.47, 6.83,  4, 4,  4),
    "V":  (1.63, 1.34, 6.75,  5, 4,  5),
    "Cr": (1.66, 1.28, 6.77,  6, 4,  6),
    "Mn": (1.55, 1.27, 7.43,  7, 4,  7),
    "Fe": (1.83, 1.26, 7.90,  8, 4,  8),
    "Co": (1.88, 1.25, 7.88,  9, 4,  9),
    "Ni": (1.91, 1.24, 7.64, 10, 4, 10),
    "Cu": (1.90, 1.28, 7.73, 11, 4, 11),
    "Zn": (1.65, 1.34, 9.39, 12, 4, 12),
    "Ga": (1.81, 1.22, 5.99,  3, 4, 13),
    "Ge": (2.01, 1.22, 7.90,  4, 4, 14),
    "As": (2.18, 1.19, 9.81,  5, 4, 15),
    "Se": (2.55, 1.16, 9.75,  6, 4, 16),
    "Zr": (1.33, 1.60, 6.63,  4, 5,  4),
    "Nb": (1.60, 1.46, 6.76,  5, 5,  5),
    "Mo": (2.16, 1.39, 7.09,  6, 5,  6),
    "Ru": (2.20, 1.34, 7.36,  8, 5,  8),
    "Rh": (2.28, 1.34, 7.46,  9, 5,  9),
    "Pd": (2.20, 1.37, 8.34, 10, 5, 10),
    "Ag": (1.93, 1.44, 7.58, 11, 5, 11),
    "Sn": (1.96, 1.41, 7.34,  4, 5, 14),
    "Sb": (2.05, 1.38, 8.61,  5, 5, 15),
    "Te": (2.10, 1.35, 9.01,  6, 5, 16),
    "La": (1.10, 1.87, 5.58,  3, 6,  3),
    "Ce": (1.12, 1.82, 5.54,  3, 6,  3),
    "W":  (2.36, 1.39, 7.98,  6, 6,  6),
    "Re": (1.90, 1.37, 7.88,  7, 6,  7),
    "Pt": (2.28, 1.39, 8.96, 10, 6, 10),
    "Au": (2.54, 1.44, 9.23, 11, 6, 11),
    "Bi": (2.02, 1.46, 7.29,  5, 6, 15),
    "O":  (3.44, 0.66, 13.62, 6, 2, 16),
    "S":  (2.58, 1.04, 10.36, 6, 3, 16),
    "F":  (3.98, 0.64, 17.42, 7, 2, 17),
    "Cl": (3.16, 0.99, 12.97, 7, 3, 17),
    "P":  (2.19, 1.07, 10.49, 5, 3, 15),
    "N":  (3.04, 0.71, 14.53, 5, 2, 15),
    "Si": (1.90, 1.11, 8.15,  4, 3, 14),
    "C":  (2.55, 0.77, 11.26, 4, 2, 14),
    "H":  (2.20, 0.53, 13.60, 1, 1,  1),
    "Ba": (0.89, 2.22, 5.21,  2, 6,  2),
    "Sr": (0.95, 2.15, 5.70,  2, 5,  2),
    "In": (1.78, 1.67, 5.79,  3, 5, 13),
    "Sc": (1.36, 1.62, 6.56,  3, 4,  3),
    "Y":  (1.22, 1.80, 6.22,  3, 5,  3),
    "Hf": (1.30, 1.59, 6.83,  4, 6,  4),
    "Ta": (1.50, 1.46, 7.55,  5, 6,  5),
    "Ir": (2.20, 1.36, 8.97,  9, 6,  9),
    "Os": (2.20, 1.35, 8.44,  8, 6,  8),
    "Pb": (2.33, 1.75, 7.42,  4, 6, 14),
}

# Loads the battery dataset CSV and cleans it for modeling. Drops rows with missing targets, removes duplicates
# by battery_id, filters outliers beyond ±5 IQR in stability_charge, and parses the elements column from string to list.
# Returns a cleaned pd.DataFrame.
def load_and_clean(path):

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    df = df.dropna(subset=[TARGET])

    if "battery_id" in df.columns:
        df = df.drop_duplicates(subset="battery_id")

    q1, q3 = df[TARGET].quantile(0.25), df[TARGET].quantile(0.75)
    iqr = q3 - q1
    df = df[df[TARGET].between(q1 - 5 * iqr, q3 + 5 * iqr)]

    if "elements" in df.columns:
        df["elements"] = df["elements"].apply(
            lambda x: [e.strip().strip("'\"") for e in x.strip("[]").split(",")]
            if isinstance(x, str) else []
        )

    print(f"Cleaned dataset: {len(df)} rows")
    return df

# Builds two sets of composition features: one-hot element encoding as a transductive baseline, and elemental property
# statistics (mean, std, min, max of electronegativity, atomic radius, ionization energy, valence electrons,
# period, group) as an inductive alternative.
# Returns a pd.DataFrame of feature columns with the same index as the input.
def build_element_features(df):
    # one-hot encoding
    all_elements = sorted(set(e for elems in df["elements"].dropna() for e in elems))
    ohe_df = pd.DataFrame(0, index=df.index, columns=[f"elem_{e}" for e in all_elements])
    for idx, elems in df["elements"].items():
        if isinstance(elems, list):
            for e in elems:
                col = f"elem_{e}"
                if col in ohe_df.columns:
                    ohe_df.at[idx, col] = 1

    # elemental property statistics
    prop_names = ["electronegativity", "atomic_radius", "ionization_energy",
                  "valence_electrons", "period", "group"]

    rows = []
    for _, row in df.iterrows():
        elems = row.get("elements", [])
        if not isinstance(elems, list) or len(elems) == 0:
            feat = {f"ep_{p}_{s}": np.nan for p in prop_names for s in ["mean", "std", "min", "max"]}
            rows.append(feat)
            continue

        props = np.array([ELEM_PROPS.get(e, (np.nan,) * 6) for e in elems], dtype=float)
        feat = {}
        for j, prop in enumerate(prop_names):
            vals = props[:, j]
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                feat[f"ep_{prop}_mean"] = np.nan
                feat[f"ep_{prop}_std"]  = np.nan
                feat[f"ep_{prop}_min"]  = np.nan
                feat[f"ep_{prop}_max"]  = np.nan
            else:
                feat[f"ep_{prop}_mean"] = vals.mean()
                feat[f"ep_{prop}_std"]  = vals.std() if len(vals) > 1 else 0.0
                feat[f"ep_{prop}_min"]  = vals.min()
                feat[f"ep_{prop}_max"]  = vals.max()
        rows.append(feat)

    ep_df = pd.DataFrame(rows, index=df.index)
    return ohe_df, ep_df

# Function to get the four feature sets (FS1, FS2, FS3, FS4) for comparison
# Returns a dict mapping feature set name to (X DataFrame, feature_names list)
def build_feature_sets(df):

    avail_ec = [c for c in ELECTROCHEM_COLS if c in df.columns]
    X_ec = df[avail_ec].copy()

    ohe_df, ep_df = build_element_features(df)

    wi_dummies = pd.DataFrame(index=df.index)
    if "working_ion" in df.columns:
        wi_dummies = pd.get_dummies(df["working_ion"], prefix="wi").astype(int)

    feature_sets = {
        "FS1_Electrochemical":       X_ec,
        "FS2_OneHot_Composition":    pd.concat([ohe_df, wi_dummies], axis=1),
        "FS3_ElemProps_Composition": pd.concat([ep_df, wi_dummies], axis=1),
        "FS4_Combined":              pd.concat([X_ec, ep_df, wi_dummies], axis=1),
    }

    cleaned = {}
    for name, X in feature_sets.items():
        X = X.loc[:, X.notna().any()]
        X = X.fillna(X.median(numeric_only=True))
        X = X.select_dtypes(include=[np.number])
        cleaned[name] = X
        print(f"{name}: {X.shape[1]} features")

    return cleaned

# Models
# Returns a dict of model name to sklearn Pipeline (StandardScaler + estimator).
# Pipelines prevent data leakage by fitting the scaler only on training folds
def get_models():
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  GradientBoostingRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_STATE,
            )),
        ]),
    }

# Model Training/Evaluation
# Trains the model and evaluates it on the held-out test set (MAE, R²) and via 5 fold cross validation
# Returns a dict with mae_test, r2_test, mae_cv,r2_cv, and y_pred
def evaluate(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae_test = mean_absolute_error(y_test, y_pred)
    r2_test  = r2_score(y_test, y_pred)

    # CV is run on the full dataset so all folds see the same distribution
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])
    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_mae = -cross_val_score(model, X_full, y_full,
                              cv=kf, scoring="neg_mean_absolute_error", n_jobs=-1).mean()
    cv_r2  =  cross_val_score(model, X_full, y_full,
                              cv=kf, scoring="r2", n_jobs=-1).mean()

    return dict(mae_test=mae_test, r2_test=r2_test,
                mae_cv=cv_mae, r2_cv=cv_r2, y_pred=y_pred)

# Trains and evaluates every model and feature set combination. Returns a summary pd.DataFrame with one row
# per (feature_set, model) pair, and a nested dict of full result details for downstream analysis.
def run_all_experiments(feature_sets, y):
    models = get_models()
    records = []
    detail  = {}

    for fs_name, X in feature_sets.items():
        detail[fs_name] = {}
        y_aligned = y.loc[X.index]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_aligned, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

        for model_name, model in models.items():
            print(f"  Training {model_name} on {fs_name}...", end=" ", flush=True)
            res = evaluate(model, X_train, X_test, y_train, y_test)
            res["y_test"] = y_test
            res["X_test"] = X_test
            res["model"]  = model
            res["feature_names"] = list(X.columns)
            detail[fs_name][model_name] = res

            records.append({
                "Feature Set": fs_name,
                "Model":       model_name,
                "MAE (test)":  round(res["mae_test"], 4),
                "R² (test)":   round(res["r2_test"],  4),
                "MAE (CV)":    round(res["mae_cv"],   4),
                "R² (CV)":     round(res["r2_cv"],    4),
            })
            print(f"MAE={res['mae_test']:.4f}  R²={res['r2_test']:.4f}")

    return pd.DataFrame(records), detail

# Plots MAE and R² for all model and feature set combinations as a heatmap
def fig_results_table(results_df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    for ax, metric, cmap, fmt in zip(
        axes,
        ["MAE (test)", "R² (test)"],
        ["YlOrRd_r", "YlGn"],
        [".4f", ".3f"],
    ):
        pivot = results_df.pivot(index="Feature Set", columns="Model", values=metric)
        sns.heatmap(pivot, annot=True, fmt=fmt, cmap=cmap,
                    linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=20, labelsize=9)
        ax.tick_params(axis="y", rotation=0,  labelsize=8)

    fig.suptitle("Model Performance Across Feature Sets", fontsize=14,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_results_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()

# Plots predicted vs. actual stability values for the best model per feature set
def fig_predicted_vs_actual(detail):
    fs_names = list(detail.keys())
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()

    for ax, fs_name in zip(axes, fs_names):
        best_model = max(detail[fs_name], key=lambda m: detail[fs_name][m]["r2_test"])
        res    = detail[fs_name][best_model]
        y_test = res["y_test"]
        y_pred = res["y_pred"]

        ax.scatter(y_test, y_pred, alpha=0.4, s=18, edgecolors="none")
        lims = [min(y_test.min(), y_pred.min()) - 0.05,
                max(y_test.max(), y_pred.max()) + 0.05]
        ax.plot(lims, lims, "k--", lw=1.2, label="Ideal")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Actual stability_charge (eV/atom)", fontsize=9)
        ax.set_ylabel("Predicted (eV/atom)", fontsize=9)
        short_name = fs_name.split("_", 1)[1].replace("_", " ")
        ax.set_title(
            f"{short_name}\n{best_model} | MAE={res['mae_test']:.4f}  R²={res['r2_test']:.3f}",
            fontsize=9, fontweight="bold"
        )
        ax.legend(fontsize=8)

    fig.suptitle("Predicted vs. Actual Thermodynamic Stability (Charge State)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_pred_vs_actual.png"), dpi=150, bbox_inches="tight")
    plt.close()

# Plots top N feature importances for the best model. Uses tree impurity importance for ensembles
# and permutation importance for linear models.
def fig_feature_importance(detail, top_n=20):
    best_fs, best_model_name, best_r2 = None, None, -np.inf
    for fs, models in detail.items():
        for m, res in models.items():
            if res["r2_test"] > best_r2:
                best_r2 = res["r2_test"]
                best_fs = fs
                best_model_name = m

    res        = detail[best_fs][best_model_name]
    estimator  = res["model"].named_steps["model"]
    feat_names = res["feature_names"]

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
        imp_label   = "Impurity Importance"
    else:
        perm = permutation_importance(
            res["model"], res["X_test"], res["y_test"],
            n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
        )
        importances = perm.importances_mean
        imp_label   = "Permutation Importance"

    idx      = np.argsort(importances)[::-1][:top_n]
    top_imp  = importances[idx]
    top_feat = np.array(feat_names)[idx]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_feat[::-1], top_imp[::-1], color="#4C72B0", edgecolor="white", height=0.7)
    ax.set_xlabel(imp_label, fontsize=10)
    ax.set_title(
        f"Top {top_n} Feature Importances\n"
        f"{best_model_name} | {best_fs.split('_', 1)[1].replace('_', ' ')} | R²={best_r2:.3f}",
        fontsize=11, fontweight="bold"
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()

# Plots the distribution of the stability_charge target variable
def fig_target_distribution(y):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y, bins=60, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.axvline(y.mean(),   color="red",    ls="--", lw=1.5, label=f"Mean={y.mean():.3f}")
    ax.axvline(y.median(), color="orange", ls="--", lw=1.5, label=f"Median={y.median():.3f}")
    ax.set_xlabel("stability_charge (eV/atom)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Distribution of Thermodynamic Stability (Charge State)", fontsize=12)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig_supp_target_dist.png"), dpi=150, bbox_inches="tight")
    plt.close()

# Bar chart comparing MAE across models for each feature set
def fig_model_comparison_bar(results_df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric in zip(axes, ["MAE (test)", "R² (test)"]):
        sns.barplot(data=results_df, x="Feature Set", y=metric, hue="Model", ax=ax, edgecolor="white")
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.legend(title="Model", fontsize=8)
        labels = [t.get_text().split("_", 1)[1].replace("_", " ") for t in ax.get_xticklabels()]
        ax.set_xticklabels(labels)

    fig.suptitle("Model Comparison Across Feature Sets", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig_model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    df = load_and_clean(DATA_PATH)
    y  = df[TARGET].copy()

    print(f"Target: mean={y.mean():.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}\n")

    fig_target_distribution(y)
    feature_sets = build_feature_sets(df)

    results_df, detail = run_all_experiments(feature_sets, y)

    print("\nResults:")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(FIGURES_DIR, "results_table.csv"), index=False)

    fig_results_table(results_df)
    fig_predicted_vs_actual(detail)
    fig_feature_importance(detail)
    fig_model_comparison_bar(results_df)


if __name__ == "__main__":
    main()