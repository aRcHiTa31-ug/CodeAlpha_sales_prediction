"""
TASK 4: SALES PREDICTION USING PYTHON
--------------------------------------
Goal: Predict future sales based on advertising spend, target segment, and platform.
Steps: Data cleaning -> feature engineering -> regression modeling -> forecasting ->
       business insights.

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
DATA_PATH = "Advertising.csv"   # <-- change to your actual file name/path
df = pd.read_csv(DATA_PATH)

print("Shape:", df.shape)
print(df.head())
print(df.info())

# ----------------------------------------------------------------------
# 2. COLUMN NAMES — EDIT THESE TO MATCH YOUR DATASET
# ----------------------------------------------------------------------
# Common Kaggle "Advertising" dataset has: TV, Radio, Newspaper, Sales
# If your dataset instead has "target segment" and "platform" as
# categorical columns, list them here so they get one-hot encoded.
SPEND_COLS = [c for c in ["TV", "Radio", "Newspaper", "Advertising_Spend"] if c in df.columns]
CATEGORICAL_COLS = [c for c in ["Segment", "Target_Segment", "Platform"] if c in df.columns]
TARGET_COL = "Sales" if "Sales" in df.columns else df.columns[-1]

print("\nSpend columns detected:", SPEND_COLS)
print("Categorical columns detected:", CATEGORICAL_COLS)
print("Target column:", TARGET_COL)

# ----------------------------------------------------------------------
# 3. DATA CLEANING
# ----------------------------------------------------------------------
# Drop an unnamed index column if present (common in Kaggle exports)
unnamed = [c for c in df.columns if "Unnamed" in c]
df.drop(columns=unnamed, inplace=True, errors="ignore")

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Fill numeric missing values with median, categorical with mode
for col in SPEND_COLS:
    df[col] = df[col].fillna(df[col].median())
for col in CATEGORICAL_COLS:
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Remove obvious outliers in target using IQR
Q1, Q3 = df[TARGET_COL].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
before = len(df)
df = df[(df[TARGET_COL] >= lower) & (df[TARGET_COL] <= upper)]
print(f"\nRemoved {before - len(df)} outlier rows based on IQR on {TARGET_COL}")

# ----------------------------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS
# ----------------------------------------------------------------------
print("\nSummary statistics:\n", df.describe())

# Correlation heatmap for numeric spend columns vs sales
numeric_cols = SPEND_COLS + [TARGET_COL]
plt.figure()
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation: Advertising Spend vs Sales")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()

# Scatter plots: spend vs sales
for col in SPEND_COLS:
    plt.figure()
    sns.regplot(x=col, y=TARGET_COL, data=df, scatter_kws={"alpha": 0.5})
    plt.title(f"{col} Spend vs {TARGET_COL}")
    plt.tight_layout()
    plt.savefig(f"{col}_vs_sales.png", dpi=150)
    plt.close()

# Sales by category (segment/platform) if present
for col in CATEGORICAL_COLS:
    plt.figure()
    sns.barplot(x=col, y=TARGET_COL, data=df, estimator=np.mean, errorbar=None)
    plt.title(f"Average {TARGET_COL} by {col}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(f"sales_by_{col}.png", dpi=150)
    plt.close()

print("\nEDA plots saved as PNG files in the working directory.")

# ----------------------------------------------------------------------
# 5. FEATURE SELECTION & TRAIN/TEST SPLIT
# ----------------------------------------------------------------------
feature_cols = SPEND_COLS + CATEGORICAL_COLS
X = df[feature_cols]
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Preprocessing: scale numeric, one-hot encode categorical
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), SPEND_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
    ]
)

# ----------------------------------------------------------------------
# 6. MODELING — Linear Regression (baseline) + Random Forest (non-linear)
# ----------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42),
}

results = {}
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    fitted_pipelines[name] = pipe

print("\nModel comparison:")
results_df = pd.DataFrame(results).T
print(results_df)

# Pick the best model by R2
best_model_name = results_df["R2"].idxmax()
best_pipeline = fitted_pipelines[best_model_name]
print(f"\nBest model: {best_model_name}")

# ----------------------------------------------------------------------
# 7. HYPERPARAMETER TUNING FOR RANDOM FOREST (optional refinement)
# ----------------------------------------------------------------------
if best_model_name == "Random Forest":
    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
    }
    grid = GridSearchCV(
        Pipeline(steps=[("preprocess", preprocessor),
                         ("model", RandomForestRegressor(random_state=42))]),
        param_grid=param_grid, cv=5, scoring="r2", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_pipeline = grid.best_estimator_
    print("\nBest RF params:", grid.best_params_)
    tuned_preds = best_pipeline.predict(X_test)
    print("Tuned R2:", r2_score(y_test, tuned_preds))

# ----------------------------------------------------------------------
# 8. ACTUAL VS PREDICTED PLOT
# ----------------------------------------------------------------------
final_preds = best_pipeline.predict(X_test)
plt.figure()
plt.scatter(y_test, final_preds, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted Sales ({best_model_name})")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 9. FEATURE IMPORTANCE / IMPACT ANALYSIS
# ----------------------------------------------------------------------
if best_model_name == "Linear Regression":
    # Coefficients show impact direction and magnitude (on scaled features)
    ohe_cols = []
    if CATEGORICAL_COLS:
        ohe = best_pipeline.named_steps["preprocess"].named_transformers_["cat"]
        ohe_cols = list(ohe.get_feature_names_out(CATEGORICAL_COLS))
    all_feature_names = SPEND_COLS + ohe_cols
    coefs = best_pipeline.named_steps["model"].coef_
    importance_df = pd.DataFrame({"Feature": all_feature_names, "Coefficient": coefs})
    importance_df = importance_df.sort_values("Coefficient", key=abs, ascending=False)
    print("\nFeature impact (Linear Regression coefficients):\n", importance_df)
else:
    ohe_cols = []
    if CATEGORICAL_COLS:
        ohe = best_pipeline.named_steps["preprocess"].named_transformers_["cat"]
        ohe_cols = list(ohe.get_feature_names_out(CATEGORICAL_COLS))
    all_feature_names = SPEND_COLS + ohe_cols
    importances = best_pipeline.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
    importance_df = importance_df.sort_values("Importance", ascending=False)
    print("\nFeature importance (Random Forest):\n", importance_df)

plt.figure()
sns.barplot(
    x=importance_df.iloc[:, 1], y=importance_df.iloc[:, 0], orient="h"
)
plt.title("Feature Impact on Sales")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------
# 10. FORECAST — EXAMPLE: predict sales for new advertising spend levels
# ----------------------------------------------------------------------
# Example: what happens to sales if TV spend increases by 20%?
example_row = X_test.iloc[[0]].copy()
print("\nOriginal input:\n", example_row)
print("Predicted sales:", best_pipeline.predict(example_row)[0])

if "TV" in SPEND_COLS:
    increased_row = example_row.copy()
    increased_row["TV"] = increased_row["TV"] * 1.2
    print("\nWith 20% more TV spend:")
    print("Predicted sales:", best_pipeline.predict(increased_row)[0])

# ----------------------------------------------------------------------
# 11. BUSINESS INSIGHTS SUMMARY
# ----------------------------------------------------------------------
print("\n--- BUSINESS INSIGHTS ---")
print(f"Best performing model: {best_model_name} (R2 = {results_df.loc[best_model_name, 'R2']:.3f})")
print("Top drivers of sales (see feature_importance.png):")
print(importance_df.head(3).to_string(index=False))
print("""
Actionable recommendations:
1. Reallocate budget toward the channel(s) with the highest positive impact
   on sales (see feature importance chart above).
2. Diminishing returns: check regplot slopes — very flat curves at high
   spend suggest that channel is saturated; shift incremental budget
   elsewhere.
3. If a categorical segment/platform shows consistently higher average
   sales, prioritize campaigns there for better ROI.
4. Re-run this pipeline periodically as new sales data arrives to keep
   forecasts current.
""")