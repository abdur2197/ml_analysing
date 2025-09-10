# train.py
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths aligned to the flat structure
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "cardekho_data.csv"
VECT_PATH = PROJECT_ROOT / "vectorizer.pkl"
MODEL_PATH = PROJECT_ROOT / "model.pkl"

# To save some figures as PNGs for later use in Streamlit if desired
FIG_DIR = PROJECT_ROOT / "figs"
FIG_DIR.mkdir(exist_ok=True)

def plot_and_save(fig, name):
    png = FIG_DIR / f"{name}.png"
    fig.savefig(png, bbox_inches="tight")
    plt.show()
    return png

def main():
    print("\n=== LOADING DATA ===")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print("Shape:", df.shape)
    print(df.head())

    # ----- Cleaning -----
    print("\n=== CLEANING DATA ===")
    before_rows = df.shape[0]  # Extract row count as integer
    df = df.drop_duplicates()
    df = df.dropna(subset=["Selling_Price"])
    if "Kms_Driven" in df.columns:
        df = df[(df["Kms_Driven"] >= 0) & (df["Kms_Driven"] <= 1_000_000)]
    if "Owner" in df.columns:
        df = df[(df["Owner"] >= 0) & (df["Owner"] <= 3)]
    after_rows = df.shape[0]  # Extract row count as integer
    print(f"Rows removed: {before_rows - after_rows}, New shape: {df.shape}")

    # ----- Feature engineering -----
    print("\n=== FEATURE ENGINEERING ===")
    if "Year" in df.columns:
        df["car_age"] = datetime.now().year - df["Year"]
    if "Car_Name" in df.columns:
        df["brand"] = df["Car_Name"].str.strip().str.split().str.get(0).str.title()
    print(df.head())

    # ----- Features & target -----
    target = "Selling_Price"
    numeric = ["car_age", "Kms_Driven", "Owner", "Present_Price"]
    categorical = ["Fuel_Type", "Seller_Type", "Transmission", "brand"]
    numeric = [c for c in numeric if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]

    X = df[numeric + categorical]
    y = df[target].astype(float)

    # ----- EDA Plots -----
    print("\n=== EDA PLOTS ===")
    sns.set_theme(style="whitegrid")

    # 1) Selling price distribution
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.histplot(df[target], kde=True, color="purple", ax=ax1)
    ax1.set_title("Selling Price Distribution")
    ax1.set_xlabel("Selling Price (lakhs)")
    ax1.set_ylabel("Frequency")
    plot_and_save(fig1, "selling_price_distribution")

    # 2) Scatter: Age vs Price
    if "car_age" in df.columns:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        sns.scatterplot(x="car_age", y=target, data=df, ax=ax2, alpha=0.6)
        ax2.set_title("Car Age vs Selling Price")
        ax2.set_xlabel("Car Age (years)")
        ax2.set_ylabel("Selling Price (lakhs)")
        plot_and_save(fig2, "car_age_vs_price")

    # 3) Scatter: Present Price vs Selling Price
    if "Present_Price" in df.columns:
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        sns.scatterplot(x="Present_Price", y=target, data=df, ax=ax3, alpha=0.6)
        ax3.set_title("Present Price vs Selling Price")
        ax3.set_xlabel("Present Price (lakhs)")
        ax3.set_ylabel("Selling Price (lakhs)")
        plot_and_save(fig3, "present_price_vs_selling_price")

    # 4) Boxplot: Fuel Type vs Price
    if "Fuel_Type" in df.columns:
        fig4, ax4 = plt.subplots(figsize=(8, 5))
        sns.boxplot(x="Fuel_Type", y=target, data=df, ax=ax4)
        ax4.set_title("Fuel Type vs Selling Price")
        ax4.set_xlabel("Fuel Type")
        ax4.set_ylabel("Selling Price (lakhs)")
        plot_and_save(fig4, "fuel_type_vs_price")

    # 5) Boxplot: Transmission vs Price
    if "Transmission" in df.columns:
        fig5, ax5 = plt.subplots(figsize=(8, 5))
        sns.boxplot(x="Transmission", y=target, data=df, ax=ax5)
        ax5.set_title("Transmission vs Selling Price")
        ax5.set_xlabel("Transmission")
        ax5.set_ylabel("Selling Price (lakhs)")
        plot_and_save(fig5, "transmission_vs_price")

    # 6) Correlation heatmap among numeric features
    corr_cols = [c for c in ["car_age", "Kms_Driven", "Owner", "Present_Price", target] if c in df.columns]
    if len(corr_cols) >= 2:
        fig6, ax6 = plt.subplots(figsize=(8, 6))
        corr_matrix = df[corr_cols].corr(numeric_only=True)
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, 
                   square=True, fmt='.2f', ax=ax6)
        ax6.set_title("Correlation Heatmap (Numeric Features)")
        plot_and_save(fig6, "correlation_heatmap")

    # 7) Count plot for categorical features
    if "brand" in df.columns:
        top_brands = df["brand"].value_counts().head(10)
        if len(top_brands) > 0:
            fig7, ax7 = plt.subplots(figsize=(10, 6))
            sns.countplot(data=df[df["brand"].isin(top_brands.index)], 
                         y="brand", order=top_brands.index, ax=ax7)
            ax7.set_title("Top 10 Car Brands Count")
            ax7.set_xlabel("Count")
            ax7.set_ylabel("Brand")
            plot_and_save(fig7, "top_brands_count")

    # 8) Pairplot (limited to key numeric features)
    pair_cols = [c for c in ["car_age", "Present_Price", target] if c in df.columns]
    if len(pair_cols) >= 2:
        g = sns.pairplot(df[pair_cols], diag_kind="hist", plot_kws={'alpha': 0.6})
        g.fig.suptitle("Pairplot (Key Numeric Features)", y=1.02)
        g.savefig(FIG_DIR / "pairplot_selected.png", bbox_inches="tight")
        plt.show()

    # ----- Split -----
    print("\n=== SPLITTING DATA ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # ----- Preprocessing -----
    num_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", num_tf, numeric),
        ("cat", cat_tf, categorical)
    ])

    # ----- Model & hyperparameter search -----
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(random_state=42, n_jobs=-1))
    ])

    param_dist = {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": ["sqrt", "log2"]
    }

    print("\n=== TRAINING (RandomizedSearchCV) ===")
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=5,
        scoring="neg_mean_absolute_error",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=2
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print("Best params:", search.best_params_)

    # ----- Evaluation -----
    print("\n=== EVALUATION ===")
    def metrics(y_true, y_pred, label):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        print(f"{label} -> MAE={mae:.2f} | RMSE={rmse:.2f} | R2={r2:.3f}")

    y_pred_tr = best.predict(X_train)
    y_pred_te = best.predict(X_test)
    metrics(y_train, y_pred_tr, "Train")
    metrics(y_test, y_pred_te, "Test")

    # 9) Actual vs Predicted (test)
    fig8, ax8 = plt.subplots(figsize=(8, 6))
    ax8.scatter(y_test, y_pred_te, alpha=0.6, color='blue')
    ax8.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    ax8.set_xlabel("Actual Selling Price (lakhs)")
    ax8.set_ylabel("Predicted Selling Price (lakhs)")
    ax8.set_title("Actual vs Predicted (Test Set)")
    ax8.grid(True, alpha=0.3)
    plot_and_save(fig8, "actual_vs_predicted")

    # 10) Residuals plot
    residuals = y_test - y_pred_te
    fig9, ax9 = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, kde=True, color="teal", ax=ax9)
    ax9.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax9.set_title("Residuals Distribution (Test Set)")
    ax9.set_xlabel("Residuals (Actual - Predicted)")
    ax9.set_ylabel("Frequency")
    plot_and_save(fig9, "residuals_distribution")

    # 11) Residuals vs Predicted
    fig10, ax10 = plt.subplots(figsize=(8, 5))
    ax10.scatter(y_pred_te, residuals, alpha=0.6, color='green')
    ax10.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    ax10.set_xlabel("Predicted Selling Price (lakhs)")
    ax10.set_ylabel("Residuals")
    ax10.set_title("Residuals vs Predicted Values")
    ax10.grid(True, alpha=0.3)
    plot_and_save(fig10, "residuals_vs_predicted")

    # 12) Feature importances (model-level)
    rf = best.named_steps["model"]
    # Get feature names after preprocessing
    ohe = best.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
    num_features = numeric
    cat_features = ohe.get_feature_names_out(categorical).tolist()
    all_features = num_features + cat_features
    importances = rf.feature_importances_

    # Sort and display top 15
    idx = np.argsort(importances)[::-1][:15]
    fig11, ax11 = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(idx))
    ax11.barh(y_pos, importances[idx][::-1], color="slateblue")
    ax11.set_yticks(y_pos)
    ax11.set_yticklabels(np.array(all_features)[idx][::-1])
    ax11.set_title("Top 15 Feature Importances (Random Forest)")
    ax11.set_xlabel("Importance Score")
    plot_and_save(fig11, "feature_importances")

    # 13) Learning curves
    print("\n=== GENERATING LEARNING CURVES ===")
    train_sizes, train_scores, valid_scores = learning_curve(
        estimator=best, X=X, y=y, cv=3, scoring="neg_mean_squared_error",
        train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1, shuffle=True, random_state=42
    )
    train_rmse_mean = np.sqrt(-train_scores.mean(axis=1))
    train_rmse_std = np.sqrt(train_scores.std(axis=1))
    valid_rmse_mean = np.sqrt(-valid_scores.mean(axis=1))
    valid_rmse_std = np.sqrt(valid_scores.std(axis=1))

    fig12, ax12 = plt.subplots(figsize=(10, 6))
    ax12.plot(train_sizes, train_rmse_mean, "o-", label="Train RMSE", color="blue")
    ax12.fill_between(train_sizes, train_rmse_mean - train_rmse_std, 
                     train_rmse_mean + train_rmse_std, alpha=0.2, color="blue")
    ax12.plot(train_sizes, valid_rmse_mean, "o-", label="CV RMSE", color="red")
    ax12.fill_between(train_sizes, valid_rmse_mean - valid_rmse_std,
                     valid_rmse_mean + valid_rmse_std, alpha=0.2, color="red")
    ax12.set_xlabel("Training Set Size")
    ax12.set_ylabel("RMSE")
    ax12.set_title("Learning Curves (RMSE)")
    ax12.legend()
    ax12.grid(True, alpha=0.3)
    plot_and_save(fig12, "learning_curves")

    # ----- Save artifacts -----
    joblib.dump(best.named_steps["prep"], VECT_PATH)
    joblib.dump(best.named_steps["model"], MODEL_PATH)
    print(f"\n💾 Saved vectorizer -> {VECT_PATH}")
    print(f"💾 Saved model      -> {MODEL_PATH}")
    print(f"📊 Figures saved to {FIG_DIR.resolve()}")

if __name__ == "__main__":
    main()
