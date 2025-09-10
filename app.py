# app.py
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "cardekho_data.csv"
VECT_PATH = PROJECT_ROOT / "vectorizer.pkl"
MODEL_PATH = PROJECT_ROOT / "model.pkl"
FIG_DIR = PROJECT_ROOT / "figs"

@st.cache_resource
def load_artifacts():
    if not VECT_PATH.exists() or not MODEL_PATH.exists():
        st.error("🚨 Missing model artifacts. Please run train.py first to create vectorizer.pkl and model.pkl.")
        st.stop()
    preprocessor = joblib.load(VECT_PATH)
    model = joblib.load(MODEL_PATH)
    return preprocessor, model

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        # Add car_age feature for consistency
        if "Year" in df.columns:
            df["car_age"] = datetime.now().year - df["Year"]
        if "Car_Name" in df.columns:
            df["brand"] = df["Car_Name"].str.strip().str.split().str.get(0).str.title()
        return df
    return None

def predict_ui(preprocessor, model):
    st.header("🚗 Car Price Prediction")
    
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Car Details")
            year = st.number_input("Year", min_value=1985, max_value=datetime.now().year, value=2015, step=1)
            present_price = st.number_input("Present Price (lakhs)", min_value=0.0, value=5.5, step=0.1, format="%.2f")
            kms = st.number_input("Kilometers Driven", min_value=0, value=30000, step=1000)
            car_name = st.text_input("Car Name (for brand extraction)", value="Maruti Swift")
        
        with col2:
            st.subheader("Specifications")
            fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
            seller = st.selectbox("Seller Type", ["Dealer", "Individual"])
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
            owner = st.number_input("Number of Previous Owners", min_value=0, max_value=3, value=0, step=1)
        
        submitted = st.form_submit_button("🔍 Predict Price", type="primary")

    if submitted:
        # Feature engineering to match training
        car_age = datetime.now().year - int(year)
        brand = (car_name.strip().split()[0].title() if car_name.strip() else "Unknown")
        
        # Create input dataframe
        input_data = {
            "car_age": car_age,
            "Kms_Driven": int(kms),
            "Owner": int(owner),
            "Present_Price": float(present_price),
            "Fuel_Type": fuel,
            "Seller_Type": seller,
            "Transmission": transmission,
            "brand": brand
        }
        
        X = pd.DataFrame([input_data])
        
        try:
            # Transform and predict
            X_processed = preprocessor.transform(X)
            prediction = model.predict(X_processed)[0]
            
            # Display results
            st.success(f"🎯 **Estimated Selling Price: ₹{prediction:.2f} lakhs**")
            
            # Additional insights
            col1, col2, col3 = st.columns(3)
            with col1:
                depreciation = present_price - prediction
                st.metric("Depreciation", f"₹{depreciation:.2f} lakhs")
            with col2:
                depreciation_pct = (depreciation / present_price) * 100 if present_price > 0 else 0
                st.metric("Depreciation %", f"{depreciation_pct:.1f}%")
            with col3:
                st.metric("Car Age", f"{car_age} years")
                
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")

def analytics_ui(df):
    st.header("📊 Data Analytics & Visualizations")
    
    if df is None:
        st.warning("📂 Dataset not found. Please ensure cardekho_data.csv is in the project folder.")
        return
    
    # Dataset overview
    st.subheader("📈 Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Cars", len(df))
    with col2:
        st.metric("Avg Price", f"₹{df['Selling_Price'].mean():.2f}L")
    with col3:
        st.metric("Price Range", f"₹{df['Selling_Price'].min():.1f}L - ₹{df['Selling_Price'].max():.1f}L")
    with col4:
        st.metric("Unique Brands", df['brand'].nunique() if 'brand' in df.columns else 0)
    
    # Display saved training figures if they exist
    st.subheader("🎨 Training Analysis Plots")
    if FIG_DIR.exists():
        saved_plots = [
            ("selling_price_distribution.png", "Price Distribution"),
            ("car_age_vs_price.png", "Age vs Price"),
            ("present_price_vs_selling_price.png", "Present vs Selling Price"),
            ("fuel_type_vs_price.png", "Fuel Type Analysis"),
            ("transmission_vs_price.png", "Transmission Analysis"),
            ("correlation_heatmap.png", "Feature Correlations"),
            ("top_brands_count.png", "Top Brands"),
            ("actual_vs_predicted.png", "Model Performance"),
            ("residuals_distribution.png", "Residuals Analysis"),
            ("residuals_vs_predicted.png", "Residuals vs Predicted"),
            ("feature_importances.png", "Feature Importance"),
            ("learning_curves.png", "Learning Curves")
        ]
        
        # Display plots in a grid
        for i in range(0, len(saved_plots), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                if i + j < len(saved_plots):
                    plot_file, plot_title = saved_plots[i + j]
                    plot_path = FIG_DIR / plot_file
                    if plot_path.exists():
                        with col:
                            st.subheader(plot_title)
                            st.image(str(plot_path), use_container_width=True)
    
    # Interactive plots
    st.subheader("🔄 Interactive Analysis")
    
    # Set plot style
    sns.set_theme(style="whitegrid")
    
    # Price distribution
    with st.expander("📊 Price Distribution Analysis", expanded=True):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram
        sns.histplot(df["Selling_Price"], kde=True, color="purple", ax=ax1)
        ax1.set_title("Selling Price Distribution")
        ax1.set_xlabel("Selling Price (lakhs)")
        
        # Box plot
        sns.boxplot(y=df["Selling_Price"], ax=ax2, color="lightblue")
        ax2.set_title("Price Distribution (Box Plot)")
        ax2.set_ylabel("Selling Price (lakhs)")
        
        st.pyplot(fig)
    
    # Correlation analysis
    if len([c for c in ["car_age", "Kms_Driven", "Owner", "Present_Price", "Selling_Price"] if c in df.columns]) >= 2:
        with st.expander("🔗 Correlation Analysis"):
            corr_cols = [c for c in ["car_age", "Kms_Driven", "Owner", "Present_Price", "Selling_Price"] if c in df.columns]
            fig, ax = plt.subplots(figsize=(8, 6))
            corr_matrix = df[corr_cols].corr(numeric_only=True)
            sns.heatmap(corr_matrix, annot=True, cmap="RdYlBu_r", center=0, 
                       square=True, fmt='.2f', ax=ax)
            ax.set_title("Feature Correlation Matrix")
            st.pyplot(fig)
    
    # Feature analysis
    with st.expander("🎯 Feature Analysis"):
        if "Fuel_Type" in df.columns:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.boxplot(data=df, x="Fuel_Type", y="Selling_Price", ax=ax)
            ax.set_title("Price by Fuel Type")
            ax.set_xlabel("Fuel Type")
            ax.set_ylabel("Selling Price (lakhs)")
            st.pyplot(fig)
    
    # Brand analysis
    if "brand" in df.columns:
        with st.expander("🚗 Brand Analysis"):
            top_brands = df["brand"].value_counts().head(10)
            if len(top_brands) > 0:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
                
                # Count plot
                sns.countplot(data=df[df["brand"].isin(top_brands.index)], 
                             y="brand", order=top_brands.index, ax=ax1)
                ax1.set_title("Top 10 Brands by Count")
                ax1.set_xlabel("Count")
                
                # Price by brand
                brand_price = df[df["brand"].isin(top_brands.index)].groupby("brand")["Selling_Price"].mean().sort_values(ascending=False)
                ax2.bar(range(len(brand_price)), brand_price.values, color="skyblue")
                ax2.set_xticks(range(len(brand_price)))
                ax2.set_xticklabels(brand_price.index, rotation=45)
                ax2.set_title("Average Price by Brand")
                ax2.set_ylabel("Average Selling Price (lakhs)")
                
                st.pyplot(fig)

def main():
    st.set_page_config(
        page_title="Car Price Predictor & Analytics",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🚗 Used Car Price Predictor & Analytics")
    st.markdown("---")
    
    # Load artifacts and data
    preprocessor, model = load_artifacts()
    df = load_data()
    
    # Sidebar
    with st.sidebar:
        st.header("🎛️ Navigation")
        st.markdown("Choose your action:")
        
    # Main tabs
    tab1, tab2 = st.tabs(["🔍 Predict Price", "📊 Analytics Dashboard"])
    
    with tab1:
        predict_ui(preprocessor, model)
    
    with tab2:
        analytics_ui(df)
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>💡 <strong>Instructions:</strong></p>
            <p>1️⃣ Run <code>python train.py</code> to train the model and generate visualizations</p>
            <p>2️⃣ Launch this app with <code>streamlit run app.py</code></p>
            <p>🔧 Built with RandomForest, Scikit-learn, and Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
