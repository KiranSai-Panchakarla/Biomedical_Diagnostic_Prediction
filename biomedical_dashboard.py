import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Streamlit App
st.set_page_config(page_title="Biomedical Regression Dashboard", layout="wide")
st.title(" Biomedical Data Regression Dashboard")

# Upload Excel File
uploaded_file = st.file_uploader(" Upload Supplementary Biomedical Dataset (.xlsx)", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file, engine="openpyxl")
    st.subheader(" Data Preview")
    st.dataframe(df.head())

    # Label Encoding
    df_encoded = df.copy()
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object':
            df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col].astype(str))

    numeric_cols = df_encoded.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) == 0:
        st.warning("No numeric columns found in the dataset even after encoding.")
        st.stop()

    st.subheader(" Choose Target Column")
    target_column = st.selectbox("Target variable", options=numeric_cols)

    features = [col for col in numeric_cols if col != target_column]
    X = df_encoded[features]
    y = df_encoded[target_column]

    X = X.fillna(X.mean())
    y = y.fillna(y.mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    st.subheader(" Choose Regression Model")
    model_option = st.selectbox("Model", ["Linear Regression", "Decision Tree", "Random Forest", "SVR", "KNN Regression"])

    if model_option == "Linear Regression":
        model = LinearRegression(); color = 'green'
    elif model_option == "Decision Tree":
        model = DecisionTreeRegressor(max_depth=6, random_state=0); color = 'orange'
    elif model_option == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=0); color = 'teal'
    elif model_option == "SVR":
        model = SVR(kernel='rbf'); color = 'purple'
    elif model_option == "KNN Regression":
        model = KNeighborsRegressor(n_neighbors=5); color = 'blue'

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    st.subheader(f" {model_option} Performance")
    st.write(" R2 Score:", round(r2_score(y_test, y_pred), 4))
    st.write(" MAE:", round(mean_absolute_error(y_test, y_pred), 2))
    st.write(" RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))

    if model_option in ["Decision Tree", "Random Forest"]:
        st.subheader(" Feature Importance")
        importance = pd.Series(model.feature_importances_, index=features)
        fig, ax = plt.subplots()
        importance.sort_values().plot(kind='barh', color=color, ax=ax)
        st.pyplot(fig)

    st.markdown("---")
    st.subheader(" Predict Using Custom Input")
    user_input = {}
    for feature in features:
        user_input[feature] = st.number_input(feature, value=float(df_encoded[feature].mean()), format="%.2f")

    user_df = pd.DataFrame([user_input])
    user_scaled = scaler.transform(user_df)
    prediction = model.predict(user_scaled)[0]

    st.success(f" Predicted {target_column}: {round(prediction, 2)}")

    fig_pred, ax_pred = plt.subplots(figsize=(4, 2))
    ax_pred.barh([target_column], [prediction], color=color)
    ax_pred.set_xlim(0, df_encoded[target_column].max() + 10)
    ax_pred.set_title("Predicted Value")
    st.pyplot(fig_pred)

    st.markdown("---")
    st.subheader(" Compare All Models")
    if st.button("Compare Models"):
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=0),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=0),
            "SVR": SVR(kernel='rbf'),
            "KNN Regression": KNeighborsRegressor(n_neighbors=5)
        }
        results = []
        for name, m in models.items():
            m.fit(X_train, y_train)
            pred = m.predict(X_test)
            results.append([name,
                            r2_score(y_test, pred),
                            mean_absolute_error(y_test, pred),
                            np.sqrt(mean_squared_error(y_test, pred))])

        df_results = pd.DataFrame(results, columns=["Model", "R2 Score", "MAE", "RMSE"])
        best_model = df_results.sort_values(by="R2 Score", ascending=False).iloc[0]["Model"]
        st.dataframe(df_results)

        fig_cmp, ax_cmp = plt.subplots()
        sns.barplot(data=df_results, x="R2 Score", y="Model", palette="coolwarm", ax=ax_cmp)
        st.pyplot(fig_cmp)

        st.success(f" Best Performing Model: {best_model}")
else:
    st.info(" Please upload a dataset to begin.")
