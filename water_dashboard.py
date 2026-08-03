import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Water Quality Prediction",
    layout="wide"
)

st.title("💧 Smart Water Quality Prediction System")
st.markdown("### Using Ensemble Machine Learning")

# -----------------------------------
# LOAD DATASET
# -----------------------------------
df = pd.read_csv("water_quality.csv")

# -----------------------------------
# DATASET PREVIEW
# -----------------------------------
st.subheader("Dataset Preview")
st.dataframe(df.head())

# -----------------------------------
# FEATURES AND LABEL
# -----------------------------------
X = df[["pH", "Temperature", "Conductivity"]]
y = df["Quality"]

# -----------------------------------
# FEATURE SCALING
# -----------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.25,
    random_state=42
)

# -----------------------------------
# MODELS
# -----------------------------------
knn = KNeighborsClassifier(n_neighbors=3)

rf = RandomForestClassifier(
    n_estimators=120,
    random_state=42
)

# -----------------------------------
# ENSEMBLE MODEL
# -----------------------------------
ensemble = VotingClassifier(
    estimators=[
        ('knn', knn),
        ('rf', rf)
    ],
    voting='soft'
)

ensemble.fit(X_train, y_train)

# -----------------------------------
# MODEL ACCURACY
# -----------------------------------
y_pred = ensemble.predict(X_test)

acc = accuracy_score(y_test, y_pred)

st.subheader("Model Accuracy")

st.success(f"Accuracy: {acc * 100:.2f}%")

# -----------------------------------
# FEATURE IMPORTANCE
# -----------------------------------
fitted_rf = ensemble.named_estimators_['rf']

importances = fitted_rf.feature_importances_

# -----------------------------------
# SIDEBAR INPUT
# -----------------------------------
st.sidebar.header("Enter Water Parameters")

pH_val = st.sidebar.slider(
    "pH",
    0.0,
    14.0,
    7.0,
    0.1
)

temp_val = st.sidebar.slider(
    "Temperature (°C)",
    0.0,
    50.0,
    25.0,
    0.1
)

cond_val = st.sidebar.slider(
    "Conductivity (µS/cm)",
    0.0,
    2000.0,
    500.0,
    1.0
)

# -----------------------------------
# PREDICTION BUTTON
# -----------------------------------
if st.button("Predict Water Quality"):

    # SCALE INPUT
    X_input = scaler.transform([
        [pH_val, temp_val, cond_val]
    ])

    # PREDICTION
    pred = ensemble.predict(X_input)[0]

    probs = ensemble.predict_proba(X_input)[0]

    # COLORS
    class_colors = {
        'Good': '#2ECC71',
        'Medium': '#F1C40F',
        'Poor': '#E74C3C'
    }

    # -----------------------------------
    # PREDICTION RESULT
    # -----------------------------------
    st.subheader("Prediction Result")

    st.markdown(
        f"""
        <div style='background-color:{class_colors[pred]};
                    padding:15px;
                    border-radius:10px;'>

        <h2 style='color:white;
                   text-align:center;'>

        Predicted Water Quality: {pred}

        </h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -----------------------------------
    # PROBABILITY GRAPH
    # -----------------------------------
    st.subheader("Prediction Probabilities")

    prob_df = pd.DataFrame({
        'Class': ['Good', 'Medium', 'Poor'],
        'Probability': probs
    })

    fig1, ax1 = plt.subplots(figsize=(6, 3))

    bars = ax1.barh(
        prob_df['Class'],
        prob_df['Probability'],
        color=[
            class_colors[c]
            for c in prob_df['Class']
        ]
    )

    ax1.set_xlim(0, 1)

    ax1.set_xlabel("Probability")

    ax1.set_title("Class Probabilities")

    for bar, prob in zip(bars, prob_df['Probability']):
        ax1.text(
            prob + 0.02,
            bar.get_y() + 0.3,
            f"{prob:.2f}"
        )

    st.pyplot(fig1)

    # -----------------------------------
    # FEATURE IMPORTANCE
    # -----------------------------------
    st.subheader("Feature Importance")

    fig2, ax2 = plt.subplots(figsize=(6, 4))

    bars2 = ax2.bar(
        ["pH", "Temperature", "Conductivity"],
        importances,
        color=['purple', 'orange', 'green']
    )

    ax2.set_ylim(0, 1)

    ax2.set_ylabel("Importance")

    ax2.set_title(
        f"Feature Importance - Predicted Quality: {pred}"
    )

    for bar, imp in zip(bars2, importances):
        ax2.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.02,
            f"{imp:.2f}",
            ha='center'
        )

    st.pyplot(fig2)

    # -----------------------------------
    # CONFUSION MATRIX
    # -----------------------------------
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["Good", "Medium", "Poor"]
    )

    fig3, ax3 = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=["Good", "Medium", "Poor"],
        yticklabels=["Good", "Medium", "Poor"]
    )

    ax3.set_xlabel("Predicted")

    ax3.set_ylabel("Actual")

    ax3.set_title("Confusion Matrix")

    st.pyplot(fig3)

    # -----------------------------------
    # PREDICTION REASONING
    # -----------------------------------
    st.subheader("Prediction Reasoning")

    if pred == "Good":

        st.success(
            """
            Water quality is GOOD because:
            - pH is within safe range
            - Temperature is stable
            - Conductivity is low
            """
        )

    elif pred == "Medium":

        st.warning(
            """
            Water quality is MEDIUM because:
            - Some parameters slightly deviate
            - Conductivity may be moderate
            - Water may require basic treatment
            """
        )

    else:

        st.error(
            """
            Water quality is POOR because:
            - pH is unsafe
            - Conductivity is high
            - Water may contain contaminants
            """
        )

    # -----------------------------------
    # RECOMMENDED ACTIONS
    # -----------------------------------
    st.subheader("Recommended Actions")

    if pred == "Good":

        st.success(
            "✅ Water quality is good. No action required."
        )

    elif pred == "Medium":

        st.warning(
            """
            - Use basic filtration
            - Monitor pH regularly
            - Avoid prolonged contamination
            """
        )

    else:

        st.error(
            """
            - Use RO purification
            - Avoid direct consumption
            - Perform chemical treatment
            - Monitor contaminants regularly
            """
        )