import streamlit as st
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# ----------------------------
# PAGE TITLE
# ----------------------------
st.title("🔍 ML Hyperparameter Visualizer")
st.write("Interactively explore how hyperparameters affect model performance.")

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_data():
    return load_breast_cancer(return_X_y=True)

X, y = load_data()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------------------
# SIDEBAR CONTROLS
# ----------------------------
st.sidebar.header("⚙️ Hyperparameters")

C = st.sidebar.slider(
    "Regularization Strength (C)",
    min_value=0.01,
    max_value=10.0,
    value=1.0
)

max_iter = st.sidebar.slider(
    "Max Iterations",
    min_value=50,
    max_value=500,
    value=100
)

# ----------------------------
# TRAIN MODEL
# ----------------------------
model = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs")

model.fit(X_train, y_train)
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

# ----------------------------
# OUTPUT ACCURACY
# ----------------------------
st.subheader("📌 Model Accuracy")
st.metric(label="Accuracy", value=round(acc, 3))

# ----------------------------
# ACCURACY VS ITERATIONS PLOT
# ----------------------------
st.subheader("📊 Accuracy vs Max Iterations")

iterations_range = range(50, 501, 25)
acc_list = []

for i in iterations_range:
    m = LogisticRegression(C=C, max_iter=i, solver="lbfgs")
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    acc_list.append(accuracy_score(y_test, p))

fig, ax = plt.subplots()
ax.plot(iterations_range, acc_list)
ax.set_xlabel("Max Iterations")
ax.set_ylabel("Accuracy")
ax.set_title("How Accuracy Changes with Iterations")

st.pyplot(fig)

# ----------------------------
# SHOW MODEL DETAILS
# ----------------------------
st.subheader("📘 Model Information")
st.write(f"**C (Regularization Strength):** {C}")
st.write(f"**Max Iterations:** {max_iter}")
