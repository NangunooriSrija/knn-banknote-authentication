import numpy as np
import pandas as pd
import streamlit as st
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Banknote Authentication", page_icon="💵")

COLUMNS = ["variance", "skewness", "curtosis", "entropy", "class"]


# ---------- KNN from scratch (same functions as the notebook) ----------
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def calculate_distances(test_point, X_train):
    return np.array([euclidean_distance(test_point, p) for p in X_train])


def get_k_nearest_neighbors(distances, k):
    return np.argsort(distances)[:k]


def majority_vote(labels):
    return Counter(labels).most_common(1)[0][0]


def predict_single(test_point, X_train, y_train, k):
    distances = calculate_distances(test_point, X_train)
    idx = get_k_nearest_neighbors(distances, k)
    return majority_vote(y_train[idx])


# ---------- Data + scaler (fitted on training data only) ----------
@st.cache_data
def load_data():
    return pd.read_csv("data_banknote_authentication.csv", header=None, names=COLUMNS)


@st.cache_resource
def prepare():
    df = load_data()
    X, y = df.drop(columns="class"), df["class"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_train)
    return scaler, scaler.transform(X_train), y_train.to_numpy(), X_train


scaler, X_train_scaled, y_train, X_train_raw = prepare()

st.title("💵 Banknote Authentication (KNN)")
st.write("Enter the image statistics of a banknote to check whether it is **genuine** or **forged**. "
         "Prediction uses a KNN classifier implemented from scratch.")

k = st.sidebar.select_slider("K (neighbors)", options=[1, 3, 5, 7, 9, 11], value=5)

c1, c2 = st.columns(2)
variance = c1.number_input("Variance", value=0.5, format="%.4f")
skewness = c2.number_input("Skewness", value=2.0, format="%.4f")
curtosis = c1.number_input("Curtosis", value=1.0, format="%.4f")
entropy = c2.number_input("Entropy", value=-1.0, format="%.4f")

if st.button("Predict"):
    point = scaler.transform(pd.DataFrame([[variance, skewness, curtosis, entropy]],
                                          columns=COLUMNS[:4]))[0]
    pred = predict_single(point, X_train_scaled, y_train, k)
    if pred == 0:
        st.success("✅ Genuine banknote")
    else:
        st.error("🚨 Forged banknote")

with st.expander("About the dataset"):
    st.write("UCI Banknote Authentication dataset: 1,372 notes, 4 features. "
             "Class 0 = genuine, 1 = forged.")
    st.dataframe(load_data().head())
