# Banknote Authentication using KNN

KNN classifier (from scratch + scikit-learn) to detect forged banknotes.
Dataset: [UCI Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)

## Files
- `KNN_Banknote_Authentication.ipynb` – full analysis (scratch KNN, sklearn KNN, K experiment, evaluation)
- `app.py` – Streamlit app
- `data_banknote_authentication.csv` – dataset (no header; columns: variance, skewness, curtosis, entropy, class)
- `requirements.txt`

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
