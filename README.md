# Customer churn classifier

**Will this bank customer leave?** Fill in a short form and a small neural network estimates the probability.

## How it works

```mermaid
flowchart LR
    A[Customer form] --> B[Encode<br/>gender, country]
    B --> C[Scale<br/>12 features]
    C --> D[Dense 64 · ReLU]
    D --> E[Dense 32 · ReLU]
    E --> F[Churn probability]
```

| | |
|---|---|
| **Inputs** | Credit score, country (France, Germany, Spain), gender, age, tenure, balance, products held, credit card, activity, salary |
| **Model** | Two hidden layers (64 and 32 units), sigmoid output, trained with Adam on binary cross-entropy |
| **Output** | A probability from 0 to 1; above 0.5 the customer is marked as likely to leave |

## Run it

```bash
git clone https://github.com/sa-wasay125/Ann-Churn-Classifier
cd Ann-Churn-Classifier
pip install -r requirements.txt
streamlit run app.py
```

## Files

| File | What it is |
|---|---|
| `app.py` | Streamlit form and prediction |
| `ann_model.h5` | Trained Keras model |
| `scaler.pkl`, `one_hot_encoded_geo.pkl`, `label_encoded_gender.pkl` | Preprocessing fitted during training |
| `predictions.ipynb` | Loading the model in a notebook |

A learning project: the training notebook and test scores aren't in this repo, so no accuracy is claimed.
