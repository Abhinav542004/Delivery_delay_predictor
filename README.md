# Indian Logistics Delivery Delay Predictor

An end-to-end Machine Learning and Streamlit application that predicts whether an Indian e-commerce or logistics shipment is likely to be delivered on time or face a high risk of delay.

**Live App:** [https://deliverydelaypredictor.streamlit.app/](https://deliverydelaypredictor.streamlit.app/)

## Project Structure

```text
Delivery_delay_predictor/
├── data/
│   └── shipments.csv          # Generated synthetic dataset (5,000 rows)
├── models/
│   ├── delay_pipeline.pkl     # Best trained Scikit-learn Pipeline
│   └── metrics.json           # Winning model evaluation metrics & confusion matrix
├── notebooks/
│   └── eda.ipynb              # Executed EDA notebook with charts & takeaways
├── generate_data.py           # Synthetic Indian logistics data generator
├── train.py                   # Preprocessing, model comparison, and training script
├── app.py                     # Wide-layout Streamlit app (Predict Delay & EDA Insights tabs)
├── Project_Report.pdf         # 5-page technical project report
├── requirements.txt           # Project dependencies
└── README.md
```

## Features

Each shipment record contains 7 input features and 1 binary target (`is_delayed`):

| Feature | Type | Values / Range |
| --- | --- | --- |
| `distance_km` | Numeric | `30` to `2200` km |
| `weight_kg` | Numeric | `0.3` to `25.0` kg |
| `order_value_inr` | Numeric | `250` to `35000` INR (₹) |
| `courier_partner` | Categorical | `BlueDart`, `Delhivery`, `DTDC`, `Xpressbees`, `Ecom Express` |
| `origin_hub` | Categorical | `Mumbai`, `Delhi`, `Bengaluru`, `Hyderabad`, `Chennai`, `Kolkata` |
| `payment_mode` | Categorical | `Prepaid`, `COD` |
| `weather_condition` | Categorical | `Clear`, `Rainy`, `Foggy` |

## Streamlit App Tabs

- **Predict Delay**: 2-column form capturing all 7 shipment attributes (`₹` formatted order value), returning `"Likely On-Time"` or `"High Risk of Delay"`, exact delay probability percentage, and a progress bar.
- **EDA & Model Insights**: KPI cards (total shipments, overall delay rate, ROC-AUC, F1-score), interactive Altair charts for delay rate by courier and weather, and a feature coefficient bar chart from the trained pipeline.

## Model Performance

Using an 80/20 stratified train-test split (`random_state=42`) on the 5,000 generated rows (overall delay rate: `49.18%`), a Scikit-learn `Pipeline` with `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) produced:

| Model | Accuracy | F1-score | ROC-AUC |
| --- | --- | --- | --- |
| **LogisticRegression** (selected) | `0.7800` | `0.7800` | `0.8599` |
| RandomForestClassifier | `0.7790` | `0.7827` | `0.8429` |

`train.py` automatically selects the highest ROC-AUC model and saves the full `Pipeline` to `models/delay_pipeline.pkl` along with test metrics in `models/metrics.json`.

## Local Setup & Usage

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Generate the synthetic dataset (`data/shipments.csv`):

   ```bash
   python generate_data.py
   ```

3. Train and save the best model (`models/delay_pipeline.pkl` and `models/metrics.json`):

   ```bash
   python train.py
   ```

4. Launch the Streamlit app:

   ```bash
   streamlit run app.py
   ```
