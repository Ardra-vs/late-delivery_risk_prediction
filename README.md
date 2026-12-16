# Late Delivery Risk Prediction

An end-to-end machine learning project that flags orders at risk of late delivery before they ship.

## Dataset
DataCo Smart Supply Chain dataset (180K+ order-item records), available on Kaggle.

## Workflow
- Exploratory data analysis
- Data leakage prevention and order-level train-test split
- Comparison of five classification models
- Hyperparameter tuning and threshold optimisation
- Model explainability with SHAP
- Streamlit app with MySQL to store predictions and actual outcomes

## Final Model
XGBoost with three inputs: shipping mode, scheduled shipment days and order hour.

| Metric (test data) | Score |
|---|---|
| Recall | 70% |
| Precision | 73% |
| ROC-AUC | 0.768 |

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost, SHAP, Streamlit, MySQL

## Project Files
- `app.py`: Streamlit app
- `Late_Delivery_Risk_Prediction.ipynb`: analysis and model training
- `late_delivery_model.json`: trained model
- `late_delivery_meta.json`: features, mappings and threshold
- `schema.sql`: MySQL table setup
- `requirements.txt`: dependencies

## How to Run
1. Install the libraries: `pip install -r requirements.txt`
2. Run `schema.sql` in MySQL
3. Create `.streamlit/secrets.toml` and add `mysql_password = "your_password"`
4. Start the app: `streamlit run app.py`
