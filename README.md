# Car Price Prediction (End-to-End MLOps Project)

An end-to-end Machine Learning web application built with **Streamlit**, **Scikit-Learn**, **Optuna**, **MLflow**, and **DVC** to predict car MSRP prices based on vehicle specifications.

## Project Structure
- `app.py`: Streamlit web application for real-time car price prediction and drift monitoring.
- `src/`: Modular pipeline scripts (data ingestion, preprocessing, feature engineering, model building, hyperparameter tuning).
- `dvc.yaml` & `params.yaml`: Reproducible DVC pipeline configuration and hyperparameters.
- `tests/`: Automated unit tests using `pytest`.
- `Dockerfile`: Container configuration for portable deployment.

## Tech Stack
- **Language:** Python
- **ML & Tuning:** Scikit-Learn, Optuna, Joblib, Pandas, NumPy, SciPy
- **Experiment Tracking & Pipeline:** MLflow, DVC
- **Web App & Testing:** Streamlit, Pytest

## Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/SamikshyaJoshi/car_price_prediction.git](https://github.com/SamikshyaJoshi/car_price_prediction.git)
   cd car_price_prediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
  
## Live Demo  
https://carpriceprediction-jagpqoxgvq6s7nbl32uky4.streamlit.app  
