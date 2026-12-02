from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/model.pkl")

FEATURES = [
    "make",
    "model",
    "year",
    "engine_fuel_type",
    "engine_hp",
    "engine_cylinders",
    "transmission_type",
    "driven_wheels",
    "number_of_doors",
    "market_category",
    "vehicle_size",
    "vehicle_style",
    "highway_mpg",
    "city_mpg",
    "popularity",
]


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with Preprocessor and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Preprocessor" in step_names, "Pipeline missing 'Preprocessor' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model):
    """Test single-car inference and verify expm1 conversion produces a valid MSRP."""
    sample = pd.DataFrame(
        [[
            "BMW", "1 Series M", 2011, "premium unleaded (required)",
            335.0, 6.0, "MANUAL", "rear wheel drive", 2.0,
            "Factory Tuner,Luxury,High-Performance", "Compact", "Coupe",
            26, 19, 3916,
        ]],
        columns=FEATURES,
    )
    log_pred = model.predict(sample)
    assert len(log_pred) == 1

    actual_price = float(np.expm1(log_pred[0]))
    assert np.isfinite(actual_price), "Predicted MSRP is not finite"
    assert 1_000.0 <= actual_price <= 3_000_000.0, f"Unrealistic predicted MSRP: ${actual_price:,.2f}"


def test_batch_inference_and_unknown_category_handling(model):
    """Test batch inference including unseen categorical values (OneHotEncoder handle_unknown='ignore')."""
    batch = pd.DataFrame(
        [
            [
                "Toyota", "Camry", 2017, "regular unleaded",
                178.0, 4.0, "AUTOMATIC", "front wheel drive", 4.0,
                "Unknown", "Midsize", "Sedan", 33, 24, 2031,
            ],
            [
                "Porsche", "911", 2016, "premium unleaded (required)",
                400.0, 6.0, "AUTOMATED_MANUAL", "all wheel drive", 2.0,
                "Luxury,High-Performance", "Compact", "Coupe", 27, 19, 1715,
            ],
            [
                "UnseenBrandXYZ", "FutureModel", 2025, "electric",
                250.0, 0.0, "DIRECT_DRIVE", "all wheel drive", 4.0,
                "Unknown", "Midsize", "Sedan", 110, 120, 500,
            ],
        ],
        columns=FEATURES,
    )

    log_preds = model.predict(batch)
    assert len(log_preds) == 3

    prices = np.expm1(log_preds)
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0), "All predicted MSRP values must be positive"


def test_prediction_determinism(model):
    """Ensure identical vehicle inputs yield identical MSRP predictions."""
    sample = pd.DataFrame(
        [[
            "Honda", "Civic", 2016, "regular unleaded",
            158.0, 4.0, "AUTOMATIC", "front wheel drive", 4.0,
            "Unknown", "Compact", "Sedan", 41, 31, 2202,
        ]],
        columns=FEATURES,
    )
    pred_1 = float(np.expm1(model.predict(sample)[0]))
    pred_2 = float(np.expm1(model.predict(sample)[0]))
    assert np.isclose(pred_1, pred_2, atol=1e-6)