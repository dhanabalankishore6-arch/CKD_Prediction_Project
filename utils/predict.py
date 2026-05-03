import joblib
import numpy as np
import tensorflow as tf

from utils.preprocessing import transform_single_input


def load_model_by_name(model_name="rf"):
    model_name = model_name.lower()

    if model_name == "svm":
        return joblib.load("models/svm_model.pkl"), False
    elif model_name == "rf":
        return joblib.load("models/rf_model.pkl"), False
    elif model_name == "xgb":
        return joblib.load("models/xgb_model.pkl"), False
    elif model_name == "dnn":
        return tf.keras.models.load_model("models/dnn_model.h5"), True
    else:
        raise ValueError("Invalid model name. Choose from: svm, rf, xgb, dnn")


def predict_ckd(input_data: dict, model_name="rf"):
    model, is_dnn = load_model_by_name(model_name)
    X_scaled = transform_single_input(input_data)

    if is_dnn:
        probability = float(model.predict(X_scaled, verbose=0)[0][0])
        prediction = 1 if probability >= 0.5 else 0
    else:
        prediction = int(model.predict(X_scaled)[0])
        probability = float(model.predict_proba(X_scaled)[0][1])

    result = "CKD" if prediction == 1 else "Not CKD"

    return {
        "prediction": result,
        "probability": round(probability * 100, 2)
    }
    