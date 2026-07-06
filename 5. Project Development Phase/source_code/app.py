import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
FEATURE_NAMES = [
    "Country",
    "Life expectancy",
    "Mean years of schooling",
    "Gross national income (GNI) per capita",
    "Internet users",
]
NUMERIC_FIELDS = FEATURE_NAMES[1:]
FIELD_RANGES = {
    "Life expectancy": (50, 89),
    "Mean years of schooling": (1, 15),
    "Gross national income (GNI) per capita": (290, 190000),
    "Internet users": (0, 100),
}

app = Flask(__name__)

with open(MODEL_DIR / "HDI.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open(MODEL_DIR / "label_encoder.pkl", "rb") as encoder_file:
    label_encoder = pickle.load(encoder_file)

COUNTRIES = list(label_encoder.classes_)


def classify_hdi(score):
    if 0.300 <= score <= 0.400:
        return "Low"
    if 0.400 < score <= 0.700:
        return "Medium"
    if 0.700 < score <= 0.800:
        return "High"
    if 0.800 < score <= 0.940:
        return "Very High"
    return None


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/Home", methods=["GET", "POST"])
def my_home():
    return render_template("home.html")


@app.route("/Prediction", methods=["GET", "POST"])
def prediction():
    return render_template("indexnew.html", countries=COUNTRIES)


@app.route("/predict", methods=["POST"])
def predict():
    country = request.form.get("Country", "").strip()
    if not country:
        return render_template(
            "resultnew.html",
            prediction_text="Please select a country before requesting a prediction.",
        )

    if country not in COUNTRIES:
        return render_template(
            "resultnew.html",
            prediction_text="The selected country is not available in the trained model.",
        )

    values = {"Country": float(label_encoder.transform([country])[0])}

    try:
        for field in NUMERIC_FIELDS:
            value = float(request.form.get(field, "").strip())
            lower_bound, upper_bound = FIELD_RANGES[field]
            if not lower_bound <= value <= upper_bound:
                return render_template(
                    "resultnew.html",
                    prediction_text=(
                        f"{field} must be between {lower_bound:g} and {upper_bound:g}."
                    ),
                )
            values[field] = value
    except ValueError:
        return render_template(
            "resultnew.html",
            prediction_text="Please enter valid numbers for every indicator.",
        )

    prediction_frame = pd.DataFrame([[values[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
    predicted_score = round(float(model.predict(prediction_frame)[0]), 2)
    category = classify_hdi(predicted_score)

    if category is None:
        prediction_text = "The given values do not match the expected HDI range"
    else:
        prediction_text = f"{category} HDI {predicted_score:.2f}"

    return render_template("resultnew.html", prediction_text=prediction_text)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
