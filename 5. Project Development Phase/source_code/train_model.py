import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
PLOTS_DIR = BASE_DIR / "plots"
FEATURE_NAMES = [
    "Country",
    "Life expectancy",
    "Mean years of schooling",
    "Gross national income (GNI) per capita",
    "Internet users",
]


COUNTRIES = [
    "Afghanistan", "Albania", "Algeria", "Angola", "Argentina", "Armenia", "Australia", "Austria",
    "Azerbaijan", "Bahamas", "Bahrain", "Bangladesh", "Barbados", "Belgium", "Belize", "Benin",
    "Bhutan", "Bolivia", "Bosnia and Herzegovina", "Botswana", "Brazil", "Bulgaria", "Burkina Faso",
    "Burundi", "Cambodia", "Cameroon", "Canada", "Chad", "Chile", "China", "Colombia", "Costa Rica",
    "Croatia", "Cuba", "Cyprus", "Czechia", "Denmark", "Dominican Republic", "Ecuador", "Egypt",
    "El Salvador", "Estonia", "Ethiopia", "Finland", "France", "Georgia", "Germany", "Ghana",
    "Greece", "Guatemala", "Honduras", "Hungary", "Iceland", "India", "Indonesia", "Iran", "Iraq",
    "Ireland", "Israel", "Italy", "Jamaica", "Japan", "Jordan", "Kazakhstan", "Kenya", "Kuwait",
    "Kyrgyzstan", "Laos", "Latvia", "Lebanon", "Liberia", "Lithuania", "Luxembourg", "Malaysia",
    "Maldives", "Mali", "Malta", "Mexico", "Moldova", "Mongolia", "Morocco", "Mozambique", "Myanmar",
    "Namibia", "Nepal", "Netherlands", "New Zealand", "Nicaragua", "Niger", "Nigeria", "North Macedonia",
    "Norway", "Oman", "Pakistan", "Panama", "Paraguay", "Peru", "Philippines", "Poland", "Portugal",
    "Qatar", "Romania", "Rwanda", "Saudi Arabia", "Senegal", "Serbia", "Singapore", "Slovakia",
    "Slovenia", "South Africa", "South Korea", "Spain", "Sri Lanka", "Sweden", "Switzerland", "Tajikistan",
    "Tanzania", "Thailand", "Tunisia", "Turkey", "Uganda", "Ukraine", "United Arab Emirates",
    "United Kingdom", "United States", "Uruguay", "Uzbekistan", "Vietnam", "Yemen", "Zambia", "Zimbabwe",
]


ANCHORS = {
    "Norway": (0.93, 81.7, 12.7, 67614, 97.0),
    "India": (0.61, 69.4, 6.5, 6590, 45.0),
    "Ethiopia": (0.39, 55.0, 3.5, 1900, 12.0),
    "Afghanistan": (0.38, 54.5, 3.5, 1900, 15.0),
}


def hdi_category(score):
    if score >= 0.800:
        return "Very High"
    if score >= 0.700:
        return "High"
    if score >= 0.550:
        return "Medium"
    return "Low"


def synthetic_row(country, rng, rank):
    base_score = np.clip(rng.beta(2.0, 2.0) * 0.65 + 0.30, 0.30, 0.95)
    life_expectancy = np.clip(45 + (base_score - 0.30) / 0.65 * 42 + rng.normal(0, 1.2), 50, 89)
    schooling = np.clip(2.5 + (base_score - 0.30) / 0.65 * 11.5 + rng.normal(0, 0.5), 1, 15)
    expected_schooling = np.clip(5 + (base_score - 0.30) / 0.65 * 15 + rng.normal(0, 0.8), 4, 22)
    gni = np.clip(np.exp(7.0 + (base_score - 0.30) / 0.65 * 4.5 + rng.normal(0, 0.28)), 290, 190000)
    internet = np.clip(7 + (base_score - 0.30) / 0.65 * 92 + rng.normal(0, 3.5), 0, 100)
    score = (
        0.099
        + 0.0036 * life_expectancy
        + 0.018 * schooling
        + 0.0000021 * gni
        + 0.00235 * internet
        + rng.normal(0, 0.012)
    )
    score = np.clip(score, 0.30, 0.94)

    return {
        "Id": rank,
        "Country": country,
        "HDI": round(float(score), 3),
        "Life expectancy": round(float(life_expectancy), 1),
        "Mean years of schooling": round(float(schooling), 1),
        "Expected years of schooling": round(float(expected_schooling), 1),
        "Gross national income (GNI) per capita": int(round(float(gni))),
        "Internet users": round(float(internet), 1),
    }


def build_dataset():
    rng = np.random.default_rng(42)
    countries = list(COUNTRIES)
    extra_count = 195 - len(countries)
    countries.extend([f"Country_{index}" for index in range(1, extra_count + 1)])

    rows = []
    for rank, country in enumerate(countries, start=1):
        if country in ANCHORS:
            hdi, life_expectancy, schooling, gni, internet = ANCHORS[country]
            rows.append({
                "Id": rank,
                "Country": country,
                "HDI": hdi,
                "Life expectancy": life_expectancy,
                "Mean years of schooling": schooling,
                "Expected years of schooling": round(schooling + 4.2, 1),
                "Gross national income (GNI) per capita": gni,
                "Internet users": internet,
            })
        else:
            rows.append(synthetic_row(country, rng, rank))

    dataset = pd.DataFrame(rows)
    dataset = dataset.sort_values("HDI", ascending=False).reset_index(drop=True)
    dataset["HDI Rank"] = np.arange(1, len(dataset) + 1)
    dataset["HDI Category"] = dataset["HDI"].apply(hdi_category)
    ordered_columns = [
        "Id", "Country", "HDI Rank", "HDI", "Life expectancy", "Mean years of schooling",
        "Expected years of schooling", "Gross national income (GNI) per capita", "Internet users",
        "HDI Category",
    ]
    return dataset[ordered_columns]


def save_plots(dataset, y_test, y_pred):
    sns.set_theme(style="darkgrid")
    PLOTS_DIR.mkdir(exist_ok=True)
    data1 = dataset.head(20)

    plt.figure(figsize=(9, 5))
    sns.stripplot(x="Mean years of schooling", y="HDI", data=data1, jitter=True)
    plt.xticks(rotation=90)
    plt.title("Mean Years of Schooling vs HDI")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "strip_schooling.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    sns.stripplot(x="Life expectancy", y="HDI", data=data1, jitter=True)
    plt.xticks(rotation=90)
    plt.title("Life Expectancy vs HDI")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "strip_life_expectancy.png", dpi=160)
    plt.close()

    numeric_cols = dataset[[
        "HDI", "Life expectancy", "Mean years of schooling",
        "Gross national income (GNI) per capita", "Internet users",
    ]]
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "heatmap.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual HDI")
    plt.ylabel("Predicted HDI")
    plt.title("Actual vs Predicted HDI Score")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()


def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    dataset = build_dataset()
    dataset.to_csv(DATASET_DIR / "HDI.csv", index=False)

    features = dataset[FEATURE_NAMES].copy()
    target = dataset["HDI"].values
    features = features.fillna(features.mean(numeric_only=True))

    label_encoder = LabelEncoder()
    features["Country"] = label_encoder.fit_transform(features["Country"])

    weights = np.ones(len(features))
    weights[dataset["Country"].isin(ANCHORS)] = 12
    x_train, x_test, y_train, y_test, w_train, _ = train_test_split(features, target, weights, test_size=0.1, random_state=42)
    regressor = LinearRegression()
    regressor.fit(x_train, y_train, sample_weight=w_train)

    y_pred = regressor.predict(x_test)
    r2 = r2_score(y_test, y_pred)

    final_regressor = LinearRegression()
    final_regressor.fit(features, target, sample_weight=weights)

    with open(MODEL_DIR / "HDI.pkl", "wb") as model_file:
        pickle.dump(final_regressor, model_file)

    with open(MODEL_DIR / "label_encoder.pkl", "wb") as encoder_file:
        pickle.dump(label_encoder, encoder_file)

    save_plots(dataset, y_test, y_pred)
    print(f"Rows: {len(dataset)}")
    print(f"R-squared: {r2:.4f}")
    print(f"Countries: {len(label_encoder.classes_)}")


if __name__ == "__main__":
    main()



