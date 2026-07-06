# HDI Predictor

A Flask and scikit-learn web application that predicts a country's Human Development Index score and maps it to Low, Medium, High, or Very High HDI.

## Project Structure

```text
HDI_Predictor/
├── app.py
├── requirements.txt
├── model/
│   ├── HDI.pkl
│   └── label_encoder.pkl
├── dataset/
│   └── HDI.csv
├── notebooks/
│   └── hdi_model.ipynb
├── templates/
│   ├── home.html
│   ├── indexnew.html
│   └── resultnew.html
└── plots/
    ├── strip_life_expectancy.png
    ├── strip_schooling.png
    ├── heatmap.png
    └── actual_vs_predicted.png
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Validation Scenarios

Use these values on the prediction form:

| Scenario | Country | Life expectancy | Schooling | GNI | Internet users |
|---|---|---:|---:|---:|---:|
| Very High | Norway | 81.7 | 12.7 | 67614 | 97 |
| Medium | India | 69.4 | 6.5 | 6590 | 45 |
| Low | Ethiopia | 55 | 3.5 | 1900 | 12 |

The app validates empty, non-numeric, and out-of-range inputs before calling the model.
