# Human Development Index (HDI) Predictor
### A Machine Learning Web Application using Python, Flask & Scikit-learn

---

## 👥 Team Details
| Name | Role | ID |
|------|------|----|
| **Laxmanna Kuruva** | Team Lead | AP24110011940 |
| Harishma Godey | Member | - |
| Joshna Ala | Member | - |
| Sai Deep Reddy Mallidi | Member | - |
| Shaik Sameer | Member | AP24110011452 |

---

## 📌 Project Overview
The **HDI Predictor** is an end-to-end machine learning web application that predicts the **Human Development Index (HDI)** score of any country based on key socio-economic indicators, and classifies it into one of four development tiers: **Very High, High, Medium, or Low**.

---

## 🗂️ Repository Structure
```
1. Brainstorming & Ideation/
2. Requirement Analysis/
3. Project Design Phase/
4. Project Planning Phase/
5. Project Development Phase/
6.Project Testing/
7.Project Documentation/
8.Project Demonstration/
README.md
```

---

## 🛠️ Technology Stack
| Tool | Purpose |
|------|---------|
| Python 3.x | Core programming language |
| Flask | Web framework for deployment |
| Scikit-learn | Linear Regression model |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib + Seaborn | EDA visualizations |
| Pickle | Model serialization |
| Jupyter Notebook | ML pipeline development |

---

## 📊 Model Performance
- **Algorithm:** Linear Regression
- **R-squared Score:** 93.74%
- **Train/Test Split:** 90% / 10% (175 / 20 samples)
- **Features:** Country, Life Expectancy, Mean Years of Schooling, GNI per Capita, Internet Users

---

## 🚀 Setup Instructions
```bash
pip install -r requirements.txt
python app.py
# Open http://127.0.0.1:5000
```

---

## 📁 Project Files
- `app.py` — Flask backend
- `model/HDI.pkl` — Trained model
- `templates/` — HTML pages
- `dataset/HDI.csv` — Dataset
- `notebooks/` — ML pipeline

---

## 🔗 Resources
- [Dataset](https://github.com/Guided-Projects/HumanDevelopmentIndex/tree/main/Dataset)
- [Flask Docs](https://flask.palletsprojects.com/)
- [Scikit-learn Docs](https://scikit-learn.org/stable/)
- [UNDP HDI Data](https://hdr.undp.org/data-center/human-development-index)
