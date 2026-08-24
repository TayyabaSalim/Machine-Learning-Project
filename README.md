# 🎓 End-to-End Scholarship Eligibility Predictor

An end-to-end machine learning project and web application built to predict student scholarship eligibility (Classification) and calculate expected scholarship funding percentage (Regression) based on academic performance and extracurricular engagement.

---

## 🚀 Features

* **Dual-Model Architecture:**
  * **Classification:** Uses `RandomForestClassifier` to predict binary/categorical scholarship award status[cite: 10].
  * **Regression:** Uses `GradientBoostingRegressor` to estimate expected scholarship funding percentages[cite: 10].
* **Feature Engineering Pipeline:** Incorporates feature scaling via `StandardScaler` and target encoding via `LabelEncoder`[cite: 10].
* **Interactive Flask Web App:** Custom Bootstrap-styled interface allowing users to input student metrics and receive real-time inference.

---

## 🛠️ Tech Stack

* **Machine Learning & Data Processing:** Python, Pandas, NumPy, Scikit-learn, Joblib[cite: 10, 11]
* **Web Framework:** Flask[cite: 11]
* **Frontend:** HTML5, CSS3, Bootstrap 5[cite: 11]
