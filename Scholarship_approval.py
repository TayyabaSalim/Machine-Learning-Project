

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, mean_absolute_error


# Load dataset
df = pd.read_csv(r"path")


# Features and targets
features = df[['GPA', 'Test Score', 'Extracurricular Score', 'Volunteer Hours']]
targets = df[['Scholarship Awarded', 'Scholarship Percentage']]


# Split data
x_train, x_test, y_train, y_test = train_test_split(features, targets, test_size=0.2, random_state=0)




le_y = LabelEncoder()
y_train['Scholarship Awarded'] = le_y.fit_transform(y_train['Scholarship Awarded'])
y_test['Scholarship Awarded'] = le_y.transform(y_test['Scholarship Awarded'])


# Standardization
ss = StandardScaler()
x_train_scaled = ss.fit_transform(x_train)
x_test_scaled = ss.transform(x_test)


# Targets split
y_train_class = y_train['Scholarship Awarded']
y_test_class = y_test['Scholarship Awarded']
y_train_reg = y_train['Scholarship Percentage']
y_test_reg = y_test['Scholarship Percentage']


# Train models
clf = RandomForestClassifier()
clf.fit(x_train_scaled, y_train_class)


reg = GradientBoostingRegressor()
reg.fit(x_train_scaled, y_train_reg)


# Evaluate
y_pred_class = clf.predict(x_test_scaled)
y_pred_reg = reg.predict(x_test_scaled)


print("Classification Accuracy:", accuracy_score(y_test_class, y_pred_class))
print("Regression MSE:", mean_squared_error(y_test_reg, y_pred_reg))
print("R² Score:", r2_score(y_test_reg, y_pred_reg))
print("MAE:", mean_absolute_error(y_test_reg, y_pred_reg))


# Save models and transformers
joblib.dump(clf, 'scholarship_classifier.pkl')
joblib.dump(reg, 'scholarship_regressor.pkl')
joblib.dump(le_y, 'label_encoder.pkl')
joblib.dump(ss, 'scaler.pkl')
