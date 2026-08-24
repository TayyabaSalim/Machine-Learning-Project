# Scholarship Eligibility Predictor

A machine learning web application that predicts scholarship eligibility and estimates the expected scholarship funding percentage from academic and extracurricular data.

## Overview

The project uses two machine learning models to address separate prediction tasks:

* **Classification:** Predicts whether a student is eligible for a scholarship.
* **Regression:** Estimates the expected scholarship funding percentage.

The trained models are integrated into a Flask web application where users can enter student information and receive predictions through a simple web interface.

## Machine Learning Pipeline

The workflow includes:

1. Data preprocessing and feature preparation
2. Categorical variable encoding using `LabelEncoder`
3. Feature scaling using `StandardScaler`
4. Model training and evaluation
5. Model serialization using `Joblib`
6. Integration of trained models with Flask

### Models

**Scholarship Eligibility — Classification**

* Algorithm: `RandomForestClassifier`
* Output: Scholarship eligibility / award status

**Funding Percentage — Regression**

* Algorithm: `GradientBoostingRegressor`
* Output: Estimated scholarship funding percentage

## Web Application

The Flask application provides an interface for entering student metrics and displaying the model predictions.

The frontend was developed using HTML, CSS, and Bootstrap 5.

## Tech Stack

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Joblib**
* **Flask**
* **HTML5**
* **CSS3**
* **Bootstrap 5**

## Project Structure

```text
├── app.py
├── model/
│   ├── classification_model.pkl
│   ├── regression_model.pkl
│   └── preprocessing files
├── templates/
│   └── index.html
├── static/
│   └── css/
└── README.md
```

## Purpose

This project demonstrates an end-to-end machine learning workflow, from data preprocessing and model development to deploying predictions through a web application.
