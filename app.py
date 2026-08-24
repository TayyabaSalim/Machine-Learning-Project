from flask import Flask, request, render_template_string
import joblib
import numpy as np


# Load saved models and transformers
clf = joblib.load("scholarship_classifier.pkl")
reg = joblib.load("scholarship_regressor.pkl")
le_y = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")


app = Flask(__name__)


# Home page (form)
@app.route("/")
def index():
   return render_template_string("""
   <!DOCTYPE html>
   <html lang="en">
   <head>
       <meta charset="UTF-8">
       <title>Scholarship Predictor</title>
       <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
       <style>
           body {
               background: linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%);
               font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
               color: #444;
               min-height: 100vh;
           }
           .soft-card {
               background: #ffffffcc;
               backdrop-filter: blur(6px);
               border-radius: 20px;
               border: none;
           }
           h1 {
               color: #5c6bc0;
               font-weight: bold;
           }
           .btn-custom {
               background: linear-gradient(135deg, #81ecec, #74b9ff);
               border: none;
               color: white;
               font-weight: bold;
               border-radius: 12px;
               transition: 0.3s;
           }
           .btn-custom:hover {
               background: linear-gradient(135deg, #74b9ff, #a29bfe);
           }
       </style>
   </head>
   <body>
       <div class="container text-center mt-5">
           <div class="card shadow-lg p-4 soft-card">
               <h1 class="mb-4">🎓 Scholarship Predictor</h1>
               <form method="POST" action="/predict" class="text-start">
                   <div class="mb-3">
                       <label class="form-label">GPA</label>
                       <input type="number" step="0.01" class="form-control" name="gpa" required>
                   </div>
                   <div class="mb-3">
                       <label class="form-label">Test Score</label>
                       <input type="number" class="form-control" name="test_score" required>
                   </div>
                   <div class="mb-3">
                       <label class="form-label">Extracurricular Score</label>
                       <input type="number" class="form-control" name="extracurricular" required>
                   </div>
                   <div class="mb-3">
                       <label class="form-label">Volunteer Hours</label>
                       <input type="number" class="form-control" name="volunteer" required>
                   </div>
                   <button type="submit" class="btn btn-lg btn-custom w-100 mt-3">Predict 🎯</button>
               </form>
           </div>
       </div>
   </body>
   </html>
   """)


# Prediction page
@app.route("/predict", methods=["POST"])
def predict():
   try:
       gpa = float(request.form["gpa"])
       test_score = float(request.form["test_score"])
       extracurricular = float(request.form["extracurricular"])
       volunteer = float(request.form["volunteer"])


       # Prepare input
       features = np.array([[gpa, test_score, extracurricular, volunteer]])
       features_scaled = scaler.transform(features)


       # Predictions
       awarded_pred = clf.predict(features_scaled)[0]
       awarded_label = le_y.inverse_transform([awarded_pred])[0]
       percentage_pred = reg.predict(features_scaled)[0]


       return render_template_string(f"""
       <!DOCTYPE html>
       <html lang="en">
       <head>
           <meta charset="UTF-8">
           <title>Scholarship Result</title>
           <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
           <style>
               body {{
                   background: linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%);
                   font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                   color: #444;
                   min-height: 100vh;
               }}
               .result-card {{
                   background: #ffffffcc;
                   backdrop-filter: blur(6px);
                   border-radius: 20px;
                   border: none;
               }}
               h2 {{
                   color: #d86c70;
                   font-weight: bold;
               }}
               .btn-back {{
                   background: linear-gradient(135deg, #a29bfe, #81ecec);
                   border: none;
                   color: white;
                   font-weight: bold;
                   border-radius: 12px;
                   transition: 0.3s;
               }}
               .btn-back:hover {{
                   background: linear-gradient(135deg, #74b9ff, #55efc4);
               }}
               .progress {{
                   height: 25px;
                   border-radius: 12px;
               }}
               .progress-bar {{
                   font-weight: bold;
               }}
           </style>
       </head>
       <body>
           <div class="container text-center mt-5">
               <div class="card shadow-lg p-4 result-card">
                   <h2 class="mb-4">🎉 Prediction Result</h2>
                   <p><strong>GPA:</strong> {gpa}</p>
                   <p><strong>Test Score:</strong> {test_score}</p>
                   <p><strong>Extracurricular Score:</strong> {extracurricular}</p>
                   <p><strong>Volunteer Hours:</strong> {volunteer}</p>
                   <hr>
                   <h4 class="mt-3">🏆 Scholarship Awarded:
                       <span class="badge bg-warning text-dark">{awarded_label}</span>
                   </h4>
                   <h4 class="mt-3">📊 Scholarship Percentage:</h4>
                   <div class="progress mt-2">
                       <div class="progress-bar bg-success" role="progressbar"
                            style="width: {round(percentage_pred,2)}%;"
                            aria-valuenow="{round(percentage_pred,2)}" aria-valuemin="0" aria-valuemax="100">
                            {round(percentage_pred,2)}%
                       </div>
                   </div>
                   <a href="/" class="btn btn-back mt-4">🔙 Try Again</a>
               </div>
           </div>
       </body>
       </html>
       """)
   except Exception as e:
       return f"Error: {e}"


if __name__ == "__main__":
   app.run(debug=True)



