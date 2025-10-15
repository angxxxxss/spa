from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
MODEL_FOLDER = "models"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)

def train_model(df, algorithm):
    target_col = "NObeyesdad"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    le = LabelEncoder()
    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = le.fit_transform(X[col])
    y = le.fit_transform(y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {"C": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(), {"max_depth": [3, 5, 10, None]}),
        "Random Forest": (RandomForestClassifier(), {"n_estimators": [50, 100, 200]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7]})
    }

    model, params = models[algorithm]
    grid = GridSearchCV(model, params, cv=3, scoring="accuracy", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    model_path = os.path.join(MODEL_FOLDER, "best_model.pkl")
    joblib.dump(best_model, model_path)

    return {
        "best_params": grid.best_params_,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_file():
    file = request.files["file"]
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    if file.filename.endswith(".json"):
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path)

    preview = df.head().to_dict(orient="records")
    return jsonify({"columns": list(df.columns), "preview": preview})

@app.route("/train", methods=["POST"])
def train():
    file = request.files["file"]
    algorithm = request.form["algorithm"]
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    if file.filename.endswith(".json"):
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path)

    result = train_model(df, algorithm)
    return jsonify(result)

@app.route("/download_model")
def download_model():
    model_path = os.path.join(MODEL_FOLDER, "best_model.pkl")
    if os.path.exists(model_path):
        return send_file(model_path, as_attachment=True)
    return jsonify({"error": "Nessun modello addestrato trovato."}), 404

if __name__ == "__main__":
    app.run(debug=True)
