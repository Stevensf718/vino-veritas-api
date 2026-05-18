"""
VinoVeritas — Wine Quality Prediction API
Flask REST API serving a trained Logistic Regression classifier.
POST /predict  →  {"quality_prediction": "Good Quality" | "Bad Quality",
                   "confidence": 0.87}
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from the frontend

# ── Load model artifacts at startup ──────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'vino_veritas_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

FEATURE_ORDER = [
    'fixed acidity',
    'volatile acidity',
    'citric acid',
    'residual sugar',
    'chlorides',
    'free sulfur dioxide',
    'total sulfur dioxide',
    'density',
    'pH',
    'sulphates',
    'alcohol',
]


@app.route('/', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'VinoVeritas API is running',
        'model':  'Logistic Regression — Wine Quality Classifier',
        'endpoint': 'POST /predict'
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accept 11 wine physicochemical features via JSON and return
    a binary quality prediction with confidence score.

    Expected JSON body:
    {
        "fixed acidity": 7.4,
        "volatile acidity": 0.7,
        "citric acid": 0.0,
        "residual sugar": 1.9,
        "chlorides": 0.076,
        "free sulfur dioxide": 11.0,
        "total sulfur dioxide": 34.0,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4
    }
    """
    try:
        data = request.get_json(force=True)

        # Validate all required features are present
        missing = [f for f in FEATURE_ORDER if f not in data]
        if missing:
            return jsonify({'error': f'Missing features: {missing}'}), 400

        # Build feature vector in correct order
        features = np.array([[float(data[f]) for f in FEATURE_ORDER]])

        # Scale and predict
        features_scaled = scaler.transform(features)
        prediction      = model.predict(features_scaled)[0]
        probabilities   = model.predict_proba(features_scaled)[0]
        confidence      = float(max(probabilities))

        label = 'Good Quality' if prediction == 1 else 'Bad Quality'

        return jsonify({
            'quality_prediction': label,
            'confidence':         round(confidence, 4),
            'probabilities': {
                'bad_quality':  round(float(probabilities[0]), 4),
                'good_quality': round(float(probabilities[1]), 4),
            }
        })

    except (ValueError, TypeError) as e:
        return jsonify({'error': f'Invalid input: {str(e)}'}), 422
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
