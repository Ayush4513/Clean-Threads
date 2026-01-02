"""
Flask API for Spam Classifier
Provides /predict endpoint for spam detection
"""

from flask import Flask, request, jsonify, render_template
import joblib
import re
import os

app = Flask(__name__)

# Global variables for model and preprocessing
model = None
MODEL_PATH = 'spam_classifier_model.pkl'

def load_model():
    """Load the trained model from disk"""
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file '{MODEL_PATH}' not found. "
                "Please run model_trainer.py first to train and save the model."
            )
        model = joblib.load(MODEL_PATH)
    return model

def preprocess_text(text):
    """
    Clean and preprocess text:
    - Convert to lowercase
    - Remove punctuation
    - Remove extra whitespace
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation (keep alphanumeric and spaces)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict endpoint that takes text and returns spam/ham classification
    Expected JSON: {"text": "your message here"}
    Returns: {"prediction": "Spam" or "Ham", "confidence": 0.0-1.0}
    """
    try:
        # Get JSON data from request
        data = request.get_json()
        
        # Check if text is provided
        if not data or 'text' not in data:
            return jsonify({
                'error': 'Missing "text" field in request body'
            }), 400
        
        text = data['text']
        
        # Validate text is not empty
        if not text or not text.strip():
            return jsonify({
                'error': 'Text field cannot be empty'
            }), 400
        
        # Load model if not already loaded
        model = load_model()
        
        # Preprocess the text
        cleaned_text = preprocess_text(text)
        
        if not cleaned_text:
            return jsonify({
                'error': 'Text contains no valid characters after preprocessing'
            }), 400
        
        # Make prediction
        prediction = model.predict([cleaned_text])[0]
        probabilities = model.predict_proba([cleaned_text])[0]
        
        # Get confidence score
        confidence = float(probabilities[prediction])
        
        # Map prediction to label
        label = "Spam" if prediction == 1 else "Ham"
        
        # Return result
        return jsonify({
            'prediction': label,
            'confidence': round(confidence, 4),
            'text': text  # Return original text for reference
        }), 200
        
    except FileNotFoundError as e:
        return jsonify({
            'error': str(e)
        }), 500
    
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        model = load_model()
        return jsonify({
            'status': 'healthy',
            'model_loaded': True
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'model_loaded': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    # Try to load the model at startup
    try:
        load_model()
        print(f"Model loaded successfully from {MODEL_PATH}")
    except FileNotFoundError as e:
        print(f"Warning: {e}")
        print("The API will still start, but predictions will fail until the model is trained.")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)

