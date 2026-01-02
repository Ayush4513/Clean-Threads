# 📧 Spam Classifier

A Python-based machine learning application that classifies text messages as **Spam** or **Ham** (not spam) using a Naive Bayes classifier. The application features a Flask REST API backend and a modern, responsive web frontend built with Tailwind CSS.

## ✨ Features

- **Machine Learning Model**: Naive Bayes classifier trained on SMS Spam Collection dataset
- **Text Preprocessing**: Automatic text cleaning (lowercase, punctuation removal, TF-IDF vectorization)
- **REST API**: Flask-based API with `/predict` endpoint
- **Modern UI**: Clean, responsive web interface with Tailwind CSS
- **Confidence Scores**: Displays prediction confidence percentage
- **Real-time Detection**: Instant spam classification with visual feedback

## 🛠️ Technologies Used

- **Python 3.x**
- **scikit-learn**: Machine learning library for Naive Bayes classifier
- **Flask**: Web framework for API
- **pandas**: Data manipulation
- **TF-IDF Vectorization**: Text feature extraction
- **Tailwind CSS**: Modern, utility-first CSS framework
- **joblib**: Model serialization

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## 🚀 Installation

### Option 1: Using the Installation Script (Windows)

Simply run the provided batch script:

```bash
install_requirements.bat
```

### Option 2: Manual Installation

1. **Upgrade pip:**
   ```bash
   pip install --upgrade pip
   ```

2. **Install dependencies using pre-built wheels (recommended to avoid compilation issues):**
   ```bash
   pip install --only-binary :all: -r requirements.txt
   ```

   Or if you have Microsoft Visual C++ Build Tools installed:
   ```bash
   pip install -r requirements.txt
   ```

### Option 3: Using Conda

If you prefer using Conda:
```bash
conda install scikit-learn pandas flask numpy joblib -c conda-forge
```

## 📁 Project Structure

```
Email Spam/
│
├── app.py                 # Flask API application
├── model_trainer.py       # Script to train and save the model
├── requirements.txt       # Python dependencies
├── install_requirements.bat  # Installation helper script
├── spam_classifier_model.pkl  # Trained model (generated after training)
└── templates/
    └── index.html         # Frontend web interface
```

## 🎯 Usage

### Step 1: Train the Model

First, train the spam classifier model:

```bash
python model_trainer.py
```

This script will:
- Download the SMS Spam Collection dataset from UCI ML Repository
- Preprocess the text data
- Train a Naive Bayes classifier with TF-IDF vectorization
- Save the model as `spam_classifier_model.pkl`
- Display training accuracy and test predictions

**Note:** The model trainer will automatically download the dataset. If the download fails, it will use a sample dataset for demonstration.

### Step 2: Start the Flask Server

Run the Flask application:

```bash
python app.py
```

The server will start on `http://localhost:5000`

### Step 3: Use the Web Interface

1. Open your web browser and navigate to: `http://localhost:5000`
2. Enter or paste a message in the text area
3. Click the **"Check for Spam"** button
4. View the prediction result with confidence score

### Using the API Directly

You can also interact with the API directly using curl or any HTTP client:

**Request:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! You have won a $1000 prize! Click here to claim."}'
```

**Response:**
```json
{
  "prediction": "Spam",
  "confidence": 0.9876,
  "text": "WINNER!! You have won a $1000 prize! Click here to claim."
}
```

## 📡 API Endpoints

### `GET /`
Renders the main web interface.

### `POST /predict`
Classifies text as Spam or Ham.

**Request Body:**
```json
{
  "text": "Your message here"
}
```

**Response:**
```json
{
  "prediction": "Spam" | "Ham",
  "confidence": 0.0-1.0,
  "text": "Original message"
}
```

**Error Response:**
```json
{
  "error": "Error message"
}
```

### `GET /health`
Health check endpoint to verify the API and model are loaded.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## 🔧 Model Details

- **Algorithm**: Multinomial Naive Bayes
- **Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Features**: 
  - Max features: 5000
  - N-gram range: (1, 2) - unigrams and bigrams
  - Min document frequency: 2
  - Max document frequency: 95%
- **Smoothing**: Alpha = 1.0 (Laplace smoothing)

## 📊 Dataset

The model is trained on the **SMS Spam Collection Dataset** from the UCI Machine Learning Repository. The dataset contains:
- SMS messages labeled as "spam" or "ham"
- Used for training and testing the classifier

## 🎨 Frontend Features

- **Responsive Design**: Works on desktop and mobile devices
- **Real-time Feedback**: Loading states and animations
- **Visual Indicators**: Color-coded results (red for spam, green for ham)
- **Confidence Visualization**: Progress bar showing prediction confidence
- **Keyboard Shortcut**: Press `Ctrl+Enter` (or `Cmd+Enter` on Mac) to submit

## 🐛 Troubleshooting

### Issue: "Model file not found"
**Solution:** Make sure you've run `model_trainer.py` first to generate the model file.

### Issue: "Microsoft Visual C++ 14.0 or greater is required"
**Solution:** Use the `--only-binary` flag when installing:
```bash
pip install --only-binary :all: -r requirements.txt
```

### Issue: Port 5000 already in use
**Solution:** Modify `app.py` to use a different port:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```
