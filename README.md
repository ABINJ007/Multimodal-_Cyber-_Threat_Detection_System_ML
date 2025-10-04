# URL Threat Detection Module

A machine learning-based URL threat detection system using an Autoencoder for anomaly detection. This module identifies malicious URLs by training only on benign URLs and detecting anomalies in reconstruction error.

## Features

- **URL Preprocessing**: Normalizes URLs and removes unnecessary characters
- **Feature Engineering**: Uses character n-gram TF-IDF vectorization (3-5 grams, 5000 features)
- **Autoencoder Model**: Deep neural network with encoder-decoder architecture
- **Anomaly Detection**: Identifies malicious URLs based on reconstruction error threshold
- **Evaluation Metrics**: Provides classification report and ROC-AUC scores
- **Model Persistence**: Save and load trained models for reuse

## Architecture

### Autoencoder Architecture
- **Encoder**: Input → 256 → 128 → 64 units (ReLU activation)
- **Decoder**: 64 → 128 → 256 → Output (Linear activation)
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam

### Detection Logic
1. Train autoencoder only on benign URLs (label=0)
2. Calculate reconstruction error for each sample
3. Set threshold as 95th percentile of benign validation errors
4. URLs with error > threshold are predicted as malicious

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have the dataset in the correct location:
```
Backend/Dataset/malicious_phish.csv
```

## Usage

### Training the Model

```python
from url_threat_detection import URLThreatDetector

# Initialize detector
detector = URLThreatDetector()

# Train the model
detector.train('Backend/Dataset/malicious_phish.csv')

# Save the model
detector.save_model()
```

Or use the training script:
```bash
python train_url_detector.py
```

### Using the Trained Model

```python
from url_threat_detection import URLThreatDetector

# Initialize and load trained model
detector = URLThreatDetector()
detector.load_model('url_threat_model.h5', 'url_vectorizer.pkl')

# Detect malicious URLs
result = detector.detect_url('https://suspicious-site.com')
print(result)
# Output: {'url': 'https://suspicious-site.com', 'prediction': 'Malicious', 'reconstruction_error': 0.123456, 'is_malicious': True}
```

Or use the demo script:
```bash
python demo_url_detection.py
```

## API Reference

### URLThreatDetector

Main class for URL threat detection.

#### Methods

- `load_data(csv_path)`: Load and preprocess data from CSV file
- `train(csv_path, test_size=0.2, epochs=20, batch_size=256)`: Train the model
- `detect_url(url)`: Detect if a single URL is malicious
- `evaluate(csv_path)`: Evaluate the model on test data
- `save_model(model_path, vectorizer_path)`: Save trained model and vectorizer
- `load_model(model_path, vectorizer_path)`: Load trained model and vectorizer

### URLPreprocessor

URL preprocessing utilities.

#### Methods

- `normalize_url(url)`: Normalize URL casing and remove unnecessary characters
- `parse_url_components(url)`: Parse URL components using urllib.parse
- `preprocess_url(url)`: Complete preprocessing pipeline

### URLFeatureExtractor

Feature extraction using TF-IDF vectorization.

#### Methods

- `fit_transform(urls)`: Fit vectorizer and transform URLs to features
- `transform(urls)`: Transform URLs using fitted vectorizer
- `get_feature_names()`: Get feature names from vectorizer

### URLAutoencoder

Autoencoder model for anomaly detection.

#### Methods

- `build_model()`: Build the autoencoder model
- `train(X_train, X_val, epochs=20, batch_size=256)`: Train the model
- `calculate_reconstruction_error(X)`: Calculate reconstruction error
- `set_threshold(X_val, percentile=95)`: Set detection threshold
- `predict(X)`: Predict anomalies based on reconstruction error

## Dataset Format

The CSV file should contain the following columns:
- `url`: The URL string
- `label`: Binary label (0 for benign, 1 for malicious)

Example:
```csv
url,label
https://www.google.com,0
https://malicious-site.com,1
```

## Model Files

After training, the following files are created:
- `url_threat_model.h5`: Trained autoencoder model
- `url_vectorizer.pkl`: Fitted TF-IDF vectorizer
- `url_vectorizer_threshold.pkl`: Detection threshold value

## Performance

The model is trained with the following parameters:
- **Training Data**: 80% of benign URLs
- **Validation Data**: 20% of benign URLs
- **Epochs**: 20
- **Batch Size**: 256
- **Threshold**: 95th percentile of validation reconstruction errors

## Requirements

- Python 3.7+
- TensorFlow 2.8+
- scikit-learn 1.0+
- pandas 1.3+
- numpy 1.21+
- matplotlib 3.5+

## License

This project is part of the Multimodal Cyber Threat Detection System.
