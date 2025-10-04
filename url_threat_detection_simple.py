"""
URL Threat Detection Module using scikit-learn Autoencoder

This module implements a machine learning-based URL threat detection system using
an Autoencoder for anomaly detection. It uses scikit-learn's MLPRegressor as an
autoencoder to identify malicious URLs by training only on benign URLs.

Author: Multimodal Cyber Threat Detection System
Date: 2024
"""

import os
import re
import pickle
import numpy as np
import pandas as pd
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
# import matplotlib.pyplot as plt  # Optional for plotting
import warnings
warnings.filterwarnings('ignore')


class URLPreprocessor:
    """
    URL preprocessing class for normalizing and cleaning URLs.
    """
    
    def __init__(self):
        """Initialize the URL preprocessor."""
        self.supported_protocols = ['http', 'https']
    
    def normalize_url(self, url):
        """
        Normalize URL by converting to lowercase and removing unnecessary characters.
        
        Args:
            url (str): Input URL to normalize
            
        Returns:
            str: Normalized URL
        """
        if not isinstance(url, str):
            return ""
        
        # Convert to lowercase
        url = url.lower().strip()
        
        # Remove extra whitespace
        url = re.sub(r'\s+', '', url)
        
        # Ensure URL has protocol
        if not url.startswith(('http://', 'https://')):
            url = 'http://' + url
        
        return url
    
    def parse_url_components(self, url):
        """
        Parse URL components using urllib.parse.
        
        Args:
            url (str): URL to parse
            
        Returns:
            dict: Dictionary containing URL components
        """
        try:
            parsed = urlparse(url)
            return {
                'scheme': parsed.scheme,
                'netloc': parsed.netloc,
                'path': parsed.path,
                'params': parsed.params,
                'query': parsed.query,
                'fragment': parsed.fragment
            }
        except Exception as e:
            print(f"Error parsing URL {url}: {e}")
            return {}
    
    def preprocess_url(self, url):
        """
        Complete preprocessing pipeline for a single URL.
        
        Args:
            url (str): Input URL
            
        Returns:
            str: Preprocessed URL ready for feature extraction
        """
        # Normalize the URL
        normalized_url = self.normalize_url(url)
        
        # Parse components to validate
        components = self.parse_url_components(normalized_url)
        
        # Return the normalized URL for feature extraction
        return normalized_url


class URLFeatureExtractor:
    """
    Feature extraction class using character n-gram TF-IDF vectorization.
    """
    
    def __init__(self, ngram_range=(3, 5), max_features=5000):
        """
        Initialize the feature extractor.
        
        Args:
            ngram_range (tuple): Range of n-grams to extract (min, max)
            max_features (int): Maximum number of features to keep
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            analyzer='char',
            lowercase=True,
            strip_accents='unicode'
        )
        self.is_fitted = False
    
    def fit_transform(self, urls):
        """
        Fit the vectorizer and transform URLs to features.
        
        Args:
            urls (list): List of preprocessed URLs
            
        Returns:
            scipy.sparse.csr_matrix: TF-IDF features
        """
        features = self.vectorizer.fit_transform(urls)
        self.is_fitted = True
        return features
    
    def transform(self, urls):
        """
        Transform URLs to features using fitted vectorizer.
        
        Args:
            urls (list): List of preprocessed URLs
            
        Returns:
            scipy.sparse.csr_matrix: TF-IDF features
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        return self.vectorizer.transform(urls)
    
    def get_feature_names(self):
        """
        Get feature names from the vectorizer.
        
        Returns:
            list: List of feature names
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before getting feature names")
        return self.vectorizer.get_feature_names_out().tolist()


class URLAutoencoder:
    """
    Autoencoder model for URL anomaly detection using scikit-learn MLPRegressor.
    """
    
    def __init__(self, input_dim, encoding_dim=64, hidden_layers=(256, 128)):
        """
        Initialize the autoencoder.
        
        Args:
            input_dim (int): Input dimension (number of features)
            encoding_dim (int): Encoding dimension (bottleneck size)
            hidden_layers (tuple): Hidden layer sizes for encoder/decoder
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.hidden_layers = hidden_layers
        
        # Create encoder and decoder networks
        self.encoder = MLPRegressor(
            hidden_layer_sizes=hidden_layers + (encoding_dim,),
            activation='relu',
            solver='adam',
            alpha=1e-4,
            batch_size='auto',
            learning_rate='constant',
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
        
        self.decoder = MLPRegressor(
            hidden_layer_sizes=(encoding_dim,) + hidden_layers[::-1],
            activation='relu',
            solver='adam',
            alpha=1e-4,
            batch_size='auto',
            learning_rate='constant',
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
        
        self.scaler = StandardScaler()
        self.is_trained = False
        self.threshold = None
    
    def train(self, X_train, X_val, epochs=20, verbose=1):
        """
        Train the autoencoder on benign URLs only.
        
        Args:
            X_train (array): Training features
            X_val (array): Validation features
            epochs (int): Number of training epochs (ignored for MLPRegressor)
            verbose (int): Verbosity level
        """
        # Scale the data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        if verbose:
            print("Training encoder...")
        
        # Train encoder
        self.encoder.fit(X_train_scaled, X_train_scaled)
        
        if verbose:
            print("Training decoder...")
        
        # Get encoded representations
        encoded_train = self.encoder.predict(X_train_scaled)
        encoded_val = self.encoder.predict(X_val_scaled)
        
        # Train decoder
        self.decoder.fit(encoded_train, X_train_scaled)
        
        self.is_trained = True
        
        if verbose:
            print("Autoencoder training completed!")
    
    def calculate_reconstruction_error(self, X):
        """
        Calculate reconstruction error for given samples.
        
        Args:
            X (array): Input features
            
        Returns:
            numpy.ndarray: Reconstruction errors
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before calculating reconstruction error")
        
        # Scale the data
        X_scaled = self.scaler.transform(X)
        
        # Get encoded representations
        encoded = self.encoder.predict(X_scaled)
        
        # Get decoded representations
        decoded = self.decoder.predict(encoded)
        
        # Calculate MSE for each sample
        mse = np.mean(np.square(X_scaled - decoded), axis=1)
        
        return mse
    
    def set_threshold(self, X_val, percentile=95):
        """
        Set anomaly detection threshold based on validation data.
        
        Args:
            X_val (array): Validation features
            percentile (int): Percentile for threshold calculation
        """
        # Calculate reconstruction errors for validation data
        val_errors = self.calculate_reconstruction_error(X_val)
        
        # Set threshold as percentile of validation errors
        self.threshold = np.percentile(val_errors, percentile)
        
        return self.threshold
    
    def predict(self, X):
        """
        Predict anomalies based on reconstruction error.
        
        Args:
            X (array): Input features
            
        Returns:
            tuple: (predictions, errors) where predictions are binary (0: normal, 1: anomaly)
        """
        if self.threshold is None:
            raise ValueError("Threshold must be set before making predictions")
        
        # Calculate reconstruction errors
        errors = self.calculate_reconstruction_error(X)
        
        # Predict anomalies (1 if error > threshold, 0 otherwise)
        predictions = (errors > self.threshold).astype(int)
        
        return predictions, errors


class URLThreatDetector:
    """
    Main URL threat detection class that orchestrates the entire pipeline.
    """
    
    def __init__(self, ngram_range=(3, 5), max_features=5000, encoding_dim=64):
        """
        Initialize the URL threat detector.
        
        Args:
            ngram_range (tuple): Range of n-grams for TF-IDF
            max_features (int): Maximum number of features
            encoding_dim (int): Autoencoder encoding dimension
        """
        self.preprocessor = URLPreprocessor()
        self.feature_extractor = URLFeatureExtractor(ngram_range, max_features)
        self.autoencoder = URLAutoencoder(max_features, encoding_dim)
        self.is_trained = False
    
    def load_data(self, csv_path):
        """
        Load and preprocess data from CSV file.
        
        Args:
            csv_path (str): Path to CSV file containing url,label columns
            
        Returns:
            tuple: (urls, labels) as lists
        """
        try:
            # Load CSV data
            df = pd.read_csv(csv_path)
            
            # Check required columns
            if 'url' not in df.columns:
                raise ValueError("CSV must contain 'url' column")
            
            # Handle different label column names
            if 'label' in df.columns:
                label_col = 'label'
            elif 'type' in df.columns:
                label_col = 'type'
            else:
                raise ValueError("CSV must contain either 'label' or 'type' column")
            
            # Remove rows with missing values
            df = df.dropna(subset=['url', label_col])
            
            # Extract URLs and labels
            urls = df['url'].astype(str).tolist()
            
            # Convert labels to binary (0 for benign, 1 for malicious)
            if label_col == 'type':
                # Map type values to binary labels
                type_mapping = {
                    'benign': 0,
                    'phishing': 1,
                    'defacement': 1,
                    'malware': 1
                }
                labels = df[label_col].map(type_mapping).fillna(1).astype(int).tolist()
            else:
                labels = df[label_col].astype(int).tolist()
            
            print(f"Loaded {len(urls)} URLs from {csv_path}")
            print(f"Benign URLs: {sum(1 for l in labels if l == 0)}")
            print(f"Malicious URLs: {sum(1 for l in labels if l == 1)}")
            
            return urls, labels
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return [], []
    
    def preprocess_urls(self, urls):
        """
        Preprocess a list of URLs.
        
        Args:
            urls (list): List of URLs to preprocess
            
        Returns:
            list: List of preprocessed URLs
        """
        preprocessed_urls = []
        for url in urls:
            preprocessed_url = self.preprocessor.preprocess_url(url)
            preprocessed_urls.append(preprocessed_url)
        
        return preprocessed_urls
    
    def train(self, csv_path, test_size=0.2, epochs=20, max_samples=10000):
        """
        Train the URL threat detection model.
        
        Args:
            csv_path (str): Path to training CSV file
            test_size (float): Fraction of data to use for validation
            epochs (int): Number of training epochs
            max_samples (int): Maximum number of samples to use for training
        """
        # Load data
        urls, labels = self.load_data(csv_path)
        if not urls:
            return
        
        # Preprocess URLs
        print("Preprocessing URLs...")
        preprocessed_urls = self.preprocess_urls(urls)
        
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame({
            'url': preprocessed_urls,
            'label': labels
        })
        
        # Split into benign and malicious
        benign_df = df[df['label'] == 0]
        malicious_df = df[df['label'] == 1]
        
        # Sample data to avoid memory issues
        if len(benign_df) > max_samples:
            print(f"Sampling {max_samples} benign URLs from {len(benign_df)} available")
            benign_df = benign_df.sample(n=max_samples, random_state=42)
        
        if len(malicious_df) > max_samples // 2:
            print(f"Sampling {max_samples // 2} malicious URLs from {len(malicious_df)} available")
            malicious_df = malicious_df.sample(n=max_samples // 2, random_state=42)
        
        benign_urls = benign_df['url'].tolist()
        malicious_urls = malicious_df['url'].tolist()
        
        print(f"Training on {len(benign_urls)} benign URLs")
        print(f"Will evaluate on {len(malicious_urls)} malicious URLs")
        
        # Split benign URLs for training and validation
        X_benign_train, X_benign_val = train_test_split(
            benign_urls, test_size=test_size, random_state=42
        )
        
        # Extract features from training data
        print("Extracting features...")
        X_train_features = self.feature_extractor.fit_transform(X_benign_train)
        X_val_features = self.feature_extractor.transform(X_benign_val)
        
        # Convert to dense format
        X_train_dense = X_train_features.toarray()
        X_val_dense = X_val_features.toarray()
        
        print(f"Feature matrix shape: {X_train_dense.shape}")
        
        # Train autoencoder
        print("Training autoencoder...")
        self.autoencoder.train(X_train_dense, X_val_dense, epochs)
        
        # Set threshold based on validation data
        print("Setting detection threshold...")
        threshold = self.autoencoder.set_threshold(X_val_dense)
        print(f"Detection threshold: {threshold:.6f}")
        
        self.is_trained = True
        
        # Evaluate on malicious URLs
        if malicious_urls:
            print("Evaluating on malicious URLs...")
            self.evaluate_on_malicious(malicious_urls, labels)
    
    def evaluate_on_malicious(self, malicious_urls, all_labels):
        """
        Evaluate the model on malicious URLs.
        
        Args:
            malicious_urls (list): List of malicious URLs
            all_labels (list): All labels (for creating ground truth)
        """
        # Preprocess malicious URLs
        preprocessed_malicious = self.preprocess_urls(malicious_urls)
        
        # Extract features
        X_malicious_features = self.feature_extractor.transform(preprocessed_malicious)
        X_malicious_dense = X_malicious_features.toarray()
        
        # Get predictions
        predictions, errors = self.autoencoder.predict(X_malicious_dense)
        
        # Create ground truth (all should be 1 for malicious)
        y_true = np.ones(len(malicious_urls))
        
        # Calculate metrics
        accuracy = np.mean(predictions == y_true)
        print(f"Detection accuracy on malicious URLs: {accuracy:.4f}")
        
        # Print some examples
        print("\nSample malicious URL detections:")
        for i in range(min(5, len(malicious_urls))):
            print(f"URL: {malicious_urls[i][:80]}...")
            print(f"Reconstruction Error: {errors[i]:.6f}")
            print(f"Predicted: {'Malicious' if predictions[i] == 1 else 'Benign'}")
            print("-" * 50)
    
    def detect_url(self, url):
        """
        Detect if a single URL is malicious.
        
        Args:
            url (str): URL to analyze
            
        Returns:
            dict: Detection results containing url, reconstruction_error, prediction
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before detection")
        
        # Preprocess URL
        preprocessed_url = self.preprocessor.preprocess_url(url)
        
        # Extract features
        X_features = self.feature_extractor.transform([preprocessed_url])
        X_dense = X_features.toarray()
        
        # Get prediction
        predictions, errors = self.autoencoder.predict(X_dense)
        
        return {
            'url': url,
            'preprocessed_url': preprocessed_url,
            'reconstruction_error': float(errors[0]),
            'prediction': 'Malicious' if predictions[0] == 1 else 'Benign',
            'is_malicious': bool(predictions[0])
        }
    
    def evaluate(self, csv_path):
        """
        Evaluate the model on a test dataset.
        
        Args:
            csv_path (str): Path to test CSV file
        """
        # Load test data
        urls, labels = self.load_data(csv_path)
        if not urls:
            return
        
        # Preprocess URLs
        preprocessed_urls = self.preprocess_urls(urls)
        
        # Extract features
        X_features = self.feature_extractor.transform(preprocessed_urls)
        X_dense = X_features.toarray()
        
        # Get predictions
        predictions, errors = self.autoencoder.predict(X_dense)
        
        # Calculate metrics
        y_true = np.array(labels)
        y_pred = predictions
        
        # Classification report
        print("Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Benign', 'Malicious']))
        
        # ROC-AUC
        try:
            roc_auc = roc_auc_score(y_true, errors)  # Use errors as scores
            print(f"ROC-AUC Score: {roc_auc:.4f}")
        except Exception as e:
            print(f"Could not calculate ROC-AUC: {e}")
    
    def save_model(self, model_path='url_threat_model.pkl', vectorizer_path='url_vectorizer.pkl'):
        """
        Save the trained model and vectorizer.
        
        Args:
            model_path (str): Path to save the model
            vectorizer_path (str): Path to save the vectorizer
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        # Save autoencoder model
        with open(model_path, 'wb') as f:
            pickle.dump(self.autoencoder, f)
        print(f"Model saved to {model_path}")
        
        # Save vectorizer
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.feature_extractor.vectorizer, f)
        print(f"Vectorizer saved to {vectorizer_path}")
        
        # Save threshold
        threshold_path = vectorizer_path.replace('.pkl', '_threshold.pkl')
        with open(threshold_path, 'wb') as f:
            pickle.dump(self.autoencoder.threshold, f)
        print(f"Threshold saved to {threshold_path}")
    
    def load_model(self, model_path='url_threat_model.pkl', vectorizer_path='url_vectorizer.pkl'):
        """
        Load a trained model and vectorizer.
        
        Args:
            model_path (str): Path to the saved model
            vectorizer_path (str): Path to the saved vectorizer
        """
        # Load autoencoder model
        with open(model_path, 'rb') as f:
            self.autoencoder = pickle.load(f)
        print(f"Model loaded from {model_path}")
        
        # Load vectorizer
        with open(vectorizer_path, 'rb') as f:
            self.feature_extractor.vectorizer = pickle.load(f)
        self.feature_extractor.is_fitted = True
        print(f"Vectorizer loaded from {vectorizer_path}")
        
        # Load threshold
        threshold_path = vectorizer_path.replace('.pkl', '_threshold.pkl')
        with open(threshold_path, 'rb') as f:
            self.autoencoder.threshold = pickle.load(f)
        print(f"Threshold loaded from {threshold_path}")
        
        self.is_trained = True


def main():
    """
    Main function to demonstrate the URL threat detection system.
    """
    # Initialize detector
    detector = URLThreatDetector()
    
    # Check if dataset exists
    dataset_path = 'Backend/Dataset/malicious_phish.csv'
    if not os.path.exists(dataset_path):
        print(f"Dataset not found at {dataset_path}")
        print("Please ensure the dataset is available before running training.")
        return
    
    # Train the model
    print("Starting URL threat detection training...")
    detector.train(dataset_path)
    
    # Save the model
    detector.save_model()
    
    # Test with some example URLs
    test_urls = [
        "https://www.google.com",
        "https://www.github.com",
        "http://malicious-site.com/steal-data",
        "https://phishing-bank.com/login",
        "https://www.microsoft.com"
    ]
    
    print("\nTesting with example URLs:")
    for url in test_urls:
        result = detector.detect_url(url)
        print(f"URL: {result['url']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Reconstruction Error: {result['reconstruction_error']:.6f}")
        print("-" * 50)


if __name__ == "__main__":
    main()
