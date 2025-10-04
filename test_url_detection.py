"""
Test script for URL Threat Detection Module

This script tests the basic functionality of the URL threat detection system.
"""

import os
import tempfile
import pandas as pd
from url_threat_detection import URLThreatDetector, URLPreprocessor, URLFeatureExtractor


def create_test_data():
    """
    Create a small test dataset for testing purposes.
    """
    test_data = {
        'url': [
            'https://www.google.com',
            'https://www.github.com',
            'https://www.microsoft.com',
            'http://malicious-site.com/steal-data',
            'https://phishing-bank.com/login',
            'https://www.stackoverflow.com',
            'https://www.wikipedia.org',
            'http://fake-paypal.com/verify-account'
        ],
        'label': [0, 0, 0, 1, 1, 0, 0, 1]
    }
    
    return pd.DataFrame(test_data)


def test_preprocessor():
    """
    Test URL preprocessing functionality.
    """
    print("Testing URL Preprocessor...")
    
    preprocessor = URLPreprocessor()
    
    test_urls = [
        "HTTPS://WWW.GOOGLE.COM",
        "http://example.com",
        "malicious-site.com",
        "https://phishing-bank.com/login?user=admin"
    ]
    
    for url in test_urls:
        normalized = preprocessor.normalize_url(url)
        preprocessed = preprocessor.preprocess_url(url)
        print(f"Original: {url}")
        print(f"Normalized: {normalized}")
        print(f"Preprocessed: {preprocessed}")
        print("-" * 40)
    
    print("URL Preprocessor test completed!\n")


def test_feature_extractor():
    """
    Test feature extraction functionality.
    """
    print("Testing URL Feature Extractor...")
    
    extractor = URLFeatureExtractor(ngram_range=(3, 5), max_features=100)
    
    test_urls = [
        "https://www.google.com",
        "https://www.github.com",
        "http://malicious-site.com"
    ]
    
    # Fit and transform
    features = extractor.fit_transform(test_urls)
    print(f"Feature matrix shape: {features.shape}")
    print(f"Number of features: {len(extractor.get_feature_names())}")
    
    # Test transform on new data
    new_urls = ["https://www.microsoft.com"]
    new_features = extractor.transform(new_urls)
    print(f"New features shape: {new_features.shape}")
    
    print("URL Feature Extractor test completed!\n")


def test_autoencoder():
    """
    Test autoencoder functionality.
    """
    print("Testing URL Autoencoder...")
    
    from url_threat_detection import URLAutoencoder
    import numpy as np
    
    # Create dummy data
    input_dim = 100
    n_samples = 50
    
    X_train = np.random.rand(n_samples, input_dim)
    X_val = np.random.rand(20, input_dim)
    
    # Initialize autoencoder
    autoencoder = URLAutoencoder(input_dim=input_dim, encoding_dim=32)
    
    # Build model
    model = autoencoder.build_model()
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
    
    # Train model
    history = autoencoder.train(X_train, X_val, epochs=2, batch_size=16, verbose=0)
    print(f"Training completed. Final loss: {history.history['loss'][-1]:.6f}")
    
    # Test reconstruction error calculation
    errors = autoencoder.calculate_reconstruction_error(X_val)
    print(f"Reconstruction errors shape: {errors.shape}")
    print(f"Mean reconstruction error: {np.mean(errors):.6f}")
    
    # Set threshold
    threshold = autoencoder.set_threshold(X_val, percentile=95)
    print(f"Detection threshold: {threshold:.6f}")
    
    # Test prediction
    predictions, errors = autoencoder.predict(X_val)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Number of anomalies detected: {np.sum(predictions)}")
    
    print("URL Autoencoder test completed!\n")


def test_full_pipeline():
    """
    Test the complete URL threat detection pipeline.
    """
    print("Testing Full URL Threat Detection Pipeline...")
    
    # Create test data
    test_df = create_test_data()
    
    # Save test data to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        test_df.to_csv(f.name, index=False)
        temp_csv_path = f.name
    
    try:
        # Initialize detector
        detector = URLThreatDetector(ngram_range=(3, 5), max_features=100, encoding_dim=32)
        
        # Train on test data
        print("Training on test data...")
        detector.train(temp_csv_path, test_size=0.3, epochs=2, batch_size=4)
        
        # Test detection
        test_urls = [
            "https://www.google.com",
            "http://malicious-site.com/steal-data",
            "https://www.github.com"
        ]
        
        print("\nTesting URL detection:")
        for url in test_urls:
            result = detector.detect_url(url)
            print(f"URL: {result['url']}")
            print(f"Prediction: {result['prediction']}")
            print(f"Reconstruction Error: {result['reconstruction_error']:.6f}")
            print("-" * 40)
        
        print("Full pipeline test completed!\n")
        
    finally:
        # Clean up temporary file
        os.unlink(temp_csv_path)


def main():
    """
    Run all tests.
    """
    print("URL Threat Detection Module Tests")
    print("=" * 40)
    
    try:
        test_preprocessor()
        test_feature_extractor()
        test_autoencoder()
        test_full_pipeline()
        
        print("All tests completed successfully! ✅")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
