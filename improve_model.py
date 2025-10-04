"""
Model Improvement Script

This script improves the URL threat detection model by:
1. Adjusting the threshold for better balance
2. Using better feature engineering
3. Training with more data
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from url_threat_detection_simple import URLThreatDetector


def find_optimal_threshold(detector, X_val, y_val):
    """
    Find the optimal threshold using ROC curve.
    """
    # Calculate reconstruction errors
    errors = detector.autoencoder.calculate_reconstruction_error(X_val)
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_val, errors)
    
    # Find optimal threshold (Youden's J statistic)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    print(f"Original threshold: {detector.autoencoder.threshold:.4f}")
    print(f"Optimal threshold: {optimal_threshold:.4f}")
    print(f"Optimal TPR: {tpr[optimal_idx]:.4f}")
    print(f"Optimal FPR: {fpr[optimal_idx]:.4f}")
    
    return optimal_threshold


def retrain_improved_model():
    """
    Retrain the model with improved parameters.
    """
    print("Training Improved URL Threat Detection Model")
    print("=" * 50)
    
    # Initialize detector with better parameters
    detector = URLThreatDetector(
        ngram_range=(2, 6),  # Wider n-gram range
        max_features=3000,    # More features
        encoding_dim=64       # Larger encoding dimension
    )
    
    # Load and train on more data
    dataset_path = 'Backend/Dataset/malicious_phish.csv'
    detector.train(
        csv_path=dataset_path,
        test_size=0.2,
        epochs=20,
        max_samples=20000  # Use more samples
    )
    
    # Save improved model
    detector.save_model(
        model_path='url_threat_model_improved.pkl',
        vectorizer_path='url_vectorizer_improved.pkl'
    )
    
    return detector


def evaluate_with_optimal_threshold(detector, csv_path, sample_size=5000):
    """
    Evaluate the model with an optimal threshold.
    """
    print("\nEvaluating with Optimal Threshold")
    print("=" * 40)
    
    # Load test data
    urls, labels = detector.load_data(csv_path)
    
    # Sample data
    indices = np.random.choice(len(urls), sample_size, replace=False)
    sample_urls = [urls[i] for i in indices]
    sample_labels = [labels[i] for i in indices]
    
    # Preprocess and extract features
    preprocessed_urls = detector.preprocessor.preprocess_urls(sample_urls)
    X_features = detector.feature_extractor.transform(preprocessed_urls)
    X_dense = X_features.toarray()
    
    # Find optimal threshold
    y_val = np.array(sample_labels)
    optimal_threshold = find_optimal_threshold(detector, X_dense, y_val)
    
    # Update threshold
    detector.autoencoder.threshold = optimal_threshold
    
    # Get predictions with new threshold
    predictions, errors = detector.autoencoder.predict(X_dense)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)
    
    print(f"\nImproved Metrics:")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    
    # Test on specific URLs
    print(f"\nTesting Specific URLs with Improved Model:")
    print("-" * 60)
    
    test_urls = [
        ("https://www.google.com", "Benign"),
        ("https://www.github.com", "Benign"),
        ("http://malicious-site.com/steal-data", "Malicious"),
        ("https://phishing-bank.com/login", "Malicious"),
        ("https://faceb00k.net", "Malicious"),
        ("https://g00gle.com", "Malicious"),
        ("https://secure-login-example.com", "Malicious"),
        ("https://free-money-now.com", "Malicious")
    ]
    
    correct = 0
    total = len(test_urls)
    
    for url, expected in test_urls:
        result = detector.detect_url(url)
        prediction = result['prediction']
        error = result['reconstruction_error']
        is_correct = prediction == expected
        correct += is_correct
        
        print(f"{url[:50]:<50} {prediction:<12} {error:.4f} {'✓' if is_correct else '✗'}")
    
    print("-" * 60)
    print(f"Test Accuracy: {correct/total:.4f} ({correct/total*100:.2f}%)")
    print(f"Correct: {correct}/{total}")
    
    return detector


def main():
    """
    Main improvement function.
    """
    # Check if dataset exists
    dataset_path = 'Backend/Dataset/malicious_phish.csv'
    if not os.path.exists(dataset_path):
        print("Error: Dataset not found!")
        return
    
    # Retrain with improved parameters
    detector = retrain_improved_model()
    
    # Evaluate with optimal threshold
    evaluate_with_optimal_threshold(detector, dataset_path)
    
    print("\n" + "="*50)
    print("MODEL IMPROVEMENT COMPLETE")
    print("="*50)


if __name__ == "__main__":
    main()
