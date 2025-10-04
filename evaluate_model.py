"""
Comprehensive Model Evaluation Script

This script evaluates the URL threat detection model and provides detailed metrics.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from url_threat_detection_simple import URLThreatDetector
# import matplotlib.pyplot as plt  # Optional for plotting


def evaluate_model_comprehensive(csv_path, model_path='url_threat_model_simple.pkl', 
                                vectorizer_path='url_vectorizer_simple.pkl'):
    """
    Comprehensive evaluation of the URL threat detection model.
    
    Args:
        csv_path (str): Path to test CSV file
        model_path (str): Path to trained model
        vectorizer_path (str): Path to trained vectorizer
    """
    print("Comprehensive Model Evaluation")
    print("=" * 50)
    
    # Load the trained model
    detector = URLThreatDetector()
    detector.load_model(model_path, vectorizer_path)
    
    # Load test data
    print("Loading test data...")
    urls, labels = detector.load_data(csv_path)
    
    if not urls:
        print("No test data available!")
        return
    
    # Sample data for evaluation (to avoid memory issues)
    sample_size = min(5000, len(urls))
    print(f"Using {sample_size} samples for evaluation")
    
    # Randomly sample data
    indices = np.random.choice(len(urls), sample_size, replace=False)
    sample_urls = [urls[i] for i in indices]
    sample_labels = [labels[i] for i in indices]
    
    # Preprocess URLs
    print("Preprocessing URLs...")
    preprocessed_urls = detector.preprocess_urls(sample_urls)
    
    # Extract features
    print("Extracting features...")
    X_features = detector.feature_extractor.transform(preprocessed_urls)
    X_dense = X_features.toarray()
    
    # Get predictions
    print("Making predictions...")
    predictions, errors = detector.autoencoder.predict(X_dense)
    
    # Convert to numpy arrays
    y_true = np.array(sample_labels)
    y_pred = predictions
    y_scores = errors  # Use reconstruction errors as scores
    
    # Calculate basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print(f"\nBasic Metrics:")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Benign  Malicious")
    print(f"Actual Benign    {cm[0,0]:6d}  {cm[0,1]:8d}")
    print(f"       Malicious {cm[1,0]:6d}  {cm[1,1]:8d}")
    
    # Classification Report
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Benign', 'Malicious']))
    
    # ROC-AUC Score
    try:
        roc_auc = roc_auc_score(y_true, y_scores)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
        
        # Calculate ROC curve
        fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
        
        # Find optimal threshold
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = roc_thresholds[optimal_idx]
        print(f"Optimal threshold: {optimal_threshold:.4f}")
        print(f"Optimal TPR: {tpr[optimal_idx]:.4f}")
        print(f"Optimal FPR: {fpr[optimal_idx]:.4f}")
        
    except Exception as e:
        print(f"Could not calculate ROC-AUC: {e}")
    
    # Precision-Recall Curve
    try:
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)
        print(f"\nAverage Precision: {avg_precision:.4f}")
        
    except Exception as e:
        print(f"Could not calculate Precision-Recall: {e}")
    
    # Error Analysis
    print(f"\nError Analysis:")
    benign_errors = errors[y_true == 0]
    malicious_errors = errors[y_true == 1]
    
    print(f"Benign URLs - Mean Error: {np.mean(benign_errors):.4f}, Std: {np.std(benign_errors):.4f}")
    print(f"Malicious URLs - Mean Error: {np.mean(malicious_errors):.4f}, Std: {np.std(malicious_errors):.4f}")
    print(f"Current Threshold: {detector.autoencoder.threshold:.4f}")
    
    # False Positives and False Negatives
    fp_indices = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_indices = np.where((y_true == 1) & (y_pred == 0))[0]
    
    print(f"\nFalse Positives (Benign URLs classified as Malicious): {len(fp_indices)}")
    print(f"False Negatives (Malicious URLs classified as Benign): {len(fn_indices)}")
    
    if len(fp_indices) > 0:
        print(f"\nSample False Positives:")
        for i in fp_indices[:3]:
            print(f"  {sample_urls[i][:80]}... (Error: {errors[i]:.4f})")
    
    if len(fn_indices) > 0:
        print(f"\nSample False Negatives:")
        for i in fn_indices[:3]:
            print(f"  {sample_urls[i][:80]}... (Error: {errors[i]:.4f})")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'roc_auc': roc_auc if 'roc_auc' in locals() else None,
        'avg_precision': avg_precision if 'avg_precision' in locals() else None
    }


def test_specific_urls():
    """
    Test the model on specific URLs to demonstrate functionality.
    """
    print("\n" + "="*50)
    print("TESTING SPECIFIC URLs")
    print("="*50)
    
    # Load the trained model
    detector = URLThreatDetector()
    detector.load_model('url_threat_model_simple.pkl', 'url_vectorizer_simple.pkl')
    
    # Test URLs with expected outcomes
    test_cases = [
        # (URL, Expected_Type, Description)
        ("https://www.google.com", "Benign", "Legitimate search engine"),
        ("https://www.github.com", "Benign", "Legitimate code repository"),
        ("https://www.microsoft.com", "Benign", "Legitimate tech company"),
        ("https://www.stackoverflow.com", "Benign", "Legitimate Q&A site"),
        ("https://www.wikipedia.org", "Benign", "Legitimate encyclopedia"),
        ("http://malicious-site.com/steal-data", "Malicious", "Obviously malicious domain"),
        ("https://phishing-bank.com/login", "Malicious", "Phishing attempt"),
        ("http://fake-paypal.com/verify-account", "Malicious", "Fake PayPal site"),
        ("https://suspicious-download.com/virus.exe", "Malicious", "Suspicious download"),
        ("http://spam-site.com/click-here", "Malicious", "Spam site"),
        ("https://faceb00k.net", "Malicious", "Typosquatting (Facebook)"),
        ("https://g00gle.com", "Malicious", "Typosquatting (Google)"),
        ("https://amaz0n.com", "Malicious", "Typosquatting (Amazon)"),
        ("https://secure-login-example.com", "Malicious", "Suspicious login page"),
        ("https://free-money-now.com", "Malicious", "Suspicious money offer")
    ]
    
    print(f"{'URL':<50} {'Prediction':<12} {'Error':<10} {'Expected':<12} {'Correct':<8}")
    print("-" * 100)
    
    correct_predictions = 0
    total_predictions = len(test_cases)
    
    for url, expected, description in test_cases:
        try:
            result = detector.detect_url(url)
            prediction = result['prediction']
            error = result['reconstruction_error']
            is_correct = prediction == expected
            correct_predictions += is_correct
            
            print(f"{url[:49]:<50} {prediction:<12} {error:<10.4f} {expected:<12} {'✓' if is_correct else '✗':<8}")
            
        except Exception as e:
            print(f"{url[:49]:<50} {'ERROR':<12} {'N/A':<10} {expected:<12} {'✗':<8}")
    
    accuracy = correct_predictions / total_predictions
    print("-" * 100)
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Correct Predictions: {correct_predictions}/{total_predictions}")


def main():
    """
    Main evaluation function.
    """
    # Check if model files exist
    if not os.path.exists('url_threat_model_simple.pkl'):
        print("Error: Trained model not found!")
        print("Please run 'python train_url_detector_simple.py' first.")
        return
    
    # Evaluate on the dataset
    dataset_path = 'Backend/Dataset/malicious_phish.csv'
    if os.path.exists(dataset_path):
        print("Evaluating on dataset...")
        metrics = evaluate_model_comprehensive(dataset_path)
    else:
        print("Dataset not found, skipping dataset evaluation.")
    
    # Test specific URLs
    test_specific_urls()
    
    print("\n" + "="*50)
    print("EVALUATION COMPLETE")
    print("="*50)


if __name__ == "__main__":
    main()
