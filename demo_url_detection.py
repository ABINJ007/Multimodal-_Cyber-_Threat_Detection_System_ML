"""
Demo script for URL Threat Detection

This script demonstrates how to use the trained URL threat detection model
for detecting malicious URLs.
"""

import os
from url_threat_detection import URLThreatDetector


def main():
    """
    Main demo function.
    """
    print("URL Threat Detection Demo")
    print("=" * 30)
    
    # Check if model files exist
    model_path = 'url_threat_model.h5'
    vectorizer_path = 'url_vectorizer.pkl'
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("Error: Trained model not found!")
        print("Please run 'python train_url_detector.py' first to train the model.")
        return
    
    # Initialize detector
    print("Loading trained model...")
    detector = URLThreatDetector()
    detector.load_model(model_path, vectorizer_path)
    
    # Test URLs
    test_urls = [
        # Benign URLs
        "https://www.google.com",
        "https://www.github.com",
        "https://www.microsoft.com",
        "https://www.stackoverflow.com",
        "https://www.wikipedia.org",
        
        # Potentially malicious URLs (examples)
        "http://malicious-site.com/steal-data",
        "https://phishing-bank.com/login",
        "http://fake-paypal.com/verify-account",
        "https://suspicious-download.com/virus.exe",
        "http://spam-site.com/click-here"
    ]
    
    print("\nTesting URL detection:")
    print("-" * 50)
    
    for i, url in enumerate(test_urls, 1):
        try:
            result = detector.detect_url(url)
            print(f"{i:2d}. URL: {result['url']}")
            print(f"    Prediction: {result['prediction']}")
            print(f"    Error: {result['reconstruction_error']:.6f}")
            print()
        except Exception as e:
            print(f"{i:2d}. Error analyzing {url}: {e}")
            print()
    
    # Interactive mode
    print("\nInteractive Mode:")
    print("Enter URLs to analyze (type 'quit' to exit):")
    print("-" * 50)
    
    while True:
        try:
            url = input("Enter URL: ").strip()
            if url.lower() in ['quit', 'exit', 'q']:
                break
            
            if not url:
                continue
            
            result = detector.detect_url(url)
            print(f"Prediction: {result['prediction']}")
            print(f"Reconstruction Error: {result['reconstruction_error']:.6f}")
            print("-" * 30)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("Demo completed!")


if __name__ == "__main__":
    main()
