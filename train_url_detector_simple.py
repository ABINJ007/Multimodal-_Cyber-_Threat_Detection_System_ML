"""
Training script for URL Threat Detection Model (scikit-learn version)

This script trains the URL threat detection model using scikit-learn instead of TensorFlow.
"""

import os
import sys
from url_threat_detection_simple import URLThreatDetector


def main():
    """
    Main training function.
    """
    print("URL Threat Detection Model Training (scikit-learn version)")
    print("=" * 60)
    
    # Check if dataset exists
    dataset_path = 'Backend/Dataset/malicious_phish.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        print("Please ensure the malicious_phish.csv file is in the Backend/Dataset/ directory")
        return
    
    # Initialize detector
    print("Initializing URL threat detector...")
    detector = URLThreatDetector(
        ngram_range=(3, 5),
        max_features=2000,  # Reduced from 5000 to save memory
        encoding_dim=32     # Reduced from 64 to save memory
    )
    
    # Train the model
    print("Starting training process...")
    try:
        detector.train(
            csv_path=dataset_path,
            test_size=0.2,
            epochs=20
        )
        
        # Save the trained model
        print("Saving trained model...")
        detector.save_model(
            model_path='url_threat_model_simple.pkl',
            vectorizer_path='url_vectorizer_simple.pkl'
        )
        
        print("Training completed successfully!")
        print("Model files saved:")
        print("- url_threat_model_simple.pkl (Autoencoder model)")
        print("- url_vectorizer_simple.pkl (TF-IDF vectorizer)")
        print("- url_vectorizer_simple_threshold.pkl (Detection threshold)")
        
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
