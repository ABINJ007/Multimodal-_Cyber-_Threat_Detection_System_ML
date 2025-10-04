"""
Training script for URL Threat Detection Model

This script trains the URL threat detection model using the specified dataset.
"""

import os
import sys
from url_threat_detection import URLThreatDetector


def main():
    """
    Main training function.
    """
    print("URL Threat Detection Model Training")
    print("=" * 40)
    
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
        max_features=5000,
        encoding_dim=64
    )
    
    # Train the model
    print("Starting training process...")
    try:
        detector.train(
            csv_path=dataset_path,
            test_size=0.2,
            epochs=20,
            batch_size=256
        )
        
        # Save the trained model
        print("Saving trained model...")
        detector.save_model(
            model_path='url_threat_model.h5',
            vectorizer_path='url_vectorizer.pkl'
        )
        
        print("Training completed successfully!")
        print("Model files saved:")
        print("- url_threat_model.h5 (Autoencoder model)")
        print("- url_vectorizer.pkl (TF-IDF vectorizer)")
        print("- url_vectorizer_threshold.pkl (Detection threshold)")
        
    except Exception as e:
        print(f"Error during training: {e}")
        return


if __name__ == "__main__":
    main()
