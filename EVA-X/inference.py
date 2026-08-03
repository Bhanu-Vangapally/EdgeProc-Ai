import os
import argparse
import json
from models.detector import DiseaseDetector

def main():
    parser = argparse.ArgumentParser(description="Chest X-ray Disease Detection Inference CLI")
    parser.add_argument("input_path", type=str, help="Path to input Chest X-ray image (or folder of images)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to configuration yaml file")
    parser.add_argument("--save_dir", type=str, default=".", help="Directory to save output files")
    parser.add_argument("--threshold", type=float, default=None, help="Probability threshold (overrides config)")
    parser.add_argument("--top_k", type=int, default=None, help="Top K predictions (overrides config)")
    
    args = parser.parse_args()
    
    # Initialize the disease detector
    detector = DiseaseDetector(config_path=args.config)
    
    # Apply command line overrides
    if args.threshold is not None:
        detector.threshold = args.threshold
    if args.top_k is not None:
        detector.top_k = args.top_k
        
    detector.load_model()
    
    # Batch folder mode
    if os.path.isdir(args.input_path):
        results = detector.predict_batch(args.input_path)
        
        # Save batch predictions to JSON
        batch_out_path = os.path.join(args.save_dir, "batch_predictions.json")
        with open(batch_out_path, "w") as f:
            json.dump(results, f, indent=4)
            
        print(f"Batch predictions complete for folder: {args.input_path}")
        print(f"Results saved to {batch_out_path}")
        
    # Single image mode
    else:
        # Run prediction and Grad-CAM generation
        output = detector.predict_with_heatmap(args.input_path, save_dir=args.save_dir)
        predictions = output["predictions"]
        
        # Format the console output to match the expected format exactly
        print("\nInput:")
        print(os.path.basename(args.input_path))
        print("\nOutput:")
        print("Predictions")
        print("---------------------------------")
        
        if not predictions:
            # If no predictions above threshold, show the top K prediction instead
            full_preds = detector.predict(args.input_path)
            for p in full_preds["top_k_predictions"]:
                disease = p["disease"]
                prob = p["probability"] * 100
                dots = " " + "." * (20 - len(disease)) + " "
                print(f"{disease}{dots}{prob:.1f}%")
        else:
            for p in predictions:
                disease = p["disease"]
                prob = p["probability"] * 100
                dots = " " + "." * (20 - len(disease)) + " "
                print(f"{disease}{dots}{prob:.1f}%")
                
        print("---------------------------------")
        print("Generate Grad-CAM.")
        print("Save")
        print("heatmap.png")
        print("overlay.png")
        print("predictions.json")

if __name__ == "__main__":
    main()