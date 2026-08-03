import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, 
    precision_recall_curve, 
    auc, 
    f1_score, 
    accuracy_score, 
    precision_score, 
    recall_score
)
from datasets.dataset import ChestXrayDataset, get_official_transform
from models.detector import DiseaseDetector

def evaluate(detector: DiseaseDetector, data_loader: DataLoader) -> dict:
    """
    Evaluates the model on the data loader and prints per-class and average metrics.
    """
    detector.model.eval()
    all_targets = []
    all_outputs = []
    
    with torch.no_grad():
        for images, targets in data_loader:
            images = images.to(detector.device)
            logits = detector.model(images)
            
            # Calibration temperature scaling
            calibrated_logits = logits / detector.temperature
            probs = torch.sigmoid(calibrated_logits)
            
            all_targets.append(targets.numpy())
            all_outputs.append(probs.cpu().numpy())
            
    all_targets = np.concatenate(all_targets, axis=0)
    all_outputs = np.concatenate(all_outputs, axis=0)
    
    num_classes = all_targets.shape[1]
    
    # Initialize metrics tracking lists
    auroc_list = []
    auprc_list = []
    precision_list = []
    recall_list = []
    f1_list = []
    accuracy_list = []
    
    print("\n--- Per-Class Metrics ---")
    print(f"{'Disease':<25} | {'AUROC':<7} | {'AUPRC':<7} | {'F1':<7} | {'Recall':<7} | {'Precision':<7}")
    print("-" * 75)
    
    for i in range(num_classes):
        disease_name = detector.labels[i]
        y_true = all_targets[:, i]
        y_score = all_outputs[:, i]
        y_pred = (y_score >= detector.threshold).astype(float)
        
        # Compute AUROC
        try:
            auroc = roc_auc_score(y_true, y_score)
        except ValueError:
            auroc = np.nan
        auroc_list.append(auroc)
        
        # Compute AUPRC
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_score)
            auprc = auc(recall_curve, precision_curve)
        except Exception:
            auprc = np.nan
        auprc_list.append(auprc)
        
        # Compute threshold-dependent metrics
        f1 = f1_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        accuracy = accuracy_score(y_true, y_pred)
        
        f1_list.append(f1)
        precision_list.append(precision)
        recall_list.append(recall)
        accuracy_list.append(accuracy)
        
        auroc_str = f"{auroc:.4f}" if not np.isnan(auroc) else "N/A"
        auprc_str = f"{auprc:.4f}" if not np.isnan(auprc) else "N/A"
        
        print(f"{disease_name:<25} | {auroc_str:<7} | {auprc_str:<7} | {f1:.4f} | {recall:.4f} | {precision:.4f}")
        
    valid_aurocs = [x for x in auroc_list if not np.isnan(x)]
    valid_auprcs = [x for x in auprc_list if not np.isnan(x)]
    
    mean_auroc = np.mean(valid_aurocs) if valid_aurocs else 0.0
    mean_auprc = np.mean(valid_auprcs) if valid_auprcs else 0.0
    mean_f1 = np.mean(f1_list)
    mean_precision = np.mean(precision_list)
    mean_recall = np.mean(recall_list)
    mean_accuracy = np.mean(accuracy_list)
    
    print("-" * 75)
    print(f"{'Mean / Macro Average':<25} | {mean_auroc:.4f} | {mean_auprc:.4f} | {mean_f1:.4f} | {mean_recall:.4f} | {mean_precision:.4f}")
    print(f"Mean Accuracy: {mean_accuracy:.4f}\n")
    
    return {
        "auroc": mean_auroc,
        "auprc": mean_auprc,
        "f1": mean_f1,
        "precision": mean_precision,
        "recall": mean_recall,
        "accuracy": mean_accuracy
    }

def main():
    parser = argparse.ArgumentParser(description="Evaluate Chest X-ray Disease Detection Model")
    parser.add_argument("--test_list", type=str, required=True, help="Path to test file list (TXT or CSV)")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--is_csv", action="store_true", help="Flag if the test file is a CheXpert-style CSV")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to configuration yaml file")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading")
    
    args = parser.parse_args()
    
    detector = DiseaseDetector(config_path=args.config)
    detector.load_model()
    
    eval_transform = get_official_transform(is_training=False, image_size=detector.image_size)
    dataset = ChestXrayDataset(
        list_file=args.test_list,
        image_dir=args.image_dir,
        labels=detector.labels,
        transform=eval_transform,
        is_csv=args.is_csv
    )
    
    # Avoid multiprocessing errors in Windows environment by defaulting num_workers to 0
    num_workers = args.num_workers if os.name != 'nt' else 0
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Loaded evaluation dataset with {len(dataset)} samples.")
    print("Running evaluation...")
    evaluate(detector, data_loader)

if __name__ == "__main__":
    main()
