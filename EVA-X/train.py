import os
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datasets.dataset import ChestXrayDataset, get_official_transform
from models.detector import DiseaseDetector
from evaluate import evaluate

def main():
    parser = argparse.ArgumentParser(description="Train Chest X-ray Disease Classifier")
    parser.add_argument("--train_list", type=str, required=True, help="Path to training file list")
    parser.add_argument("--val_list", type=str, required=True, help="Path to validation file list")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--is_csv", action="store_true", help="Flag if the dataset files are CSV format")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to configuration yaml file")
    
    # Hyperparameters overrides
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--patience", type=int, default=5, help="Patience for early stopping")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--log_dir", type=str, default="runs", help="Directory for TensorBoard logs")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading")
    parser.add_argument("--data_pct", type=float, default=1.0, help="Percentage of training data to use")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 1. Initialize detector and load backbone
    detector = DiseaseDetector(config_path=args.config)
    detector.load_model()
    
    # Retrieve checkpoint destination path from config
    save_path = detector.config.get(
        "finetuned_checkpoint_path", 
        "checkpoints/eva_x_small_patch16_merged520k_mim_chexpert.pth"
    )
    
    # 2. Build datasets and dataloaders
    train_transform = get_official_transform(is_training=True, image_size=detector.image_size)
    val_transform = get_official_transform(is_training=False, image_size=detector.image_size)
    
    train_dataset = ChestXrayDataset(
        list_file=args.train_list,
        image_dir=args.image_dir,
        labels=detector.labels,
        transform=train_transform,
        is_csv=args.is_csv,
        data_pct=args.data_pct
    )
    
    val_dataset = ChestXrayDataset(
        list_file=args.val_list,
        image_dir=args.image_dir,
        labels=detector.labels,
        transform=val_transform,
        is_csv=args.is_csv
    )
    
    # Windows compatibility checks for multiprocessing
    num_workers = args.num_workers if os.name != 'nt' else 0
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Loaded training dataset with {len(train_dataset)} samples.")
    print(f"Loaded validation dataset with {len(val_dataset)} samples.")
    
    # 3. Setup optimizer and loss
    # Optimize only parameters requiring gradients (e.g. classifier head by default)
    trainable_params = [p for p in detector.model.parameters() if p.requires_grad]
    print(f"Number of parameter tensors to optimize: {len(trainable_params)}")
    
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    
    # Initialize mixed-precision GradScaler if using CUDA
    scaler = torch.cuda.amp.GradScaler() if detector.device.type == "cuda" else None
    
    # 4. Setup TensorBoard logging
    writer = SummaryWriter(log_dir=args.log_dir)
    
    # 5. Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    
    print(f"Starting training on device: {detector.device}")
    
    for epoch in range(args.epochs):
        detector.model.train()
        train_loss = 0.0
        
        for step, (images, targets) in enumerate(train_loader):
            images = images.to(detector.device)
            targets = targets.to(detector.device)
            
            optimizer.zero_grad()
            
            # Forward and backward with mixed precision under autocast
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    logits = detector.model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = detector.model(images)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                
            train_loss += loss.item()
            
            if (step + 1) % 10 == 0 or (step + 1) == len(train_loader):
                print(f"Epoch [{epoch+1}/{args.epochs}] Step [{step+1}/{len(train_loader)}] Loss: {loss.item():.4f}")
                
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        detector.model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(detector.device)
                targets = targets.to(detector.device)
                logits = detector.model(images)
                loss = criterion(logits, targets)
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"\nEpoch {epoch+1} Summary: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Log to Tensorboard
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        
        # Calculate full evaluation metrics on validation set
        metrics = evaluate(detector, val_loader)
        for metric_name, val_val in metrics.items():
            writer.add_scalar(f"Val/{metric_name.upper()}", val_val, epoch)
            
        # Early stopping and checkpoint saving
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # Save checkpoint
            torch.save({"model": detector.model.state_dict()}, save_path)
            print(f"Saved best model checkpoint to {save_path}\n")
        else:
            patience_counter += 1
            print(f"Early stopping patience: {patience_counter}/{args.patience}\n")
            if patience_counter >= args.patience:
                print("Early stopping triggered. Training stopped.")
                break
                
    writer.close()
    print("Training process finished.")

if __name__ == "__main__":
    main()
