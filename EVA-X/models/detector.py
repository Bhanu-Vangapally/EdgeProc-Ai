import os
import json
import yaml
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Union, List, Dict, Any, Tuple
from datasets.dataset import get_official_transform
from utils.gradcam import ViTGradCAM, save_gradcam_images

class DiseaseDetector:
    """
    Reusable DiseaseDetector class for Chest X-ray disease detection
    using the EVA-X backbone.
    """
    def __init__(self, config_path: str = "configs/config.yaml"):
        # Load configuration
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        # Parse device selection
        cfg_device = self.config.get("device", "auto")
        if cfg_device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(cfg_device)
            
        self.num_classes = self.config.get("num_classes", 14)
        self.threshold = self.config.get("threshold", 0.5)
        self.top_k = self.config.get("top_k", 3)
        self.temperature = self.config.get("temperature", 1.0)
        self.image_size = self.config.get("image_size", 224)
        
        # Load labels configuration
        labels_path = self.config.get("labels_path", "labels.json")
        if not os.path.isabs(labels_path):
            labels_path = os.path.join(os.getcwd(), labels_path)
            
        with open(labels_path, "r") as f:
            self.labels = json.load(f)
            
        assert len(self.labels) == self.num_classes, (
            f"Labels size ({len(self.labels)}) does not match num_classes ({self.num_classes})"
        )
        
        self.model = None
        self.transform = get_official_transform(is_training=False, image_size=self.image_size)

    def load_model(self):
        """
        Loads the EVA-X model, applies the custom medical classification head,
        and loads fine-tuned weights (if present) or base pre-trained weights.
        """
        import sys
        if os.getcwd() not in sys.path:
            sys.path.insert(0, os.getcwd())
            
        from eva_x import eva_x_small_patch16
        
        base_ckpt = self.config.get("checkpoint_path", "checkpoints/eva_x_small_patch16_merged520k_mim.pt")
        fine_tuned_ckpt = self.config.get("finetuned_checkpoint_path", "checkpoints/eva_x_small_patch16_merged520k_mim_chexpert.pth")
        
        # Initialize EVA-X backbone
        self.model = eva_x_small_patch16(pretrained=base_ckpt)
        
        # Replace the ImageNet Linear classification head
        self.model.head = nn.Linear(self.model.embed_dim, self.num_classes)
        
        # Try loading fine-tuned checkpoint if available
        if os.path.exists(fine_tuned_ckpt):
            print(f"Loading fine-tuned checkpoint from {fine_tuned_ckpt}...")
            state_dict = torch.load(fine_tuned_ckpt, map_location="cpu")
            if "model" in state_dict:
                state_dict = state_dict["model"]
            elif "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
                
            msg = self.model.load_state_dict(state_dict, strict=True)
            print("Loaded fine-tuned weights:", msg)
        else:
            print("No fine-tuned checkpoint found. Initializing head randomly.")
            nn.init.trunc_normal_(self.model.head.weight, std=2e-5)
            nn.init.zeros_(self.model.head.bias)
            
        # Freeze backbone by default
        if self.config.get("freeze_backbone", True):
            print("Freezing backbone weights by default...")
            for param in self.model.parameters():
                param.requires_grad = False
            # Keep classification head unfrozen
            for param in self.model.head.parameters():
                param.requires_grad = True
            # Keep fc_norm unfrozen if it exists
            if hasattr(self.model, "fc_norm"):
                for param in self.model.fc_norm.parameters():
                    param.requires_grad = True
                    
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Union[str, Image.Image, torch.Tensor]) -> Dict[str, Any]:
        """
        Runs single image inference.
        Returns:
            {
                "predictions": [{"disease": "Pneumonia", "probability": 0.94}, ...],
                "top_k_predictions": [{"disease": "Pneumonia", "probability": 0.94}, ...],
                "all_probabilities": {"Atelectasis": 0.05, ...}
            }
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")
            
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
            
        if not isinstance(image, torch.Tensor):
            tensor = self.transform(image).unsqueeze(0).to(self.device)
        else:
            tensor = image.to(self.device)
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
                
        with torch.no_grad():
            logits = self.model(tensor)
            
            # Confidence calibration using temperature scaling
            calibrated_logits = logits / self.temperature
            
            # Probabilities using sigmoid (multi-label)
            probs = torch.sigmoid(calibrated_logits).squeeze(0)
            
        probs_np = probs.cpu().numpy()
        
        all_probs = {self.labels[i]: float(probs_np[i]) for i in range(self.num_classes)}
        
        # Predictions above the defined threshold
        predictions = []
        for i, prob in enumerate(probs_np):
            if prob >= self.threshold:
                predictions.append({
                    "disease": self.labels[i],
                    "probability": round(float(prob), 4)
                })
        predictions = sorted(predictions, key=lambda x: x["probability"], reverse=True)
        
        # Top-K predictions
        top_k_indices = np.argsort(probs_np)[::-1][:self.top_k]
        top_k_predictions = [
            {
                "disease": self.labels[idx],
                "probability": round(float(probs_np[idx]), 4)
            }
            for idx in top_k_indices
        ]
        
        return {
            "predictions": predictions,
            "top_k_predictions": top_k_predictions,
            "all_probabilities": all_probs
        }

    def predict_with_heatmap(self, image_path: str, save_dir: str = ".") -> Dict[str, Any]:
        """
        Runs single image inference, computes class activation maps,
        and saves overlays, heatmaps, and results to directory.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")
            
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Allow gradients for backward hook tracking
        tensor.requires_grad = True
        
        # Set up custom Grad-CAM targeting the last ViT block
        gradcam = ViTGradCAM(self.model, self.model.blocks[-1])
        
        logits = self.model(tensor)
        calibrated_logits = logits / self.temperature
        probs = torch.sigmoid(calibrated_logits).squeeze(0)
        probs_np = probs.cpu().detach().numpy()
        
        # Get diseases above threshold
        predicted_indices = []
        predictions = []
        for i, prob in enumerate(probs_np):
            if prob >= self.threshold:
                predicted_indices.append(i)
                predictions.append({
                    "disease": self.labels[i],
                    "probability": round(float(prob), 4)
                })
        predictions = sorted(predictions, key=lambda x: x["probability"], reverse=True)
        
        # If no predictions above threshold, use top prediction for heatmap
        if not predicted_indices:
            top_idx = int(np.argmax(probs_np))
            predicted_indices.append(top_idx)
            predictions.append({
                "disease": self.labels[top_idx],
                "probability": round(float(probs_np[top_idx]), 4)
            })
            
        generated_visualizations = []
        top_heatmap_path = None
        top_overlay_path = None
        
        # Generate heatmaps
        for idx in predicted_indices:
            disease_name = self.labels[idx]
            cam = gradcam.generate_cam(tensor, idx)
            h_path, o_path = save_gradcam_images(cam, image_path, disease_name, save_dir)
            generated_visualizations.append({
                "disease": disease_name,
                "heatmap_path": h_path,
                "overlay_path": o_path
            })
            
            # Map top prediction paths
            if disease_name == predictions[0]["disease"]:
                top_heatmap_path = h_path
                top_overlay_path = o_path
                
        # Remove Grad-CAM hooks
        gradcam.remove_hooks()
        
        # Copy the top prediction maps to standard filenames: heatmap.png and overlay.png
        import shutil
        if top_heatmap_path and os.path.exists(top_heatmap_path):
            shutil.copy(top_heatmap_path, os.path.join(save_dir, "heatmap.png"))
        if top_overlay_path and os.path.exists(top_overlay_path):
            shutil.copy(top_overlay_path, os.path.join(save_dir, "overlay.png"))
            
        # Write predictions.json
        predictions_json_path = os.path.join(save_dir, "predictions.json")
        result_to_save = {
            "predictions": predictions
        }
        with open(predictions_json_path, "w") as f:
            json.dump(result_to_save, f, indent=4)
            
        return {
            "predictions": predictions,
            "generated_visualizations": generated_visualizations,
            "predictions_json_path": predictions_json_path
        }

    def predict_batch(self, input_source: Union[str, List[str]]) -> Dict[str, Any]:
        """
        Runs batch prediction on a directory, file list, or single file.
        """
        image_paths = []
        
        if isinstance(input_source, str):
            if os.path.isdir(input_source):
                for f in os.listdir(input_source):
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".tiff", ".bmp")):
                        image_paths.append(os.path.join(input_source, f))
                image_paths.sort()
            elif os.path.isfile(input_source):
                image_paths = [input_source]
            else:
                raise FileNotFoundError(f"Input source '{input_source}' not found.")
        elif isinstance(input_source, list):
            image_paths = input_source
        else:
            raise TypeError("input_source must be a path, directory path, or list of file paths.")
            
        results = {}
        for path in image_paths:
            try:
                pred = self.predict(path)
                results[os.path.basename(path)] = pred["predictions"]
            except Exception as e:
                results[os.path.basename(path)] = {"error": str(e)}
                
        return results
