import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple

class ViTGradCAM:
    """
    Custom Grad-CAM implementation for Vision Transformer (ViT) models,
    specifically designed for the EVA-X architecture.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.handlers = []
        
        # Register hooks for capture
        self.handlers.append(self.target_layer.register_forward_hook(self._forward_hook))
        self.handlers.append(self.target_layer.register_full_backward_hook(self._backward_hook))

    def _forward_hook(self, module: nn.Module, input: Tuple, output: torch.Tensor):
        # Capture activations
        self.activations = output

    def _backward_hook(self, module: nn.Module, grad_input: Tuple, grad_output: Tuple):
        # Capture gradients w.r.t the block output
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Generates a 2D class activation map for the given input and class index.
        """
        # Ensure model gradients are zeroed
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Get logit score for class
        score = output[0, class_idx]
        
        # Backward pass
        score.backward(retain_graph=True)
        
        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Failed to capture activations or gradients. Check hook registration."
            )
            
        # Get first element of batch
        acts = self.activations[0] # [N, C] (e.g. 197, 384)
        grads = self.gradients[0]  # [N, C] (e.g. 197, 384)
        
        # Exclude the CLS token (usually the first token at index 0)
        acts = acts[1:, :]
        grads = grads[1:, :]
        
        # Weights: channel-wise mean of gradients (shape: [C])
        weights = grads.mean(dim=0)
        
        # Weighted combination of activations (shape: [N-1])
        cam = (acts * weights).sum(dim=-1)
        
        # Apply ReLU to keep only positive contributions
        cam = torch.relu(cam)
        
        # Reshape to 2D grid (e.g., 14 x 14)
        grid_size = int(np.sqrt(cam.shape[0]))
        cam = cam.reshape(grid_size, grid_size)
        
        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
            
        return cam.cpu().detach().numpy()

    def remove_hooks(self):
        """
        Removes the registered hooks.
        """
        for handler in self.handlers:
            handler.remove()
        self.handlers.clear()


def save_gradcam_images(
    cam: np.ndarray, 
    original_img_path: str, 
    disease_name: str, 
    save_dir: str
) -> Tuple[str, str]:
    """
    Resizes the class activation map, applies a colormap, overlays it on the
    original image, and saves both the heatmap and the overlay to the directory.
    """
    # Read original image in BGR
    original_img = cv2.imread(original_img_path)
    if original_img is None:
        raise FileNotFoundError(f"Original image not found at {original_img_path}")
        
    h, w, _ = original_img.shape
    
    # Resize CAM to match original image dimensions
    cam_resized = cv2.resize(cam, (w, h))
    
    # Apply JET colormap (expects values in [0, 255])
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    
    # Generate overlay
    overlay = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
    
    # Create directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Define file names using clean disease names
    clean_name = disease_name.replace(" ", "_").lower()
    heatmap_path = os.path.join(save_dir, f"heatmap_{clean_name}.png")
    overlay_path = os.path.join(save_dir, f"overlay_{clean_name}.png")
    
    # Save files
    cv2.imwrite(heatmap_path, heatmap)
    cv2.imwrite(overlay_path, overlay)
    
    return heatmap_path, overlay_path
