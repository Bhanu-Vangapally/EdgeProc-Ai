<div align="center">

#  <img src="figs/logo.png" height="28"> *EVA-X*

## A foundation model for general chest X-ray analysis</br> with self-supervised learning </h2>

[Jingfeng Yao](https://github.com/JingfengYao)<sup>1</sup>, [Xinggang Wang](https://scholar.google.com/citations?user=qNCTLV0AAAAJ&hl=zh-CN)<sup>1 📧</sup>, [Yuehao Song]()<sup>1</sup>, [Huangxuan Zhao]()<sup>2</sup>,</br> [Jun Ma]()<sup>3,4,5</sup>, [Yajie Chen]()<sup>1</sup>, [Wenyu Liu]()<sup>1</sup>, [Bo Wang]()<sup>3,4,5,6,7 📧</sup>

<sup>1</sup>School of Electronic Information and Communications, </br>Huazhong University of Science and Technology, Wuhan, Hubei, China

<sup>2</sup>Department of Radiology, Union Hospital, Tongji Medical College, </br>Huazhong University of Science and Technology, Wuhan, Hubei, China

<sup>3</sup>Peter Munk Cardiac Centre, University Health Network, Toronto, Ontario, Canada

<sup>4</sup>Department of Laboratory Medicine and Pathobiology, University of Toronto, Toronto, Ontario, Canada

<sup>5</sup>Vector Institute for Artificial Intelligence, Toronto, Ontario, Canada

<sup>6</sup>AI Hub, University Health Network, Toronto, Ontario, Canada

<sup>7</sup>Department of Computer Science, University of Toronto, Toronto, Ontario, Canada

(<sup>📧</sup>) corresponding author.

[![arxiv paper](https://img.shields.io/badge/arxiv-paper-orange)](https://arxiv.org/abs/2405.05237)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![authors](https://img.shields.io/badge/by-hustvl-green)](https://github.com/hustvl)

</div>

## News

* **`Nov. 18th, 2025`:**  EVA-X has been [published](https://www.nature.com/articles/s41746-025-02032-z).
* **`Sep. 24th, 2025`:**  EVA-X has been accepted by [npj Digital Medicine](https://www.nature.com/npjdigitalmed/) (**Nature** Partner Journals)!
* **`May 08th, 2024`:**  EVA-X is released! We have released our codes and [arxiv paper](https://arxiv.org/abs/2405.05237).

## Introduction

<div align="center">

**EVA-X are Vision Transformers (ViTs) pre-trained especially for medical X-ray images.**

**Take them away for your own X-ray tasks!**

</div>

<p align="center">
    <img src="figs/poster.png" alt="Poster" width="800">
</p>

The diagnosis and treatment of chest diseases play a crucial role in maintaining human health. Here we present EVA-X, an innovative foundational model based on X-ray images with broad applicability to various chest disease detection tasks. EVA-X is the first X-ray image based self-supervised learning method capable of capturing both semantic and geometric information from unlabeled images for universal X-ray image representation.

#

<p align="center">
    <img src="figs/pipeline.png" alt="Overall Architecture" width="800">
</p>

| EVA-X Series | Architecture | #Params | Checkpoint | Tokenizer |  MIM epochs |
|:------------:|:------------:|:-------:|:----------:|:----------:|:----------:|
| <img src="figs/logo.png" height="17"> EVA-X-Ti    |  ViT-Ti/16   | 6M      |  [🤗download](https://huggingface.co/MapleF/eva_x/blob/main/eva_x_tiny_patch16_merged520k_mim.pt)| MGCA-ViT-B/16 | 900 |
| <img src="figs/logo.png" height="17"> EVA-X-S    |  ViT-S/16   | 22M      |  [🤗download](https://huggingface.co/MapleF/eva_x/blob/main/eva_x_small_patch16_merged520k_mim.pt)|MGCA-ViT-B/16 | 600 |
| <img src="figs/logo.png" height="17"> EVA-X-B    |  ViT-B/16   | 86M      |  [🤗download](https://huggingface.co/MapleF/eva_x/blob/main/eva_x_base_patch16_merged520k_mim.pt)|MGCA-ViT-B/16 | 600 |

---

## Chest X-ray Disease Detection System (New Features)

The repository has been extended to include a production-ready Chest X-ray Disease Detection system supporting multi-label classification, Grad-CAM visualization, training/evaluation scripts, and a FastAPI endpoint.

### System Directory Layout
```
├── configs/
│   └── config.yaml           # Model config (checkpoints, thresholds, temperature)
├── datasets/
│   ├── __init__.py
│   └── dataset.py            # Unified NIH/CheXpert dataset parser & transforms
├── models/
│   ├── __init__.py
│   └── detector.py           # Reusable DiseaseDetector inference & batch model
├── utils/
│   ├── __init__.py
│   └── gradcam.py            # Custom, dependency-free Grad-CAM for ViT block
├── api.py                    # FastAPI server exposing POST /predict
├── evaluate.py               # Evaluation CLI for multi-label metrics (AUROC, AUPRC)
├── train.py                  # Fine-tuning CLI with early stopping & mixed precision
├── inference.py              # CLI for running image inference & Grad-CAM overlays
├── labels.json               # Default NIH 14 target classes
└── sample.jpg                # Sample Chest X-ray image for verification
```

### Installation

Ensure you have python and pip configured. Install all system dependencies:
```bash
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart requests tensorboard
```

### 1. Inference CLI
To run inference on a single image and save Grad-CAM activation maps (`heatmap.png`, `overlay.png`) and the JSON prediction results (`predictions.json`) in the current directory:
```bash
python inference.py sample.jpg
```

**Example CLI Output:**
```
Input:
sample.jpg

Output:
Predictions
---------------------------------
Cardiomegaly ........ 50.0%
Consolidation ....... 50.0%
---------------------------------
Generate Grad-CAM.
Save
heatmap.png
overlay.png
predictions.json
```

### 2. FastAPI Endpoint & Web UI
You can start the web server and automatically open the application in your browser by running the startup script:
- On Windows:
  ```bash
  start.bat
  ```
Alternatively, launch the server manually in the foreground:
```bash
python api.py
```
This runs the FastAPI app on `http://127.0.0.1:8000`.

- **Web Browser Interface**: Navigate to `http://127.0.0.1:8000/` in your browser. You can drag and drop or upload a local Chest X-ray scan, and click **Analyze X-ray** to dynamically render probability charts and Grad-CAM overlays.
- **Endpoint Usage (`POST /predict`):**
Upload a Chest X-ray image to get multi-label classification probabilities:
```bash
curl -X POST -F "file=@sample.jpg" http://127.0.0.1:8000/predict
```
**JSON Response:**
```json
{
    "predictions": [
        {
            "disease": "Cardiomegaly",
            "probability": 0.5001
        },
        {
            "disease": "Consolidation",
            "probability": 0.5001
        }
    ]
}
```

### 3. Model Fine-Tuning
Fine-tune the classification head using your dataset list file:
```bash
python train.py \
  --train_list path/to/train.txt \
  --val_list path/to/val.txt \
  --image_dir path/to/images \
  --epochs 20 \
  --batch_size 16 \
  --lr 1e-4
```
Tensorboard logs will be saved to `runs/` and best weights to `checkpoints/eva_x_small_patch16_merged520k_mim_chexpert.pth`.

### 4. Metrics Evaluation
Run the evaluation suite to calculate macro and class-specific metrics (AUROC, AUPRC, F1 Score, Accuracy, Precision, Recall):
```bash
python evaluate.py \
  --test_list path/to/test.txt \
  --image_dir path/to/images
```

---

## Original Quick Start

Countdown 3, 2, 1. Launch EVA-X! 🚀

- Download pre-trained weights.
- Initialize EVA-X with 2-line python codes. You could also check `eva_x.py` to modify it for your own X-ray tasks.
    ```python
    from eva_x import eva_x_tiny_patch16, eva_x_small_patch16, eva_x_base_patch16

    model = eva_x_small_patch16(pretrained="/path/to/pre-trained")
    ```

## Acknowledgements

Our codes are built upon [EVA](https://github.com/baaivision/EVA/tree/master/EVA-01), [EVA-02](https://github.com/baaivision/EVA/tree/master/EVA-02), [MGCA](https://github.com/HKU-MedAI/MGCA), [Medical MAE](https://github.com/lambert-x/medical_mae), [mmsegmentation](https://github.com/open-mmlab/mmsegmentation), [timm](https://github.com/huggingface/pytorch-image-models), [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch), [pytorch_grad_cam](https://github.com/jacobgil/pytorch-grad-cam). Thanks for these great repos!

## Citation

If you find our work useful, please consider to cite:
```bibtex
@article{yao2025eva,
  title={Eva-x: A foundation model for general chest x-ray analysis with self-supervised learning},
  author={Yao, Jingfeng and Wang, Xinggang and Song, Yuehao and Zhao, Huangxuan and Ma, Jun and Chen, Yajie and Liu, Wenyu and Wang, Bo},
  journal={npj Digital Medicine},
  volume={8},
  number={1},
  pages={678},
  year={2025},
  publisher={Nature Publishing Group UK London}
}
```
