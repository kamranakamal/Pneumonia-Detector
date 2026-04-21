# Pneumonia Detection System 

## Overview
This project implements a deep learning system for detecting pneumonia from chest X-ray images.  
The model is trained using transfer learning and deployed as a production-ready API using FastAPI and ONNX Runtime.

---

## Model

- Architecture: ResNet18
- Approach: Transfer Learning (pretrained backbone, fine-tuned classifier)
- Loss: BCEWithLogitsLoss
- Metrics:
  - Accuracy: ~92–93%
  - Recall: ~96%
  - F1 Score: ~0.94

### Key Insight
The model showed early overfitting after the first epoch.  
Threshold tuning was required to balance recall and precision.

Optimal threshold ≈ 0.5–0.55.

---

## Dataset

Chest X-ray dataset:
- Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/data
- Classes: NORMAL, PNEUMONIA

---

## Inference Pipeline

- Image preprocessing:
  - Resize to 224×224
- Model exported to ONNX
- Inference using ONNX Runtime (CPU optimized)

---

## Deployment

### Stack

- Backend: FastAPI
- Inference: ONNX Runtime
- UI: HTML
- Containerization: Docker

---

## API Endpoints

### Predict
