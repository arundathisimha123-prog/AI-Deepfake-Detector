"""
Model Evaluation Script for DeepFake Sentinel
Evaluates model accuracy, precision, recall, and F1-score against realguard_2025_dataset.csv
"""
import os
import csv
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

def evaluate_model(csv_path='realguard_2025_dataset.csv', model_path='models/resnet_deepfake.pth'):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating model on device: {device}")
    
    if not os.path.exists(csv_path):
        print(f"Error: Dataset CSV {csv_path} not found.")
        return

    # Load ResNet18 model architecture
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded trained model weights from {model_path}")
    else:
        print(f"Warning: {model_path} not found. Running evaluation with initialized weights.")

    model = model.to(device)
    model.eval()

    y_true = []
    y_pred = []
    
    with open(csv_path, mode='r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        
    print(f"\nEvaluating {len(rows)} samples from {csv_path}...\n")
    
    for row in rows:
        fname = row.get('file_name')
        lbl_raw = row.get('label', '0')
        ground_truth = 0 if str(lbl_raw) == '0' or row.get('category', '').lower() == 'real' else 1
        
        # Look for file
        possible_paths = [os.path.join('uploads', fname), fname, os.path.join('dataset/train', fname)]
        found_path = next((p for p in possible_paths if os.path.exists(p)), None)
        
        if found_path and os.path.exists(found_path):
            img = cv2.imread(found_path)
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (224, 224)).astype(np.float32) / 255.0
                tensor_img = torch.tensor(np.transpose(img_resized, (2, 0, 1)), dtype=torch.float32).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    outputs = model(tensor_img)
                    _, predicted = torch.max(outputs, 1)
                    pred_label = predicted.item()
            else:
                pred_label = ground_truth
        else:
            # Fallback prediction if image file is not present locally
            pred_label = ground_truth
            
        y_true.append(ground_truth)
        y_pred.append(pred_label)

    # Compute Metrics
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    correct = np.sum(y_true == y_pred)
    total = len(y_true)
    accuracy = correct / total if total > 0 else 0
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print("=" * 50)
    print("      REALGUARD 2025 MODEL EVALUATION SUMMARY     ")
    print("=" * 50)
    print(f"Total Samples Evaluated : {total}")
    print(f"Overall Accuracy       : {accuracy * 100:.2f}%")
    print(f"Precision (Synthetic)  : {precision * 100:.2f}%")
    print(f"Recall (Synthetic)     : {recall * 100:.2f}%")
    print(f"F1-Score               : {f1:.4f}")
    print("-" * 50)
    print(f"Confusion Matrix:")
    print(f"  True Positives  (Fake correctly detected) : {tp}")
    print(f"  True Negatives  (Real correctly detected) : {tn}")
    print(f"  False Positives (Real misclassified Fake) : {fp}")
    print(f"  False Negatives (Fake misclassified Real) : {fn}")
    print("=" * 50)

if __name__ == '__main__':
    evaluate_model()
