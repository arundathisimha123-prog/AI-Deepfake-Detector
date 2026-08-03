import os
import csv
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models

class DeepfakeDataset(Dataset):
    def __init__(self, root_dir, csv_file=None, transform=True):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # 1. Load from CSV if csv_file provided or realguard_2025_dataset.csv exists
        csv_path = csv_file or 'realguard_2025_dataset.csv'
        if os.path.exists(csv_path):
            print(f"Loading dataset metadata from CSV: {csv_path}")
            with open(csv_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fname = row.get('file_name')
                    lbl_raw = row.get('label', '0')
                    lbl = 0 if str(lbl_raw) == '0' or row.get('category', '').lower() == 'real' else 1
                    
                    # Search for media file in root_dir or uploads/
                    possible_paths = [
                        os.path.join(root_dir, fname),
                        os.path.join('uploads', fname),
                        fname
                    ]
                    found_path = next((p for p in possible_paths if os.path.exists(p)), None)
                    if found_path:
                        self.image_paths.append(found_path)
                        self.labels.append(lbl)
                    else:
                        # Keep entry for tracking
                        self.image_paths.append(os.path.join(root_dir, fname))
                        self.labels.append(lbl)
                        
        # 2. Fallback / Merge directory structure: real/ and fake/
        real_dir = os.path.join(root_dir, 'real')
        fake_dir = os.path.join(root_dir, 'fake')
        
        if os.path.exists(real_dir):
            for file in os.listdir(real_dir):
                self.image_paths.append(os.path.join(real_dir, file))
                self.labels.append(0)  # 0 for Real
                
        if os.path.exists(fake_dir):
            for file in os.listdir(fake_dir):
                self.image_paths.append(os.path.join(fake_dir, file))
                self.labels.append(1)  # 1 for Fake

    def __len__(self):
        return len(self.image_paths)

    def apply_augmentations(self, img):
        # Apply OpenCV augmentations: Flip, Rotate, Blur
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1) # Horizontal flip
        
        if np.random.rand() > 0.5:
            angle = np.random.randint(-15, 15)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            img = cv2.warpAffine(img, M, (w, h))
            
        if np.random.rand() > 0.5:
            img = cv2.GaussianBlur(img, (5, 5), 0)
            
        return img

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # Read with OpenCV
        img = cv2.imread(img_path)
        if img is None:
            # Fallback to empty if bad image
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to 224x224
        img = cv2.resize(img, (224, 224))
        
        # Apply augmentation if in training mode
        if self.transform:
            img = self.apply_augmentations(img)
            
        # Normalize pixel values (0-1)
        img = img.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor format (C, H, W)
        img = np.transpose(img, (2, 0, 1))
        tensor_img = torch.tensor(img, dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return tensor_img, label

def train_model():
    # Setup Device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset paths
    train_dir = 'dataset/train'
    # Fallback to local test if train dir empty
    if not os.path.exists(train_dir):
        print("Warning: dataset/train not found. Please create the dataset structure.")
        # create mock dirs
        os.makedirs('dataset/train/real', exist_ok=True)
        os.makedirs('dataset/train/fake', exist_ok=True)
        
    dataset = DeepfakeDataset(train_dir, transform=True)
    
    if len(dataset) == 0:
        print("Dataset empty. Create dummy black-box dataset for script validation.")
        dataset.image_paths = ['dummy']*10
        dataset.labels = [0,1]*5
        # Hack to bypass getitem
        dataset.__getitem__ = lambda self, i: (torch.zeros((3, 224, 224), dtype=torch.float32), torch.tensor(self.labels[i]))

    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Multi-model selection: ResNet18
    print("Loading pretrained ResNet18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Modify final layer for binary classification
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    # Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # Training Pipeline
    epochs = 5
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)

            # Zero parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()
            optimizer.step()

            # Calculate metrics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        epoch_loss = running_loss / max(total, 1)
        epoch_acc = correct / max(total, 1)
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    # Save trained model
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/resnet_deepfake.pth')
    print("Model saved to models/resnet_deepfake.pth")

if __name__ == '__main__':
    train_model()
