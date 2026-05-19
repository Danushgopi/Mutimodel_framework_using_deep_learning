import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
class ECGImageDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        # Ensure 'image_path' matches the column name in your CSV
        img_path = self.df.iloc[idx]['image_path']
        image = Image.open(img_path).convert('RGB')
        label = torch.tensor(self.df.iloc[idx]['cardio'], dtype=torch.long)    
        if self.transform:
            image = self.transform(image)
        return image, label
def get_image_loader(csv_path="cleaned_training_data.csv", batch_size=64, shuffle=True):
    # ViT models are typically pre-trained on ImageNet. 
    # Using these specific normalization values helps the model "understand" the image faster.
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])    
    dataset = ECGImageDataset(csv_path, transform=transform)    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, # Enabled to break the 56% accuracy plateau
        pin_memory=True,
        num_workers=4  # Optimized for your A6000 setup
    )