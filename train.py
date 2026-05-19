import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import itertools

from tabular_preprocess import get_tabular_loader
from image_loader import get_image_loader
from models.tabular_model import TabularNet
from models.image_model import ImageNet
from models.hybrid_model import HybridModel

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware: {torch.cuda.get_device_name(0)} is ready.")
    
    CSV_PATH = "cleaned_training_data.csv"
    BATCH_SIZE = 64  
    EPOCHS = 15

    tab_loader = get_tabular_loader(CSV_PATH, batch_size=BATCH_SIZE, shuffle=True)
    img_loader = get_image_loader(CSV_PATH, batch_size=BATCH_SIZE, shuffle=True)

    tab_m = TabularNet(input_dim=11, device=device)
    img_m = ImageNet().to(device)
    hybrid_m = HybridModel().to(device)

    # --- DIFFERENTIAL LEARNING RATES ---
    # We train ViT slowly (1e-5) to preserve pre-trained knowledge
    # We train Tabular and Hybrid layers faster (1e-3) to learn the new task
    optimizer = optim.AdamW([
        {'params': img_m.parameters(), 'lr': 1e-5},
        {'params': tab_m.parameters(), 'lr': 1e-3},
        {'params': hybrid_m.parameters(), 'lr': 1e-3}
    ], weight_decay=0.01)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2)

    # --- WEIGHTED LOSS ---
    # This forces the model to learn even if the dataset is imbalanced (56/44)
    # If it still stays at 56%, increase the second number to 1.5 or 2.0
    weights = torch.tensor([1.0, 1.3]).to(device) 
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    scaler = torch.amp.GradScaler('cuda')

    print("--- Training with Optimized Strategy Started ---")

    for epoch in range(EPOCHS):
        tab_m.train(); img_m.train(); hybrid_m.train()
        train_loss, correct, total = 0.0, 0, 0
        
        for (imgs, labels), (tabs, _) in zip(img_loader, tab_loader):
            imgs, tabs, labels = imgs.to(device), tabs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                t_f = tab_m(tabs)
                i_f = img_m(imgs)
                if isinstance(t_f, list): t_f = t_f[0]
                
                outputs = hybrid_m(t_f, i_f)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            _, pred = outputs.max(1)
            total += labels.size(0)
            correct += pred.eq(labels).sum().item()
        avg_loss = train_loss / len(img_loader)
        acc = 100. * correct / total
        scheduler.step(avg_loss)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f} | Acc: {acc:.2f}% | LR_ViT: {optimizer.param_groups[0]['lr']:.7f}")
    torch.save({
        'tab': tab_m.state_dict(),
        'img': img_m.state_dict(),
        'hybrid': hybrid_m.state_dict()
    }, "final_hybrid_model.pth")
    print("Success: Model saved.")

if __name__ == "__main__":
    main()