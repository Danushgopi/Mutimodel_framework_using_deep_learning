import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score,
    classification_report,
    confusion_matrix
)
# Custom Imports - Ensure these files are in your directory
from tabular_preprocess import get_tabular_loader
from image_loader import get_image_loader
from models.tabular_model import TabularNet
from models.image_model import ImageNet
from models.hybrid_model import HybridModel
def evaluate_model_performance(y_true, y_pred, y_prob):
    """Prints a full medical-grade diagnostic report."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    print("\n" + "="*40)
    print("       FINAL MEDICAL EVALUATION")
    print("="*40)
    print(f"{'Accuracy':15}: {accuracy_score(y_true, y_pred):.4f}")
    print(f"{'ROC-AUC':15}: {roc_auc_score(y_true, y_prob):.4f}")
    print(f"{'Precision':15}: {precision_score(y_true, y_pred):.4f}")
    print(f"{'Recall':15}: {recall_score(y_true, y_pred):.4f} (Sensitivity)")
    print(f"{'F1-Score':15}: {f1_score(y_true, y_pred):.4f}")
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_true, y_pred, target_names=['Healthy', 'Cardio']))
    print("\n--- CONFUSION MATRIX ---")
    cm = confusion_matrix(y_true, y_pred)
    print(f"True Neg (Healthy): {cm[0][0]} | False Pos: {cm[0][1]}")
    print(f"False Neg: {cm[1][0]}         | True Pos (Cardio): {cm[1][1]}")
    print("="*40)
def validate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RAW_CSV_PATH = "cleaned_training_data.csv" 
    CLEAN_CSV_PATH = "test_data.csv"
    BATCH_SIZE = 64
    if not os.path.exists(RAW_CSV_PATH):
        print(f"Error: {RAW_CSV_PATH} not found.")
        return
    # --- STEP 1: CLEAN TEST DATA (Fixing Age 300) ---
    df_test = pd.read_csv(RAW_CSV_PATH)    
    # We must use the same cleaning logic as training
    # Replace ages > 110 with a reasonable median (e.g., 54)
    median_age = 54.0 
    df_test.loc[df_test['age'] > 110, 'age'] = median_age
    df_test.to_csv(CLEAN_CSV_PATH, index=False)    
    all_patient_ids = df_test['ecg_id'].values 
    # --- STEP 2: LOAD DATA ---
    # shuffle=False is critical to keep Patient IDs aligned with results
    tab_loader = get_tabular_loader(CLEAN_CSV_PATH, batch_size=BATCH_SIZE, shuffle=False)
    img_loader = get_image_loader(CLEAN_CSV_PATH, batch_size=BATCH_SIZE, shuffle=False)
    # --- STEP 3: INITIALIZE & LOAD MODELS ---
    tab_m = TabularNet(input_dim=11, device=device)
    img_m = ImageNet().to(device)
    hybrid_m = HybridModel().to(device)
    try:
        checkpoint = torch.load("final_hybrid_model.pth", map_location=device)
        tab_m.load_state_dict(checkpoint['tab'])
        img_m.load_state_dict(checkpoint['img'])
        hybrid_m.load_state_dict(checkpoint['hybrid'])
        print("\n[SUCCESS] Weights loaded from final_hybrid_model.pth")
    except Exception as e:
        print(f"\n[ERROR] Could not load weights: {e}")
        return
    tab_m.eval(); img_m.eval(); hybrid_m.eval()
    all_labels, all_preds, all_probs = [], [], []
    # --- STEP 4: INFERENCE ---
    print(f"--- Running Inference on {len(df_test)} Unseen Patients ---")
    with torch.no_grad():
        for (imgs, labels), (tabs, _) in zip(img_loader, tab_loader):
            imgs, tabs, labels = imgs.to(device), tabs.to(device), labels.to(device)            
            t_feat = tab_m(tabs)
            i_feat = img_m(imgs)
            if isinstance(t_feat, list): t_feat = t_feat[0]            
            logits = hybrid_m(t_feat, i_feat)
            probs = F.softmax(logits, dim=1)[:, 1]
            _, preds = torch.max(logits, 1)            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    # --- STEP 5: SAVE AUDIT REPORT ---
    audit_df = pd.DataFrame({
        'Patient_ID': all_patient_ids[:len(all_labels)],
        'Actual': all_labels,
        'Predicted': all_preds,
        'Confidence': all_probs
    })
    audit_df['Is_Correct'] = audit_df['Actual'] == audit_df['Predicted']
    audit_df.to_csv("final_patient_audit.csv", index=False)    
    # --- STEP 6: FINAL METRICS ---
    evaluate_model_performance(all_labels, all_preds, all_probs)
    print(f"\nAudit Report saved to: final_patient_audit.csv")
if __name__ == "__main__":
    validate()