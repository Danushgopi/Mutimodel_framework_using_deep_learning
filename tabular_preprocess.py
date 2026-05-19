import pandas as pd
import torch
import joblib
import os
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

def get_tabular_loader(path="cleaned_training_data.csv"):
    print("\nStarting data preparation...\n")
    
    # Step 1: Load the dataset
    if not os.path.exists(path):
        print(f"Error: File '{path}' not found. Please check the path.")
        return
    
    df = pd.read_csv(path)
    print("Dataset loaded successfully.")

    # Step 2: Select features (X) and target (y)
    feature_cols = [
        'age', 'sex', 'height', 'weight', 'ap_hi', 'ap_lo',
        'cholesterol', 'gluc', 'smoke', 'alco', 'active'
    ]
    
    X_raw = df[feature_cols].values
    y_raw = df["cardio"].values
    
    print(f"Number of features selected: {len(feature_cols)}")
    print("Target column: 'cardio'\n")

    # Step 3: Handle missing values and scale the data
    print("Applying preprocessing...")

    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()
    X_imputed = imputer.fit_transform(X_raw)
    X_scaled = scaler.fit_transform(X_imputed)
    print("Missing values handled and data scaled successfully.")
    # Step 4: Save preprocessors (for reuse in deployment)
    joblib.dump(imputer, "median_imputer.pkl", compress=3)
    joblib.dump(scaler, "robust_scaler.pkl", compress=3)
    print("Preprocessors saved:")
    print("median_imputer.pkl")
    print("robust_scaler.pkl\n")
    # Step 5: Convert to PyTorch tensors
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    y_tensor = torch.tensor(y_raw, dtype=torch.long)
    print("Data is ready for training.")
    print(f"X shape: {X_tensor.shape}")
    print(f"y shape: {y_tensor.shape}\n")
    # Optional: Save tensors to skip preprocessing next time
    # torch.save({'X': X_tensor, 'y': y_tensor}, 'processed_data.pth')
    return X_tensor, y_tensor
if __name__ == "__main__":
    X, y = get_tabular_loader()