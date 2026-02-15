import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

# Adjust path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")

from solution import LSTMModel


class LOBDataset(Dataset):
    """
    Dataset for Limit Order Book sequences.
    """
    
    def __init__(self, parquet_path, window_size=100):
        self.data = pd.read_parquet(parquet_path)
        self.window_size = window_size
        
        # Extract sequences
        self.sequences = []
        for seq_id in self.data['seq_ix'].unique():
            seq_data = self.data[self.data['seq_ix'] == seq_id]
            
            # Features are columns 3:35 (32 features)
            features = seq_data.iloc[:, 3:35].values.astype(np.float32)
            # Targets are columns 35:37 (t0, t1)
            targets = seq_data.iloc[:, 35:37].values.astype(np.float32)
            # need_prediction flag
            need_pred = seq_data['need_prediction'].values
            
            self.sequences.append({
                'features': features,
                'targets': targets,
                'need_prediction': need_pred
            })
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        features = seq['features']
        targets = seq['targets']
        need_pred = seq['need_prediction']
        
        # For training, we'll create samples with window_size context
        # We only train on steps where need_prediction is True (steps 99-999)
        samples = []
        
        for i in range(len(features)):
            if need_pred[i]:
                # Get context window
                start_idx = max(0, i - self.window_size + 1)
                context = features[start_idx:i+1]
                
                # Pad if needed
                if len(context) < self.window_size:
                    padding = np.zeros((self.window_size - len(context), features.shape[1]), dtype=np.float32)
                    context = np.vstack([padding, context])
                else:
                    context = context[-self.window_size:]
                
                target = targets[i]
                samples.append((context, target))
        
        return samples


def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences.
    """
    # Flatten batch (each item is a list of samples)
    all_samples = []
    for item in batch:
        all_samples.extend(item)
    
    if len(all_samples) == 0:
        return None
    
    contexts = np.stack([s[0] for s in all_samples])
    targets = np.stack([s[1] for s in all_samples])
    
    return torch.from_numpy(contexts), torch.from_numpy(targets)


def weighted_mse_loss(predictions, targets):
    """
    Weighted MSE loss that emphasizes larger target values.
    """
    weights = torch.abs(targets).mean(dim=1, keepdim=True)
    weights = torch.maximum(weights, torch.tensor(1e-8))
    
    squared_errors = (predictions - targets) ** 2
    weighted_errors = squared_errors * weights
    
    return weighted_errors.mean()


def train_model(train_path, valid_path, epochs=50, batch_size=32, lr=0.001):
    """
    Train the LSTM model.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    print("Loading training data...")
    train_dataset = LOBDataset(train_path, window_size=100)
    print(f"Training sequences: {len(train_dataset)}")
    
    print("Loading validation data...")
    valid_dataset = LOBDataset(valid_path, window_size=100)
    print(f"Validation sequences: {len(valid_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0  # Use 0 for Windows compatibility
    )
    
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    # Initialize model
    model = LSTMModel(
        input_size=32,
        hidden_size=128,
        num_layers=2,
        output_size=2,
        dropout=0.3
    ).to(device)
    
    # Loss and optimizer
    criterion = weighted_mse_loss
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    
    best_valid_loss = float('inf')
    
    # Training loop
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch in pbar:
            if batch is None:
                continue
            
            contexts, targets = batch
            contexts = contexts.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions, _ = model(contexts)
            loss = criterion(predictions, targets)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / max(train_batches, 1)
        
        # Validation phase
        model.eval()
        valid_loss = 0.0
        valid_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} [Valid]")
            for batch in pbar:
                if batch is None:
                    continue
                
                contexts, targets = batch
                contexts = contexts.to(device)
                targets = targets.to(device)
                
                predictions, _ = model(contexts)
                loss = criterion(predictions, targets)
                
                valid_loss += loss.item()
                valid_batches += 1
                
                pbar.set_postfix({'loss': loss.item()})
        
        avg_valid_loss = valid_loss / max(valid_batches, 1)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.6f}, Valid Loss: {avg_valid_loss:.6f}")
        
        # Learning rate scheduling
        scheduler.step(avg_valid_loss)
        
        # Save best model
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            save_path = os.path.join(CURRENT_DIR, "model_weights.pt")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model to {save_path}")
    
    print("Training complete!")
    return model


if __name__ == "__main__":
    train_path = f"{CURRENT_DIR}/../datasets/train.parquet"
    valid_path = f"{CURRENT_DIR}/../datasets/valid.parquet"
    
    if not os.path.exists(train_path):
        print(f"Error: Training data not found at {train_path}")
        sys.exit(1)
    
    if not os.path.exists(valid_path):
        print(f"Error: Validation data not found at {valid_path}")
        sys.exit(1)
    
    print("Starting model training...")
    model = train_model(
        train_path=train_path,
        valid_path=valid_path,
        epochs=50,
        batch_size=32,
        lr=0.001
    )
    
    print("\nTraining finished. You can now use the trained model with solution.py")
