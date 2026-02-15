import os
import sys
import numpy as np
import torch
import torch.nn as nn

# Adjust path to import utils from parent directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")

from utils import DataPoint, ScorerStepByStep


class LSTMModel(nn.Module):
    """
    Advanced LSTM model for sequence prediction.
    
    Architecture:
    - Input: 32 features (LOB + trade data)
    - 2-layer bidirectional LSTM with 128 hidden units
    - Dropout for regularization
    - Output: 2 predictions (t0, t1)
    """
    
    def __init__(self, input_size=32, hidden_size=128, num_layers=2, output_size=2, dropout=0.3):
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Feature normalization
        self.batch_norm = nn.BatchNorm1d(input_size)
        
        # Bidirectional LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_size * 2, 1)
        
        # Output layers
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x, hidden=None):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch, seq_len, features)
            hidden: Optional hidden state
            
        Returns:
            output: Predictions of shape (batch, output_size)
            hidden: Updated hidden state
        """
        batch_size, seq_len, features = x.shape
        
        # Normalize features
        x_reshaped = x.reshape(-1, features)
        x_norm = self.batch_norm(x_reshaped)
        x_norm = x_norm.reshape(batch_size, seq_len, features)
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x_norm, hidden)
        
        # Attention mechanism - focus on important timesteps
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Output layers
        out = self.fc1(context)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out, hidden


class PredictionModel:
    """
    Improved solution using LSTM with attention mechanism.
    
    This model uses:
    - Bidirectional LSTM to capture both past and future context
    - Attention mechanism to focus on important timesteps
    - Batch normalization for stable training
    - Dropout for regularization
    """
    
    def __init__(self):
        self.current_seq_ix = None
        self.sequence_history = []
        
        # Initialize model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = LSTMModel(
            input_size=32,
            hidden_size=128,
            num_layers=2,
            output_size=2,
            dropout=0.3
        ).to(self.device)
        
        # Try to load pre-trained weights
        model_path = os.path.join(CURRENT_DIR, "model_weights.pt")
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
                print(f"Loaded model weights from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load model weights: {e}")
                print("Using untrained model (will return zeros)")
        else:
            print("No pre-trained weights found. Using untrained model (will return zeros)")
        
        self.model.eval()
        
        # Configuration
        self.window_size = 100  # Use last 100 steps for prediction
        
    def predict(self, data_point: DataPoint) -> np.ndarray | None:
        """
        Make prediction for a single data point.
        
        Args:
            data_point: DataPoint containing sequence info and features
            
        Returns:
            Prediction array of shape (2,) or None if prediction not needed
        """
        # Reset state on new sequence
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.sequence_history = []
        
        # Update history with current state
        self.sequence_history.append(data_point.state.copy())
        
        # If prediction not needed, return None
        if not data_point.need_prediction:
            return None
        
        # Prepare input window (last window_size steps)
        history_window = self.sequence_history[-self.window_size:]
        
        # Pad with zeros if history is shorter than window_size
        if len(history_window) < self.window_size:
            padding_needed = self.window_size - len(history_window)
            padding = [np.zeros_like(history_window[0])] * padding_needed
            history_window = padding + history_window
        
        # Convert to tensor
        data_array = np.array(history_window, dtype=np.float32)
        data_tensor = torch.from_numpy(data_array).unsqueeze(0).to(self.device)
        
        # Make prediction (don't pass hidden state - let it be stateless)
        with torch.no_grad():
            output, _ = self.model(data_tensor, None)
            prediction = output.cpu().numpy()[0]
        
        return prediction


class SimpleMovingAveragePredictionModel:
    """
    Simple baseline using moving averages and feature engineering.
    This can be used as a fallback or ensemble component.
    """
    
    def __init__(self):
        self.current_seq_ix = None
        self.sequence_history = []
        self.target_history = []
        
    def predict(self, data_point: DataPoint) -> np.ndarray | None:
        # Reset state on new sequence
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.sequence_history = []
            self.target_history = []
        
        # Update history
        self.sequence_history.append(data_point.state.copy())
        
        # If prediction not needed, return None
        if not data_point.need_prediction:
            return None
        
        # Simple heuristic: use features to predict targets
        # This is a placeholder - replace with actual trained model
        state = data_point.state
        
        # Extract bid-ask spread and volume imbalance
        bid_prices = state[0:6]  # p0-p5
        ask_prices = state[6:12]  # p6-p11
        bid_volumes = state[12:18]  # v0-v5
        ask_volumes = state[18:24]  # v6-v11
        
        # Calculate features
        spread = np.mean(ask_prices) - np.mean(bid_prices)
        volume_imbalance = (np.sum(bid_volumes) - np.sum(ask_volumes)) / (np.sum(bid_volumes) + np.sum(ask_volumes) + 1e-8)
        
        # Simple linear prediction (placeholder coefficients)
        t0 = spread * 0.1 + volume_imbalance * 0.5
        t1 = spread * -0.05 + volume_imbalance * 0.3
        
        return np.array([t0, t1], dtype=np.float32)


if __name__ == "__main__":
    # Local testing
    test_file = f"{CURRENT_DIR}/../datasets/valid.parquet"
    
    if os.path.exists(test_file):
        print("Testing LSTM model...")
        model = PredictionModel()
        scorer = ScorerStepByStep(test_file)
        
        results = scorer.score(model)
        
        print("\nResults:")
        print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
        for target in scorer.targets:
            print(f"  {target}: {results[target]:.6f}")
    else:
        print(f"Validation file not found: {test_file}")
        print("Please ensure datasets/valid.parquet exists.")
