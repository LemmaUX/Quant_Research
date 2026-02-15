import os
import sys
import numpy as np

# Adjust path to import utils from parent directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")

from utils import DataPoint, ScorerStepByStep
import pandas as pd


class PredictionModel:
    """
    Fast baseline using simple feature engineering and statistical patterns.
    This is much faster than deep learning and can serve as a good baseline.
    
    This class name must be PredictionModel to match the required API.
    """
    
    def __init__(self):
        self.current_seq_ix = None
        self.sequence_history = []
        
        # Learned coefficients (these would be tuned via validation)
        # For now using reasonable defaults
        self.coef_t0 = np.random.randn(32) * 0.01  # Small random weights
        self.coef_t1 = np.random.randn(32) * 0.01
        self.bias_t0 = 0.0
        self.bias_t1 = 0.0
        
        # Load coefficients if they exist
        coef_path = os.path.join(CURRENT_DIR, "coefficients.npz")
        if os.path.exists(coef_path):
            try:
                data = np.load(coef_path)
                self.coef_t0 = data['coef_t0']
                self.coef_t1 = data['coef_t1']
                self.bias_t0 = data['bias_t0']
                self.bias_t1 = data['bias_t1']
                print(f"Loaded coefficients from {coef_path}")
            except Exception as e:
                print(f"Warning: Could not load coefficients: {e}")
        else:
            print("No coefficients found. Using random initialization.")
        
        self.window_size = 10  # Smaller window for speed
        
    def predict(self, data_point: DataPoint) -> np.ndarray | None:
        """
        Make prediction using simple linear model.
        """
        # Reset state on new sequence
        if self.current_seq_ix != data_point.seq_ix:
            self.current_seq_ix = data_point.seq_ix
            self.sequence_history = []
        
        # Update history
        self.sequence_history.append(data_point.state.copy())
        
        # If prediction not needed, return None
        if not data_point.need_prediction:
            return None
        
        # Get recent history for feature calculation
        recent_states = self.sequence_history[-self.window_size:]
        
        # Calculate features from current state
        state = data_point.state
        
        # Feature engineering
        bid_prices = state[0:6]
        ask_prices = state[6:12]
        bid_volumes = state[12:18]
        ask_volumes = state[18:24]
        trade_prices = state[24:28]
        trade_volumes = state[28:32]
        
        # Calculate derived features
        spread = np.mean(ask_prices) - np.mean(bid_prices)
        mid_price = (np.mean(bid_prices) + np.mean(ask_prices)) / 2
        volume_imbalance = (np.sum(bid_volumes) - np.sum(ask_volumes)) / (np.sum(bid_volumes) + np.sum(ask_volumes) + 1e-8)
        
        # Price momentum (if we have history)
        if len(recent_states) > 1:
            prev_state = recent_states[-2]
            prev_mid = (np.mean(prev_state[0:6]) + np.mean(prev_state[6:12])) / 2
            momentum = mid_price - prev_mid
        else:
            momentum = 0.0
        
        # Simple linear prediction
        t0 = np.dot(state, self.coef_t0) + self.bias_t0
        t1 = np.dot(state, self.coef_t1) + self.bias_t1
        
        # Add some feature-based adjustments
        t0 += spread * 0.1 + volume_imbalance * 0.3 + momentum * 0.2
        t1 += spread * -0.05 + volume_imbalance * 0.2 + momentum * 0.15
        
        # Clip to reasonable range
        t0 = np.clip(t0, -6, 6)
        t1 = np.clip(t1, -6, 6)
        
        return np.array([t0, t1], dtype=np.float32)


def train_linear_model(train_path, valid_path):
    """
    Train a simple linear model using ridge regression.
    """
    print("Loading training data...")
    train_data = pd.read_parquet(train_path)
    
    # Extract features and targets where prediction is needed
    mask = train_data['need_prediction'] == True
    features = train_data.loc[mask, train_data.columns[3:35]].values
    targets = train_data.loc[mask, train_data.columns[35:]].values
    
    print(f"Training samples: {len(features)}")
    
    # Simple ridge regression
    from sklearn.linear_model import Ridge
    
    # Train separate models for each target
    print("Training model for t0...")
    model_t0 = Ridge(alpha=1.0)
    model_t0.fit(features, targets[:, 0])
    
    print("Training model for t1...")
    model_t1 = Ridge(alpha=1.0)
    model_t1.fit(features, targets[:, 1])
    
    # Save coefficients
    coef_path = os.path.join(CURRENT_DIR, "coefficients.npz")
    np.savez(
        coef_path,
        coef_t0=model_t0.coef_,
        coef_t1=model_t1.coef_,
        bias_t0=model_t0.intercept_,
        bias_t1=model_t1.intercept_
    )
    print(f"Saved coefficients to {coef_path}")
    
    # Validate
    print("\nValidating...")
    model = PredictionModel()
    scorer = ScorerStepByStep(valid_path)
    results = scorer.score(model)
    
    print("\nValidation Results:")
    print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
    for target in scorer.targets:
        print(f"  {target}: {results[target]:.6f}")
    
    return model


if __name__ == "__main__":
    train_path = f"{CURRENT_DIR}/../datasets/train.parquet"
    valid_path = f"{CURRENT_DIR}/../datasets/valid.parquet"
    
    # Check if we should train
    if "--train" in sys.argv:
        if not os.path.exists(train_path):
            print(f"Error: Training data not found at {train_path}")
            sys.exit(1)
        
        try:
            from sklearn.linear_model import Ridge
        except ImportError:
            print("scikit-learn is required for training. Installing...")
            import subprocess
            subprocess.run([sys.executable, "-m", "pip", "install", "scikit-learn"])
            from sklearn.linear_model import Ridge
        
        train_linear_model(train_path, valid_path)
    else:
        # Just test
        if os.path.exists(valid_path):
            print("Testing fast linear model...")
            model = PredictionModel()
            scorer = ScorerStepByStep(valid_path)
            
            results = scorer.score(model)
            
            print("\nResults:")
            print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
            for target in scorer.targets:
                print(f"  {target}: {results[target]:.6f}")
        else:
            print(f"Validation file not found: {valid_path}")
