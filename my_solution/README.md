# Advanced LSTM Solution for Wunder Challenge 2

This solution implements an advanced LSTM model with attention mechanism for predicting future price movements from Limit Order Book data.

## Architecture

The model uses the following components:

1. **Bidirectional LSTM**: Captures both past and future context in the sequence
2. **Attention Mechanism**: Focuses on the most important timesteps
3. **Batch Normalization**: Stabilizes training and improves convergence
4. **Dropout Regularization**: Prevents overfitting
5. **Multi-layer Design**: 2 LSTM layers with 128 hidden units each

## Key Features

- **Input**: 32 features (12 price features, 12 volume features, 8 trade features)
- **Output**: 2 predictions (t0, t1)
- **Window Size**: 100 timesteps
- **Hidden Size**: 128 units per layer
- **Layers**: 2 bidirectional LSTM layers

## Files

- `solution.py`: Main prediction model implementing the required `PredictionModel` class
- `train.py`: Training script to train the LSTM model on the competition data
- `model_weights.pt`: Trained model weights (generated after training)
- `README.md`: This file

## How to Use

### Step 1: Train the Model

Before using the model for predictions, you need to train it:

```bash
cd my_solution
python train.py
```

This will:
- Load the training data from `datasets/train.parquet`
- Train the LSTM model for 50 epochs
- Validate on `datasets/valid.parquet`
- Save the best model weights to `model_weights.pt`

Training takes approximately 30-60 minutes depending on your hardware.

### Step 2: Test the Model

After training, test the model on validation data:

```bash
python solution.py
```

This will:
- Load the trained model weights
- Run predictions on the validation set
- Display the Weighted Pearson correlation scores for t0, t1, and the mean

### Step 3: Create Submission

To create a submission zip file:

```bash
# From the my_solution directory
zip -r ../my_submission.zip .
```

Or on Windows PowerShell:

```powershell
Compress-Archive -Path * -DestinationPath ..\my_submission.zip
```

Make sure the zip contains:
- `solution.py`
- `model_weights.pt`

## Model Details

### Loss Function

The model uses a weighted MSE loss that emphasizes predictions on timesteps with larger target values, matching the competition's evaluation metric.

### Optimizer

- **Optimizer**: Adam
- **Learning Rate**: 0.001
- **Weight Decay**: 1e-5 (L2 regularization)
- **Scheduler**: ReduceLROnPlateau (reduces LR when validation loss plateaus)

### Data Processing

- **Normalization**: Batch normalization on input features
- **Context Window**: Last 100 timesteps
- **Padding**: Zero-padding for early steps in sequences
- **State Reset**: Hidden state reset at the start of each new sequence

## Expected Performance

The baseline GRU model achieves a correlation around 0.02-0.05. This advanced LSTM model is expected to achieve:

- **t0 correlation**: 0.05-0.15
- **t1 correlation**: 0.05-0.15
- **Mean correlation**: 0.05-0.15

Actual performance will depend on:
- Training data quality
- Hyperparameter tuning
- Training duration
- Hardware capabilities

## Requirements

```
numpy
pandas
torch
tqdm
pyarrow
```

Install with:

```bash
pip install numpy pandas torch tqdm pyarrow
```

## Improvements to Consider

1. **Hyperparameter Tuning**:
   - Try different hidden sizes (64, 256, 512)
   - Experiment with number of layers (1, 3, 4)
   - Adjust window size (50, 150, 200)

2. **Model Architecture**:
   - Add more attention heads (multi-head attention)
   - Try Transformer architecture
   - Experiment with GRU vs LSTM
   - Consider Mamba-2 or other state-space models

3. **Feature Engineering**:
   - Calculate bid-ask spread explicitly
   - Add volume imbalance features
   - Include price momentum indicators
   - Add rolling statistics

4. **Training Enhancements**:
   - Data augmentation (noise injection, masking)
   - Cross-validation across sequences
   - Ensemble multiple models
   - Use mixed precision training (faster on GPU)

5. **Advanced Techniques**:
   - Self-supervised pretraining
   - Meta-learning for fast adaptation
   - Quantization for faster inference

## Troubleshooting

**Issue**: Model returns all zeros
- **Solution**: Make sure you've run `train.py` first to generate `model_weights.pt`

**Issue**: CUDA out of memory
- **Solution**: Reduce batch size in `train.py` (try 16 or 8)

**Issue**: Training is very slow
- **Solution**: Reduce number of epochs or use a GPU if available

**Issue**: Low correlation scores
- **Solution**: Train for more epochs, try different hyperparameters, or add feature engineering

## Contact

For questions about this solution, please refer to the competition documentation or forums.
