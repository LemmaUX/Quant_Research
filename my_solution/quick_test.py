import os
import sys
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")

from utils import ScorerStepByStep, DataPoint
import numpy as np


def create_test_subset(input_path, output_path, num_sequences=10):
    """
    Create a small test subset with just a few sequences.
    """
    print(f"Loading data from {input_path}...")
    data = pd.read_parquet(input_path)
    
    # Get unique sequence IDs
    unique_seqs = data['seq_ix'].unique()
    print(f"Total sequences: {len(unique_seqs)}")
    
    # Select first N sequences
    selected_seqs = unique_seqs[:num_sequences]
    print(f"Selecting {len(selected_seqs)} sequences for testing...")
    
    # Filter data
    test_data = data[data['seq_ix'].isin(selected_seqs)]
    
    # Save
    test_data.to_parquet(output_path)
    print(f"Saved test subset to {output_path}")
    print(f"Test subset size: {len(test_data)} rows")
    
    return output_path


def test_solution_quick():
    """
    Quick test on a small subset of data.
    """
    valid_path = f"{CURRENT_DIR}/../datasets/valid.parquet"
    test_subset_path = f"{CURRENT_DIR}/test_subset.parquet"
    
    # Create small test set
    if not os.path.exists(test_subset_path):
        create_test_subset(valid_path, test_subset_path, num_sequences=10)
    
    # Test different solutions
    print("\n" + "="*60)
    print("Testing Fast Linear Model")
    print("="*60)
    
    try:
        from solution_fast import FastPredictionModel
        model = FastPredictionModel()
        scorer = ScorerStepByStep(test_subset_path)
        results = scorer.score(model)
        
        print("\nFast Linear Model Results:")
        print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
        for target in scorer.targets:
            print(f"  {target}: {results[target]:.6f}")
    except Exception as e:
        print(f"Error testing fast model: {e}")
    
    print("\n" + "="*60)
    print("Testing LSTM Model")
    print("="*60)
    
    try:
        from solution import PredictionModel
        model = PredictionModel()
        scorer = ScorerStepByStep(test_subset_path)
        results = scorer.score(model)
        
        print("\nLSTM Model Results:")
        print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
        for target in scorer.targets:
            print(f"  {target}: {results[target]:.6f}")
    except Exception as e:
        print(f"Error testing LSTM model: {e}")
    
    print("\n" + "="*60)
    print("Testing Baseline (ONNX GRU)")
    print("="*60)
    
    try:
        sys.path.insert(0, f"{CURRENT_DIR}/../example_solution")
        from example_solution.solution import PredictionModel as BaselineModel
        model = BaselineModel()
        scorer = ScorerStepByStep(test_subset_path)
        results = scorer.score(model)
        
        print("\nBaseline Model Results:")
        print(f"Mean Weighted Pearson correlation: {results['weighted_pearson']:.6f}")
        for target in scorer.targets:
            print(f"  {target}: {results[target]:.6f}")
    except Exception as e:
        print(f"Error testing baseline model: {e}")


if __name__ == "__main__":
    test_solution_quick()
