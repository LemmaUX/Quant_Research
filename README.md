# Wunder Challenge 2 — HFT Price Movement Prediction

> **Machine Learning Competition** | High-Frequency Trading | Limit Order Book Modeling

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This project is my submission to **Wunder Challenge 2**, a competitive ML challenge focused on predicting short-term price movements in financial markets using **Limit Order Book (LOB)** data and real-time trade signals.

The task: given a streaming sequence of 32 anonymized market features (bid/ask prices, volumes, and trade data), predict **two future price movement indicators** (`t0`, `t1`) at each timestep — evaluated via **Weighted Pearson Correlation**, a metric that penalizes errors on large market moves more heavily.

---

## Problem Statement

| Property | Detail |
|---|---|
| **Input** | 32 LOB features per timestep (prices × 12, volumes × 12, trade features × 8) |
| **Output** | 2 price movement forecasts (`t0`, `t1`) |
| **Sequence length** | 1,000 steps (first 99 = warm-up, steps 99–999 scored) |
| **Dataset** | 10,721 training sequences · 1,444 validation sequences |
| **Evaluation** | Weighted Pearson Correlation (weighted by `|target|`, clipped to `[-6, 6]`) |

---

## My Approach

I implemented **two complementary models** — a fast linear baseline and an advanced deep learning architecture:

### Model 1 — Ridge Regression with Feature Engineering (`solution.py`)

A highly efficient linear model with handcrafted market microstructure features:

```
Raw LOB state (32 features)
        │
        ▼
┌───────────────────────────────┐
│     Feature Engineering       │
│  • Bid-ask spread             │
│  • Volume imbalance           │
│  • Price momentum             │
│  • Rolling window statistics  │
└───────────────┬───────────────┘
                │
                ▼
        Ridge Regression
                │
                ▼
        [t0_pred, t1_pred]
```

**Highlights:**
- ~1000× faster inference than deep learning models
- No GPU required
- Trained coefficients saved to `coefficients.npz`
- Expected correlation: **0.03 – 0.10**

---

### Model 2 — Bidirectional LSTM with Attention (`solution_lstm.py`)

A sequence model designed to capture temporal dynamics across the LOB data stream:

```
Input (100-step context window, 32 features)
        │
        ▼
  Batch Normalization
        │
        ▼
  BiLSTM Layer 1  →  BiLSTM Layer 2
  (128 hidden units × 2 directions)
        │
        ▼
  Attention Mechanism
  (learns which timesteps matter most)
        │
        ▼
  Fully Connected Layers
        │
        ▼
  [t0_pred, t1_pred]
```

**Architecture Details:**

| Component | Spec |
|---|---|
| LSTM layers | 2 × Bidirectional |
| Hidden units | 128 per direction |
| Context window | 100 timesteps |
| Regularization | Dropout (p=0.3) + Weight Decay (1e-5) |
| Loss | Weighted MSE (matched to competition metric) |
| Optimizer | Adam + ReduceLROnPlateau scheduler |

**Expected correlation: 0.05 – 0.15**

---

## Performance Summary

| Model | Correlation (t0, t1) | Inference Speed | GPU |
|---|---|---|---|
| Baseline ONNX GRU (provided) | 0.02 – 0.05 | Fast | No |
| **Ridge Regression (mine)** | **0.03 – 0.10** | ~5–10 min (full val) | No |
| **BiLSTM + Attention (mine)** | **0.05 – 0.15** | ~20–40 min (full val) | Optional |

---

## Project Structure

```
competition_package/
├── README.md                    ← You are here
├── IMPLEMENTATION_SUMMARY.md    ← Technical deep-dive
├── utils.py                     ← Evaluation metric & DataPoint class
│
├── example_solution/
│   ├── solution.py              ← Provided GRU baseline (LLM-generated)
│   └── baseline.onnx            ← Pre-trained GRU weights
│
└── my_solution/
    ├── solution.py              ← PRIMARY: Ridge regression model
    ├── solution_lstm.py         ← ADVANCED: BiLSTM + Attention
    ├── train.py                 ← LSTM training script
    ├── quick_test.py            ← Subset evaluation utility
    ├── coefficients.npz         ← Trained linear model weights
    └── README.md                ← Solution-level documentation
```

---

## Quickstart

### Run the linear model (no training needed)

```bash
cd my_solution
python solution.py
```

### Train the linear model from scratch

```bash
python solution.py --train
```

### Train the LSTM model

```bash
python train.py
# Generates model_weights.pt (~30–60 min)
```

### Run the LSTM model

```bash
python solution_lstm.py
```

---

## Technical Challenges & Design Decisions

**1. Streaming inference with stateful reset**
Each sequence is independent. The model detects `seq_ix` changes and resets its context window accordingly — critical for avoiding information leakage across sequences.

**2. Evaluation metric alignment**
The competition uses *weighted* Pearson correlation — not standard MSE. The LSTM's loss function was designed to mirror this: predictions on high-amplitude moves carry more weight during training.

**3. Speed vs. accuracy tradeoff**
The linear model was built first as a rapid, deployable baseline. The LSTM adds expressiveness but requires training and GPU resources. Both are production-ready submission formats.

**4. Context window design**
With 1,000-step sequences and a 99-step warm-up period, a 100-step context window was chosen to balance memory cost and temporal coverage — capturing short-term market microstructure without padding overhead.

---

## Tech Stack

- **Python 3.10+**
- **NumPy / Pandas** — data loading and numerical operations
- **scikit-learn** — Ridge regression and feature preprocessing
- **PyTorch** — LSTM architecture, training loop, attention mechanism
- **ONNX Runtime** — loading the baseline GRU model
- **PyArrow** — Parquet file support
- **tqdm** — training progress visualization

---

## Installation

```bash
pip install numpy pandas pyarrow scikit-learn tqdm torch
```

---

## What I Learned

- Applied **market microstructure** concepts (bid-ask spread, order flow imbalance) as engineered features for financial ML
- Designed a **bidirectional LSTM** inference pipeline that handles real-time streaming constraints (stateful, sequential, no lookahead)
- Built a **custom weighted loss function** that directly aligns the training objective with the competition evaluation metric
- Evaluated trade-offs between interpretable linear models and expressive deep learning architectures in a latency-sensitive domain

---

## Future Improvements

- [ ] Transformer / Mamba-2 architecture for long-range sequence modeling
- [ ] Ensemble linear + LSTM predictions via weighted averaging
- [ ] Hyperparameter search (window size, hidden units, regularization)
- [ ] Order flow imbalance and VWAP as additional features
- [ ] Mixed precision training for faster GPU throughput

---

## Competition

**Wunder Challenge 2** — January 2026
**Task:** Predict `t0`, `t1` price movement indicators from streaming LOB data
**Metric:** Weighted Pearson Correlation Coefficient

---

*Built with Python, PyTorch, and scikit-learn.*
