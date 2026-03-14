"""
Common Configuration - Shared across all models
ENHANCED: Added data augmentation, classification targets, and better defaults
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# API Keys
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY", "")
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "")
EODHD_API_KEY = os.getenv("EODHD_API_KEY", "")

# Data collection settings
DAYS_OF_HISTORY = 730  # 2 years
DATA_INTERVAL = "1d"
MAX_RETRIES = 3
RETRY_DELAY = 5

# Base directory (ReasoningModel folder)
BASE_DIR = Path(__file__).parent.parent.absolute()

# Directory paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Create subdirectories for crypto and forex
CRYPTO_RAW_DIR = RAW_DATA_DIR / "crypto"
FOREX_RAW_DIR = RAW_DATA_DIR / "forex"
CRYPTO_PROCESSED_DIR = PROCESSED_DATA_DIR / "crypto"
FOREX_PROCESSED_DIR = PROCESSED_DATA_DIR / "forex"
CRYPTO_MODELS_DIR = MODELS_DIR / "crypto"
FOREX_MODELS_DIR = MODELS_DIR / "forex"

for directory in [CRYPTO_RAW_DIR, FOREX_RAW_DIR, CRYPTO_PROCESSED_DIR, FOREX_PROCESSED_DIR, CRYPTO_MODELS_DIR, FOREX_MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# File naming patterns
RAW_DATA_FILE = "raw_data_{}.csv"
PROCESSED_DATA_FILE = "{}_processed.npz"
MODEL_FILE = "{}_model_{}.h5"

# Common model parameters
TRAIN_TEST_SPLIT = 0.8
VALIDATION_SPLIT = 0.15
RANDOM_SEED = 42

# ============================================================
# NEW: Data Augmentation Settings (Maximize Limited Data)
# ============================================================
USE_OVERLAPPING_SEQUENCES = True  # Get 3-5x more sequences
DEFAULT_SEQUENCE_STRIDE = 5  # Lower = more overlap = more data

# Multi-timeframe data augmentation
USE_MULTI_TIMEFRAME = False  # Set True if you have intraday data
TIMEFRAMES = ['1d', '12h', '8h', '6h']  # If available

# ============================================================
# NEW: Target Formulation (Classification vs Regression)
# ============================================================
# Options: 'regression', 'binary', 'tristate', 'profit_target'
TARGET_TYPE = 'tristate'  # RECOMMENDED for limited data

# Classification thresholds (for crypto - will override in forex config)
BINARY_THRESHOLD = 0.0  # Simple up/down
TRISTATE_UP_THRESHOLD = 0.015  # 1.5% up = bullish
TRISTATE_DOWN_THRESHOLD = -0.015  # -1.5% down = bearish

# Profit target settings (for 'profit_target' type)
TAKE_PROFIT_PCT = 0.02  # 2% profit target
STOP_LOSS_PCT = -0.01  # -1% stop loss

# Prediction horizon
PREDICTION_HORIZON = 1  # Predict next N periods ahead

# ============================================================
# NEW: Model Architecture Options
# ============================================================
# Options: 'lstm', 'tcn', 'hybrid', 'ensemble'
MODEL_ARCHITECTURE = 'lstm'  # Start with LSTM, can test others

# Ensemble settings (if MODEL_ARCHITECTURE = 'ensemble')
USE_ENSEMBLE = False
ENSEMBLE_MODELS = ['lstm', 'rf', 'xgboost']  # Multiple model types

# ============================================================
# Enhanced Feature Engineering
# ============================================================
# Feature categories to include
INCLUDE_MICROSTRUCTURE = True  # Candlestick patterns, shadows
INCLUDE_VOLATILITY_REGIME = True  # Vol clustering, regime detection
INCLUDE_ADVANCED_MOMENTUM = True  # Multi-timeframe momentum
INCLUDE_TREND_FEATURES = True  # MA crossovers, ADX, trend strength
INCLUDE_PATTERN_FEATURES = True  # BB bands, support/resistance

# ============================================================
# Set random seeds for reproducibility
# ============================================================
import numpy as np
import random
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
try:
    import tensorflow as tf
    tf.random.set_seed(RANDOM_SEED)
    # Ensure deterministic ops
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
except:
    pass

# Base features
BASE_FEATURES = ['open', 'high', 'low', 'close', 'volume']

# Technical indicator settings
MOMENTUM_PERIODS = [5, 10, 20]
MA_PERIODS = [7, 21, 50, 100, 200]  # Added longer MAs
EMA_PERIODS = [12, 26, 50]  # For MACD and trend
VOLATILITY_WINDOWS = [7, 14, 21]  # Multiple timeframes
RSI_PERIODS = [7, 14, 21]  # Multiple RSI periods
VOLUME_MA_PERIOD = 20
ATR_PERIOD = 14
ADX_PERIOD = 14

# Bollinger Bands
BB_WINDOWS = [20, 50]
BB_STD = 2

# ============================================================
# NEW: Training Improvements
# ============================================================
# Early stopping patience (epochs without improvement)
EARLY_STOPPING_PATIENCE = 15

# Learning rate reduction
REDUCE_LR_PATIENCE = 7
REDUCE_LR_FACTOR = 0.5
MIN_LEARNING_RATE = 0.00001

# Gradient clipping (prevents exploding gradients)
CLIP_NORM = 1.0

# ============================================================
# NEW: Evaluation Metrics
# ============================================================
# Metrics to track during training
TRACK_METRICS = [
    'accuracy',  # Classification accuracy
    'precision',  # Precision for positive class
    'recall',  # Recall for positive class
    'f1_score',  # F1 score
]

# Economic metrics (calculated post-training)
CALCULATE_SHARPE = True
CALCULATE_MAX_DRAWDOWN = True
CALCULATE_PROFIT_FACTOR = True

# ============================================================
# Logging and Verbosity
# ============================================================
VERBOSE = 1  # 0=silent, 1=progress bar, 2=one line per epoch
SAVE_TRAINING_PLOTS = True
SAVE_PREDICTION_ANALYSIS = True

print("✓ Common configuration loaded")
print(f"  → Target type: {TARGET_TYPE}")
print(f"  → Sequence stride: {DEFAULT_SEQUENCE_STRIDE}")
print(f"  → Model architecture: {MODEL_ARCHITECTURE}")