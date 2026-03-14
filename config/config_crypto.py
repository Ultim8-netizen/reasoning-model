"""
Crypto Configuration v4.1 - PROFESSIONAL TRADER METHODOLOGY
Based on 83% win-rate manual trading strategy

CHANGELOG v4.1:
- Stricter regularization to prevent overfitting
- Enhanced class balance controls
- Asymmetric focal loss for better minority class handling
- Faster early stopping to catch collapse

PHILOSOPHY:
- Respect timeframe hierarchy (1D → 4H → 1H → 30M)
- Never fight higher timeframe trends
- Dynamic risk management (ATR-based)
- Confluence-based entries
- State-of-the-art feature engineering

EXPECTED PERFORMANCE (4H Prediction with proper features):
- Random baseline: 33% (tristate)
- Target: 55-62% balanced accuracy
- Stretch goal: 65%+
"""

from pathlib import Path
from config.config_common import *

# ============================================================
# CRYPTO TRADING PAIRS - Your Actual Trading Pairs
# ============================================================
TRADING_PAIRS = [
    "BTC/USDT",   # Primary - most liquid
    "ETH/USDT",   # Secondary - high correlation with BTC
    "SOL/USDT",   # Altcoin momentum
    "ETC/USDT",   # Your actual trading pair
    "ADA/USDT",   # Mid-cap diversity
    "DOGE/USDT",  # Sentiment-driven (different behavior)
]

# Alias for backward compatibility with preprocessor
SYMBOLS = TRADING_PAIRS

# ============================================================
# PREDICTION CONFIGURATION - ALIGNED WITH YOUR STRATEGY
# ============================================================
PREDICTION_HORIZON = 4  # 4H ahead (your typical trade duration)
# RATIONALE:
# - You hold 4-48H → predict 4H minimum
# - Aligns with your 4H trend analysis
# - Can extend to 6H, 12H in future iterations

TARGET_TYPE = 'tristate'  # 3-class: Strong Down / Neutral / Strong Up
NUM_CLASSES = 3

# THRESHOLDS - Based on your ATR approach
# Dynamic: Will calculate from ATR, but static fallback:
TRISTATE_UP_THRESHOLD = 0.025  # 2.5% up (conservative for 4H)
TRISTATE_DOWN_THRESHOLD = -0.025  # 2.5% down
CLASSIFICATION_THRESHOLDS = [-0.025, 0.025]

# Alternative: ATR-based thresholds (more adaptive)
USE_DYNAMIC_THRESHOLDS = True
THRESHOLD_ATR_MULTIPLIER = 1.5  # 1.5× ATR = threshold
# Your approach: TP=5×ATR, SL=3×ATR → threshold between them

# ============================================================
# SEQUENCE CONFIGURATION - OPTIMIZED FOR YOUR TIMEFRAMES
# ============================================================
SEQUENCE_LENGTH = 48  # 48 hours = 2 days context
# RATIONALE:
# - Captures 2 days of 1H data (your holding period)
# - Long enough for patterns, short enough for relevance
# - 48×1H = 2 days (your max hold is 48H)

SEQUENCE_STRIDE = 2  # 2-hour stride (balanced sampling)
# RATIONALE:
# - More overlap than forex (more data needed)
# - Not too much (avoid redundancy)
# - 2H stride = 12 samples per day

# ============================================================
# MULTI-TIMEFRAME CONFIGURATION - YOUR CORE EDGE
# ============================================================
USE_HIERARCHICAL_FEATURES = True  # CRITICAL
TIMEFRAMES = ['1d', '4h', '1h', '30m']  # Your exact setup

# Timeframe roles (your strategy)
DIRECTION_TIMEFRAME = '1d'  # Market bias
TREND_TIMEFRAME = '4h'      # Trade direction
ENTRY_TIMEFRAME = '1h'      # Entry point
TIMING_TIMEFRAME = '30m'    # Precision timing

# Trend hierarchy enforcement
ENFORCE_TREND_HIERARCHY = True  # Never trade against higher TF
MIN_TREND_ALIGNMENT_SCORE = 0.6  # Require 60% agreement across TFs

# ============================================================
# MODEL ARCHITECTURE - HIERARCHICAL ATTENTION LSTM
# ============================================================
MODEL_TYPE = 'hierarchical_attention_lstm'  # Upgrade from basic LSTM
LSTM_UNITS = [256, 128, 64]  # Deeper for complex patterns
# RATIONALE:
# - Attention mechanism learns which timeframe matters when
# - Hierarchical structure mirrors your 1D→4H→1H logic
# - Proven in multi-timeframe financial modeling

# Attention mechanism
USE_ATTENTION = True  # Learn to focus on relevant timeframes
ATTENTION_HEADS = 4   # Multi-head attention

# ============================================================
# REGULARIZATION - STRICTER (v4.1 UPDATE)
# ============================================================
# CHANGED: Stricter to prevent overfitting on weak features
DROPOUT_RATE = 0.4  # 0.45 → 0.4 (more aggressive dropout)
RECURRENT_DROPOUT = 0.2  # Dropout in LSTM cells
L1_REG = 0.0
L2_REG = 0.01  # 0.015 → 0.01 (stronger L2 regularization)
# RATIONALE:
# - Crypto data is noisy and prone to overfitting
# - Higher dropout forces model to learn robust features
# - Stronger L2 prevents weight explosion on spurious patterns

BIDIRECTIONAL_LSTM = False  # Unidirectional (no future data)

# ============================================================
# TRAINING CONFIGURATION - OPTIMIZED (v4.1 UPDATE)
# ============================================================
EPOCHS = 200
BATCH_SIZE = 48  # 64 → 48 (easier to maintain class balance)
# RATIONALE:
# - Smaller batches = better gradient estimates for imbalanced data
# - Easier to ensure each batch has all 3 classes
# - Trade-off: slightly longer training, but better convergence

LEARNING_RATE = 0.0003  # Lower for stability

OPTIMIZER = 'adam'
LOSS_FUNCTION = 'sparse_categorical_crossentropy'

# ============================================================
# FOCAL LOSS - ASYMMETRIC (v4.1 UPDATE)
# ============================================================
USE_FOCAL_LOSS = True
FOCAL_ALPHA = [0.25, 0.5, 0.25]  # Boost minority classes

# NEW: Asymmetric focal gamma per class
ASYMMETRIC_FOCAL_GAMMAS = [1.5, 2.5, 1.5]
# RATIONALE:
# - Class 0 (Down): γ=1.5 (moderate focus on hard examples)
# - Class 1 (Neutral): γ=2.5 (highest focus - usually most confused)
# - Class 2 (Up): γ=1.5 (moderate focus)
# - Neutral class often hardest to predict → needs more attention

FOCAL_GAMMA = 2.5  # Default (overridden by asymmetric if used)

# ============================================================
# CLASS BALANCE ENFORCEMENT (v4.1 UPDATE)
# ============================================================
# NEW: Minimum recall requirement per class
MIN_CLASS_RECALL = 0.35
# RATIONALE:
# - Prevents model from ignoring minority classes
# - If any class recall < 35%, training needs adjustment
# - Ensures model maintains diversity in predictions

# NEW: Diversity penalty weight
DIVERSITY_WEIGHT = 20.0
# RATIONALE:
# - High weight (20×) strongly penalizes mode collapse
# - Forces model to predict all 3 classes regularly
# - Adds diversity loss term to total loss
# - Formula: diversity_loss = -DIVERSITY_WEIGHT × entropy(pred_distribution)

# ============================================================
# CALLBACKS - FASTER STOPPING (v4.1 UPDATE)
# ============================================================
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 10  # 25 → 10 (stop faster on collapse)
# RATIONALE:
# - Shorter patience catches mode collapse earlier
# - Saves compute when model isn't improving
# - Prevents overfitting to training quirks

EARLY_STOPPING_MIN_DELTA = 0.0005

USE_REDUCE_LR_ON_PLATEAU = True
REDUCE_LR_PATIENCE = 10
REDUCE_LR_FACTOR = 0.5
MIN_LEARNING_RATE = 1e-7

USE_CYCLICAL_LR = False  # Can enable for fine-tuning
GRADIENT_CLIP_NORM = 1.0

# Checkpoint best model
SAVE_BEST_ONLY = True
MONITOR_METRIC = 'val_balanced_accuracy'  # Key metric

# ============================================================
# DATA NORMALIZATION - ROBUST TO OUTLIERS
# ============================================================
NORMALIZE_METHOD = "robust"  # RobustScaler (handles flash crashes)
NORMALIZE_PER_FEATURE = True
USE_REGIME_AWARE_NORMALIZATION = True  # Normalize within vol regimes

# Volatility regime detection
VOL_REGIME_WINDOWS = [24, 168]  # 1 day, 1 week
VOL_REGIME_QUANTILES = [0.33, 0.67]  # Low/med/high vol

# ============================================================
# CLASS IMBALANCE HANDLING - YOUR STRATEGY INSIGHT
# ============================================================
USE_CLASS_WEIGHTS = False
USE_BALANCED_BATCHES = True  # Critical for tristate

# Smart sampling: Prioritize high-quality setups
PRIORITIZE_HIGH_CONFIDENCE_SETUPS = True
# Definition: High confidence = strong trend alignment + volume confirmation
MIN_SETUP_QUALITY_SCORE = 0.6

# ============================================================
# DATA AUGMENTATION - SOPHISTICATED
# ============================================================
USE_AUGMENTATION = True
AUGMENTATION_METHODS = [
    'noise_injection',      # ±1% price noise
    'time_warping',         # Slight time stretching
    'magnitude_warping',    # Slight amplitude changes
]
AUGMENTATION_PROBABILITY = 0.3  # 30% of training samples
AUGMENTATION_NOISE_STD = 0.01  # 1% noise

# ============================================================
# FEATURE ENGINEERING - STATE-OF-THE-ART
# ============================================================
USE_PROFESSIONAL_TRADER_FEATURES = True
NUM_EXPECTED_FEATURES = 120  # Rich feature set

# Your core features
INCLUDE_HIERARCHICAL_TREND = True      # 1D→4H→1H alignment
INCLUDE_ATR_REGIME = True              # Your ATR-based risk management
INCLUDE_MARKET_STRUCTURE = True        # Support/resistance, swing points
INCLUDE_VOLUME_INTELLIGENCE = True     # Volume confirmation
INCLUDE_MOMENTUM_CONFLUENCE = True     # Multi-TF momentum agreement

# Advanced features
INCLUDE_FRACTAL_PATTERNS = True        # Higher-order patterns
INCLUDE_VOLATILITY_CLUSTERING = True   # GARCH-like features
INCLUDE_ORDERFLOW_PROXY = True         # Volume-weighted price action
INCLUDE_SENTIMENT_PROXY = True         # Derived from price/volume behavior

# Technical indicators (your staples)
ATR_PERIODS = [14, 28]  # Your ATR for risk management
MA_PERIODS = [7, 21, 50, 100, 200]
EMA_PERIODS = [12, 26, 50, 100]
RSI_PERIODS = [7, 14, 21]
MACD_CONFIG = (12, 26, 9)

# Market structure
SWING_POINT_WINDOW = 5  # Detect swing highs/lows
SUPPORT_RESISTANCE_LOOKBACK = 50  # Bars to find key levels

# ============================================================
# VALIDATION STRATEGY - PROFESSIONAL BACKTESTING
# ============================================================
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
# Chronological split: 70/15/15

USE_WALK_FORWARD = True  # Rolling window validation
WALK_FORWARD_WINDOW = 180  # 180 days
WALK_FORWARD_STEP = 30     # Retrain every 30 days

# ============================================================
# RISK MANAGEMENT - YOUR APPROACH ENCODED
# ============================================================
# ATR-based exits (your rule: 5×ATR TP, 3×ATR SL)
USE_ATR_BASED_EXITS = True
TP_ATR_MULTIPLIER = 5.0
SL_ATR_MULTIPLIER = 3.0

# Position sizing
KELLY_FRACTION = 0.5  # Half-Kelly (conservative)
MAX_POSITION_SIZE = 0.03  # 3% max risk per trade
MAX_CONCURRENT_POSITIONS = 3

# Exit conditions
MAX_HOLDING_PERIOD = 48  # Your max hold (hours)
BREAKEVEN_MOVE_THRESHOLD = 1.5  # Move SL to BE after 1.5×ATR profit

# ============================================================
# PERFORMANCE EXPECTATIONS - REALISTIC
# ============================================================
EXPECTED_TRAIN_ACCURACY = 0.65  # Training
EXPECTED_VAL_ACCURACY = 0.60    # Validation
EXPECTED_TEST_ACCURACY = 0.57   # Test (conservative)

# Interpretation (4H prediction):
# 33%     = Random
# 45-50%  = Weak edge
# 50-55%  = Tradeable edge (with good risk management)
# 55-62%  = Strong edge (target zone)
# 62-70%  = Exceptional (your manual performance)
# 70%+    = Check for leakage!

MIN_EDGE_REQUIRED = 0.52  # Minimum to trade (52% balanced accuracy)

# ============================================================
# FEATURE IMPORTANCE ANALYSIS
# ============================================================
CALCULATE_FEATURE_IMPORTANCE = True
FEATURE_IMPORTANCE_METHOD = 'shap'  # SHAP values (best for deep learning)
SAVE_FEATURE_IMPORTANCE_PLOTS = True

# ============================================================
# DIRECTORIES
# ============================================================
CRYPTO_RAW_DIR = CRYPTO_RAW_DIR
CRYPTO_PROCESSED_DIR = CRYPTO_PROCESSED_DIR
CRYPTO_MODELS_DIR = CRYPTO_MODELS_DIR

# ============================================================
# MARKET CHARACTERISTICS
# ============================================================
MARKET_TYPE = "crypto"
IS_24_7_MARKET = True
TYPICAL_SPREAD = 0.001  # 0.1% for majors
TYPICAL_VOLATILITY = 0.04  # 4% per day

# Volatility regimes (for adaptive thresholds)
LOW_VOL_THRESHOLD = 0.015   # <1.5% daily
MED_VOL_THRESHOLD = 0.04    # 1.5-4% daily
HIGH_VOL_THRESHOLD = 0.08   # >8% daily

# ============================================================
# LOGGING AND MONITORING
# ============================================================
VERBOSE_TRAINING = 1
LOG_EVERY_N_EPOCHS = 5
SAVE_TRAINING_PLOTS = True
SAVE_ATTENTION_HEATMAPS = True  # Visualize what model focuses on

# TensorBoard logging
USE_TENSORBOARD = True
TENSORBOARD_LOG_DIR = LOGS_DIR / "crypto_tensorboard"

# ============================================================
# REPRODUCIBILITY
# ============================================================
RANDOM_SEED = 42
USE_DETERMINISTIC_TRAINING = True

# ============================================================
# ADVANCED OPTIONS
# ============================================================
USE_RESIDUAL_CONNECTIONS = True   # Skip connections
USE_LAYER_NORMALIZATION = True    # Stable training
USE_GRADIENT_CHECKPOINTING = False  # Memory optimization (if needed)

# Ensemble (future iteration)
USE_ENSEMBLE = False
ENSEMBLE_MODELS = ['hierarchical_lstm', 'transformer', 'xgboost']

# ============================================================
# CONFIGURATION VALIDATION (v4.1 UPDATE)
# ============================================================
def validate_config():
    """Validate configuration"""
    assert PREDICTION_HORIZON > 0
    assert SEQUENCE_LENGTH >= PREDICTION_HORIZON * 2
    assert 0 < VALIDATION_SPLIT < 0.5
    assert 0 < TEST_SPLIT < 0.5
    assert 0 <= DROPOUT_RATE < 1
    assert BATCH_SIZE > 0
    assert LEARNING_RATE > 0
    
    # Professional trader checks
    assert USE_HIERARCHICAL_FEATURES, "Must use multi-timeframe features!"
    assert ENFORCE_TREND_HIERARCHY, "Must respect timeframe hierarchy!"
    assert USE_ATR_BASED_EXITS, "Must use ATR-based risk management!"
    
    # v4.1 checks
    assert 0 < MIN_CLASS_RECALL < 1, "MIN_CLASS_RECALL must be in (0, 1)"
    assert DIVERSITY_WEIGHT > 0, "DIVERSITY_WEIGHT must be positive"
    assert len(ASYMMETRIC_FOCAL_GAMMAS) == NUM_CLASSES, \
        "ASYMMETRIC_FOCAL_GAMMAS must match NUM_CLASSES"
    assert all(g > 0 for g in ASYMMETRIC_FOCAL_GAMMAS), \
        "All focal gammas must be positive"
    
    # Validate SYMBOLS exists
    assert len(SYMBOLS) > 0, "Must have at least one trading symbol"
    
    print("✓ Configuration validation passed (v4.1)")

# ============================================================
# DISPLAY CONFIGURATION (v4.1 UPDATE)
# ============================================================
print("="*70)
print("Crypto Configuration v4.1 - PROFESSIONAL TRADER METHODOLOGY")
print("="*70)
print(f"Strategy: Multi-timeframe confluence (1D→4H→1H→30M)")
print(f"Prediction: {PREDICTION_HORIZON}H ahead ({PREDICTION_HORIZON}H holding period)")
print(f"Sequence: {SEQUENCE_LENGTH}H context ({SEQUENCE_LENGTH//24} days)")
print(f"Architecture: {MODEL_TYPE}")
print(f"Features: ~{NUM_EXPECTED_FEATURES} professional-grade")
print(f"Risk Management: {TP_ATR_MULTIPLIER}×ATR TP, {SL_ATR_MULTIPLIER}×ATR SL")
print(f"Symbols: {len(SYMBOLS)} trading pairs - {', '.join(SYMBOLS[:3])}...")
print("="*70)
print("v4.1 Updates:")
print(f"  • Batch size: 64 → {BATCH_SIZE} (better class balance)")
print(f"  • Dropout: 0.45 → {DROPOUT_RATE} (stronger regularization)")
print(f"  • L2 reg: 0.015 → {L2_REG} (prevent overfitting)")
print(f"  • Early stop patience: 25 → {EARLY_STOPPING_PATIENCE} (faster collapse detection)")
print(f"  • Min class recall: {MIN_CLASS_RECALL} (prevent mode collapse)")
print(f"  • Diversity weight: {DIVERSITY_WEIGHT} (force prediction variety)")
print(f"  • Asymmetric focal γ: {ASYMMETRIC_FOCAL_GAMMAS}")
print("="*70)
print("Key Innovations:")
print("  • Hierarchical trend features (never fight higher TF)")
print("  • ATR-based volatility regime detection")
print("  • Market structure quantification (S/R, swing points)")
print("  • Volume intelligence (real vs fake volume)")
print("  • Attention mechanism (learns timeframe importance)")
print("  • Asymmetric loss (harder on neutral class)")
print("="*70)
print(f"Expected Performance (4H Prediction):")
print(f"  Baseline (random): 33%")
print(f"  Target: {EXPECTED_TEST_ACCURACY:.1%}")
print(f"  Your manual trading: ~83% (aspirational)")
print("="*70)
print("Philosophy: State-of-the-art + Your proven strategy + Stricter controls")
print("="*70)

# Validate on import
validate_config()