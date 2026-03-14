"""
Forex Configuration v2.0 - PRODUCTION READY
Optimized for 4H prediction with conservative, proven architecture

PHILOSOPHY:
- Start simple, add complexity only when justified
- Conservative hyperparameters (proven to work)
- Focus on data quality over model complexity
- Every setting has a rationale

EXPECTED PERFORMANCE (4H Prediction):
- Random baseline: 50%
- Random Forest baseline: 55-60%
- Neural Network target: 58-62%
- Exceptional: 65%+
"""

from pathlib import Path
from config.config_common import *

# ============================================================
# TRADING PAIRS - Production Set
# ============================================================
TRADING_PAIRS = [
    "GBPJPY",   # High volatility, good for ML
    "EURUSD",   # Most liquid, stable patterns
    "USDJPY",   # Correlated with risk sentiment
    "GBPUSD",   # Cable - good momentum
    "AUDUSD",   # Commodity currency
    "USDCAD",   # Oil correlation
    "USDCHF",   # Safe haven
    "EURAUD",   # Cross pair dynamics
    "NZDUSD",   # Risk-on currency
]

# ============================================================
# PREDICTION CONFIGURATION
# ============================================================
PREDICTION_HORIZON = 4  # Hours (optimized for 4H timeframe alignment)
# RATIONALE:
# - Aligns with 4H candle features
# - Diagnostic showed 24H had no predictive signal
# - 4H is actionable for swing trading
# - Provides good balance of predictability and utility

TARGET_TYPE = 'classification'  # Binary: Up/Down
NUM_CLASSES = 2
CLASSIFICATION_THRESHOLDS = [0.0]  # Simple directional prediction

# ============================================================
# SEQUENCE CONFIGURATION
# ============================================================
SEQUENCE_LENGTH = 60  # Timesteps (60 hours = 2.5 days of context)
# RATIONALE:
# - Captures intraday + swing patterns
# - Enough history without overfitting
# - 60h includes multiple 4H cycles

SEQUENCE_STRIDE = 2  # 50% overlap between sequences
# RATIONALE:
# - More training samples without excessive overlap
# - Balance between data efficiency and independence

# ============================================================
# MODEL ARCHITECTURE - Conservative LSTM
# ============================================================
MODEL_TYPE = 'lstm'
LSTM_UNITS = [128, 64]  # Two-layer architecture
# RATIONALE:
# - 128 units in first layer: enough capacity for 40 features
# - 64 units in second layer: dimensionality reduction
# - Two layers: captures hierarchical patterns
# - Conservative vs overly complex architectures

DROPOUT_RATE = 0.3  # Moderate regularization
# RATIONALE:
# - 0.3 is standard for financial time series
# - Prevents overfitting without hampering learning

L1_REG = 0.0  # No L1 (not needed with dropout)
L2_REG = 0.001  # Light L2 regularization
# RATIONALE:
# - Light L2 keeps weights reasonable
# - Too heavy regularization can prevent learning

BIDIRECTIONAL_LSTM = False  # Unidirectional (no future information!)
# RATIONALE:
# - Bidirectional would use future data (LEAKAGE!)
# - Unidirectional is correct for time series prediction

# ============================================================
# TRAINING CONFIGURATION
# ============================================================
EPOCHS = 200
BATCH_SIZE = 32  # Standard batch size for time series
LEARNING_RATE = 0.001  # Adam default (proven to work)
# RATIONALE:
# - 0.001 is battle-tested starting point
# - Will be reduced by scheduler if plateaus

OPTIMIZER = 'adam'  # Adaptive learning rate
# RATIONALE:
# - Adam is industry standard for deep learning
# - Handles sparse gradients well
# - Works out of the box for most problems

LOSS_FUNCTION = 'binary_crossentropy'  # Standard for binary classification
# RATIONALE:
# - Proven, well-understood loss function
# - No need for fancy alternatives (focal loss, etc.) yet

# ============================================================
# EARLY STOPPING & LEARNING RATE SCHEDULING
# ============================================================
USE_EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 30  # Stop if no improvement for 30 epochs
EARLY_STOPPING_MIN_DELTA = 0.001  # Minimum improvement threshold
# RATIONALE:
# - Prevents wasting compute on plateau
# - 30 epochs gives enough time to escape local minima

USE_REDUCE_LR_ON_PLATEAU = True
REDUCE_LR_PATIENCE = 10  # Reduce LR if no improvement for 10 epochs
REDUCE_LR_FACTOR = 0.5  # Halve the learning rate
MIN_LEARNING_RATE = 1e-6  # Don't go below this
# RATIONALE:
# - Adaptive LR helps escape plateaus
# - 0.5 factor is conservative (not too aggressive)

GRADIENT_CLIP_NORM = 1.0  # Clip gradients to prevent explosion
# RATIONALE:
# - Essential for RNN stability
# - 1.0 is standard value

# ============================================================
# DATA NORMALIZATION
# ============================================================
NORMALIZE_METHOD = "robust"  # RobustScaler (resistant to outliers)
USE_REGIME_AWARE_NORMALIZATION = False  # Keep it simple
# RATIONALE:
# - RobustScaler handles outliers better than StandardScaler
# - Forex has frequent outliers (news events, spikes)
# - Simple and proven

# ============================================================
# CLASS IMBALANCE HANDLING
# ============================================================
USE_CLASS_WEIGHTS = False  # Start without, add if needed
USE_FOCAL_LOSS = False  # Start simple
USE_BALANCED_BATCHES = False
# RATIONALE:
# - Financial data is often naturally balanced
# - Add complexity only if diagnostics show imbalance issue
# - Simpler = easier to debug

# ============================================================
# VALIDATION STRATEGY
# ============================================================
VALIDATION_SPLIT = 0.15  # 15% for validation
TEST_SPLIT = 0.15  # 15% for test
# RATIONALE:
# - 70/15/15 split is standard
# - Enough data for reliable validation/test metrics

USE_WALK_FORWARD = False  # Simple time-based split for now
# RATIONALE:
# - Walk-forward is gold standard but complex
# - Start simple, add complexity if justified

# ============================================================
# PERFORMANCE EXPECTATIONS - REALISTIC TARGETS
# ============================================================
# These are REALISTIC expectations for 4H forex prediction
EXPECTED_TRAIN_ACCURACY = 0.62  # Training will be better (expected overfitting)
EXPECTED_VAL_ACCURACY = 0.58  # Validation (more realistic)
EXPECTED_TEST_ACCURACY = 0.57  # Test (true performance)

# Interpretation guide:
# 50%     = Random (coin flip)
# 52-55%  = Weak signal (barely better than random)
# 55-58%  = Good (profitable with proper risk management)
# 58-62%  = Excellent (strong edge)
# 62-65%  = Exceptional (rare for financial markets)
# 65%+    = Suspicious (check for leakage!)

# ============================================================
# FEATURE ENGINEERING
# ============================================================
USE_CONSERVATIVE_FEATURES = True  # v3.0 conservative feature set
NUM_EXPECTED_FEATURES = 40  # ~40 carefully selected features
# RATIONALE:
# - Quality over quantity
# - Fewer features = less overfitting
# - All features must be explainable

# ============================================================
# DIRECTORIES
# ============================================================
FOREX_RAW_DIR = FOREX_RAW_DIR
FOREX_PROCESSED_DIR = FOREX_PROCESSED_DIR
FOREX_MODELS_DIR = FOREX_MODELS_DIR

# ============================================================
# MARKET CHARACTERISTICS
# ============================================================
MARKET_TYPE = "forex"
IS_24_7_MARKET = False  # Forex has weekend gaps
TYPICAL_SPREAD = 0.0001  # 1 pip for majors
TYPICAL_VOLATILITY = 0.01  # 1% per 4H candle

# ============================================================
# RISK MANAGEMENT (for future trading system)
# ============================================================
MIN_EDGE_REQUIRED = 0.55  # Minimum accuracy to trade
POSITION_SIZE_BASE = 0.02  # 2% risk per trade
MAX_POSITIONS = 3  # Max concurrent positions

# ============================================================
# LOGGING AND MONITORING
# ============================================================
VERBOSE_TRAINING = 1  # Standard Keras verbosity
LOG_EVERY_N_EPOCHS = 5
SAVE_BEST_MODEL_ONLY = True  # Save only when validation improves

# ============================================================
# REPRODUCIBILITY
# ============================================================
RANDOM_SEED = 42
USE_DETERMINISTIC_TRAINING = True  # Reproducible results
# RATIONALE:
# - Essential for debugging
# - Allows comparing runs fairly

# ============================================================
# ADVANCED OPTIONS (EXPERIMENTAL - Use with caution)
# ============================================================
USE_ATTENTION_MECHANISM = False  # Add attention layer
USE_BATCH_NORMALIZATION = False  # Normalize between layers
USE_LAYER_NORMALIZATION = False  # Alternative to batch norm
USE_RESIDUAL_CONNECTIONS = False  # Skip connections
# RATIONALE:
# - Start simple, add complexity only if justified by experiments
# - These can help but also add debugging difficulty

# ============================================================
# CONFIGURATION VALIDATION
# ============================================================
def validate_config():
    """Validate configuration makes sense"""
    assert PREDICTION_HORIZON > 0, "Prediction horizon must be positive"
    assert SEQUENCE_LENGTH > PREDICTION_HORIZON, "Sequence must be longer than horizon"
    assert 0 < VALIDATION_SPLIT < 0.5, "Validation split must be between 0 and 0.5"
    assert 0 < TEST_SPLIT < 0.5, "Test split must be between 0 and 0.5"
    assert DROPOUT_RATE >= 0 and DROPOUT_RATE < 1, "Dropout must be [0, 1)"
    assert BATCH_SIZE > 0, "Batch size must be positive"
    assert LEARNING_RATE > 0, "Learning rate must be positive"
    print("✓ Configuration validation passed")

# ============================================================
# DISPLAY CONFIGURATION
# ============================================================
print("="*70)
print("Forex Configuration v2.0 - PRODUCTION READY")
print("="*70)
print(f"Prediction: {PREDICTION_HORIZON}H ahead (4H candle prediction)")
print(f"Sequence: {SEQUENCE_LENGTH} timesteps ({SEQUENCE_LENGTH}H = {SEQUENCE_LENGTH/24:.1f} days)")
print(f"Architecture: {MODEL_TYPE.upper()} {LSTM_UNITS}")
print(f"Regularization: Dropout={DROPOUT_RATE}, L2={L2_REG}")
print(f"Training: {EPOCHS} epochs max, LR={LEARNING_RATE}, Batch={BATCH_SIZE}")
print(f"Features: ~{NUM_EXPECTED_FEATURES} conservative features")
print("="*70)
print("Expected Performance (4H Prediction):")
print(f"  Random baseline:    50%")
print(f"  Target test accuracy: {EXPECTED_TEST_ACCURACY:.1%}")
print(f"  Excellent:          58-62%")
print(f"  Exceptional:        65%+")
print("="*70)
print("Philosophy: Simple, conservative, proven to work")
print("="*70)

# Validate on import
validate_config()