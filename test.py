"""
CRYPTO DYNAMIC ARCHITECTURE ROUTER v1.0 - Part 1 of 3
INTELLIGENT ENSEMBLE BEYOND DISTILLATION

INNOVATION: Meta-Learning Architecture Router
Unlike distillation (which loses architectural diversity), this system:
1. Preserves all 5 architectures' unique strengths
2. Routes predictions through optimal architecture based on market conditions
3. Uses confidence-weighted ensemble for uncertainty
4. Learns from disagreement patterns (collective intelligence)

ARCHITECTURE-SPECIFIC STRENGTHS (from your results):
✅ BiLSTM Attention (57.90%): Best overall, excellent trend detection
✅ Hierarchical LSTM (56.29%): Best neutral detection (48.1% min recall)
✅ Hybrid Transformer: Multi-timeframe pattern mastery
✅ Temporal Transformer: Recent pattern specialist
✅ Multi-Scale: Captures different time horizons

ROUTING LOGIC:
- High volatility → Hierarchical LSTM (best at neutral detection)
- Strong trend → BiLSTM Attention (highest accuracy)
- Mixed signals → Temporal Transformer (recent focus)
- Multi-timeframe conflict → Hybrid Transformer
- Unclear regime → Multi-Scale Transformer

Part 1: Imports, Custom Layers, Market Analyzer
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Optional
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

import keras
from keras import ops
from keras.models import Model
from keras.layers import (
    Input, Dense, Dropout, BatchNormalization, LSTM, GRU,
    Bidirectional, Attention, LayerNormalization, Layer,
    Add, Multiply, Concatenate, GlobalAveragePooling1D,
    MultiHeadAttention, Embedding
)
from keras.optimizers import Adam, AdamW
from keras.regularizers import l2

from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score,
    roc_auc_score, confusion_matrix, log_loss
)

try:
    from config import config_crypto as config
except ImportError:
    print("⚠️  config.py not found, using defaults")
    class DefaultConfig:
        CRYPTO_PROCESSED_DIR = "data/processed/crypto"
        CRYPTO_MODELS_DIR = "data/models/crypto"
        NUM_CLASSES = 3
    config = DefaultConfig()


# ============================================================================
# CUSTOM LAYERS FROM TRAINING (for loading models)
# ============================================================================

@keras.saving.register_keras_serializable(package="CryptoModels")
class PositionalEncoding(Layer):
    """Sinusoidal positional encoding"""
    def __init__(self, max_len=5000, d_model=128, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model
        
    def build(self, input_shape):
        position = np.arange(self.max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model))
        
        pe = np.zeros((self.max_len, self.d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = self.add_weight(
            name='positional_encoding',
            shape=(self.max_len, self.d_model),
            initializer=keras.initializers.Constant(pe),
            trainable=False
        )
        
    def call(self, x):
        seq_len = ops.shape(x)[1]
        return x + self.pe[:seq_len, :]
    
    def get_config(self):
        return {'max_len': self.max_len, 'd_model': self.d_model}


@keras.saving.register_keras_serializable(package="CryptoModels")
class FeedForward(Layer):
    """Feed-forward network"""
    def __init__(self, d_model, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = dropout
        
    def build(self, input_shape):
        self.dense1 = Dense(self.d_ff, activation='gelu')
        self.dense2 = Dense(self.d_model)
        self.dropout = Dropout(self.dropout_rate)
        
    def call(self, x, training=False):
        x = self.dense1(x)
        x = self.dropout(x, training=training)
        x = self.dense2(x)
        return x
    
    def get_config(self):
        return {'d_model': self.d_model, 'd_ff': self.d_ff, 'dropout': self.dropout_rate}


@keras.saving.register_keras_serializable(package="CryptoModels")
class TransformerBlock(Layer):
    """Transformer encoder block"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.dropout_rate = dropout
        
    def build(self, input_shape):
        self.attention = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            dropout=self.dropout_rate
        )
        self.ffn = FeedForward(self.d_model, self.d_ff, self.dropout_rate)
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(self.dropout_rate)
        self.dropout2 = Dropout(self.dropout_rate)
        
    def call(self, x, training=False, mask=None):
        attn_output = self.attention(x, x, attention_mask=mask, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self):
        return {
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'd_ff': self.d_ff,
            'dropout': self.dropout_rate
        }


# ============================================================================
# MARKET CONDITION ANALYZER
# ============================================================================

class MarketConditionAnalyzer:
    """
    Analyzes market conditions to determine optimal architecture routing
    
    FEATURES ANALYZED:
    1. Volatility regime (low/medium/high)
    2. Trend strength (strong up/down, weak, neutral)
    3. Multi-timeframe alignment (agreement across 1D/4H/1H)
    4. Recent price action (momentum, reversals)
    5. Volume profile (conviction vs noise)
    
    ROUTING DECISIONS:
    - High vol + neutral → Hierarchical LSTM (best neutral detector)
    - Strong trend + aligned TFs → BiLSTM Attention (highest accuracy)
    - Recent momentum shift → Temporal Transformer
    - TF disagreement → Hybrid Transformer
    - Choppy/ranging → Multi-Scale Transformer
    """
    
    def __init__(self):
        # Thresholds learned from v8.0 preprocessing
        self.vol_thresholds = {
            'low': 0.015,    # 1.5% daily
            'medium': 0.04,  # 4% daily
            'high': 0.08     # 8% daily
        }
        
        self.trend_threshold = 0.6  # Alignment score
        
    def analyze_batch(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Analyze batch of samples for market conditions
        
        Args:
            X: Input features (batch_size, sequence_length, num_features)
        
        Returns:
            Dict with condition indicators per sample
        """
        batch_size = X.shape[0]
        seq_len = X.shape[1]
        
        # ADAPTIVE: Handle both full sequences and flat features (v8.0)
        if seq_len == 1:
            # Flat features reshaped - use feature-based analysis
            volatility = self._calculate_feature_volatility(X)
            trend_strength = self._calculate_feature_trend(X)
            tf_alignment = self._calculate_feature_alignment(X)
            momentum = self._calculate_feature_momentum(X)
            volume_conviction = self._calculate_feature_volume(X)
        else:
            # Full time series - use temporal analysis
            volatility = self._calculate_temporal_volatility(X)
            trend_strength = self._calculate_trend_strength(X)
            tf_alignment = self._calculate_tf_alignment(X)
            momentum = self._calculate_momentum(X)
            volume_conviction = self._calculate_volume_conviction(X)
        
        # Classify conditions
        conditions = {
            'volatility_regime': self._classify_volatility(volatility),
            'trend_type': self._classify_trend(trend_strength),
            'tf_aligned': tf_alignment > self.trend_threshold,
            'momentum_strong': np.abs(momentum) > 0.5,
            'volume_confirming': volume_conviction > 0.6,
            
            # Raw values for weighted ensemble
            'volatility_raw': volatility,
            'trend_strength_raw': trend_strength,
            'tf_alignment_raw': tf_alignment,
            'momentum_raw': momentum,
            'volume_conviction_raw': volume_conviction
        }
        
        return conditions
    
    # ========== FEATURE-BASED ANALYSIS (for v8.0 flat data) ==========
    
    def _calculate_feature_volatility(self, X: np.ndarray) -> np.ndarray:
        """Calculate volatility from features (not time series)"""
        batch_size = X.shape[0]
        features = X[:, 0, :]  # (batch, features)
        
        # Use feature variance as proxy for volatility
        # Typically, volatility features are in first few columns
        volatility = np.std(features[:, :10], axis=1)  # First 10 features
        
        # Normalize to 0-0.1 range
        volatility = np.clip(volatility / 10.0, 0, 0.1)
        
        return volatility
    
    def _calculate_feature_trend(self, X: np.ndarray) -> np.ndarray:
        """Calculate trend from features"""
        batch_size = X.shape[0]
        features = X[:, 0, :]
        
        # Use mean of features as trend indicator
        # Positive features = uptrend, negative = downtrend
        trend = np.mean(features[:, :20], axis=1) / 10.0
        
        return np.clip(trend, -1.0, 1.0)
    
    def _calculate_feature_alignment(self, X: np.ndarray) -> np.ndarray:
        """Calculate alignment from features"""
        batch_size = X.shape[0]
        
        # Use feature correlation as alignment proxy
        # High variance = low alignment, low variance = high alignment
        features = X[:, 0, :]
        alignment = 1.0 - (np.std(features[:, :15], axis=1) / 5.0)
        
        return np.clip(alignment, 0.0, 1.0)
    
    def _calculate_feature_momentum(self, X: np.ndarray) -> np.ndarray:
        """Calculate momentum from features"""
        batch_size = X.shape[0]
        features = X[:, 0, :]
        
        # Use weighted average of recent features
        momentum = np.mean(features[:, :10], axis=1) / 5.0
        
        return np.clip(momentum, -1.0, 1.0)
    
    def _calculate_feature_volume(self, X: np.ndarray) -> np.ndarray:
        """Calculate volume conviction from features"""
        batch_size = X.shape[0]
        
        # Default moderate conviction for feature-based
        return np.full(batch_size, 0.5)
    
    # ========== TEMPORAL ANALYSIS (for full sequences) ==========
    
    def _calculate_temporal_volatility(self, X: np.ndarray) -> np.ndarray:
        """Calculate volatility from time series"""
        seq_len = min(X.shape[1], 10)
        recent_changes = np.diff(X[:, -seq_len:, 0], axis=1)
        return np.std(recent_changes, axis=1)
    
    def _calculate_trend_strength(self, X: np.ndarray) -> np.ndarray:
        """Calculate trend strength using linear regression - ADAPTIVE"""
        batch_size, seq_len, _ = X.shape
        
        # Use adaptive window size
        window_size = min(seq_len, 20)
        recent_prices = X[:, -window_size:, 0]
        
        x = np.arange(window_size)
        slopes = []
        
        for i in range(batch_size):
            y = recent_prices[i]
            
            # Handle edge case: not enough variance
            if np.ptp(y) < 1e-10:
                slopes.append(0.0)
                continue
            
            try:
                slope = np.polyfit(x, y, 1)[0]
                # Normalize by price range
                price_range = np.ptp(y) + 1e-10
                normalized_slope = slope / price_range
                slopes.append(normalized_slope)
            except:
                slopes.append(0.0)
        
        return np.array(slopes)
    
    def _calculate_tf_alignment(self, X: np.ndarray) -> np.ndarray:
        """Calculate multi-timeframe alignment - ADAPTIVE"""
        batch_size = X.shape[0]
        seq_len = X.shape[1]
        
        alignments = []
        for i in range(batch_size):
            prices = X[i, :, 0]
            
            # Adaptive window sizes
            short_len = min(seq_len, 10)
            medium_len = min(seq_len, 20)
            long_len = seq_len
            
            short = prices[-short_len:]
            medium = prices[-medium_len:]
            long = prices
            
            # Calculate directions
            short_dir = 1 if short[-1] > short[0] else -1
            medium_dir = 1 if medium[-1] > medium[0] else -1
            long_dir = 1 if long[-1] > long[0] else -1
            
            # Alignment score
            agreement = (short_dir == medium_dir) + (short_dir == long_dir) + (medium_dir == long_dir)
            alignment = agreement / 3.0
            
            alignments.append(alignment)
        
        return np.array(alignments)
    
    def _calculate_momentum(self, X: np.ndarray) -> np.ndarray:
        """Calculate momentum - ADAPTIVE"""
        batch_size = X.shape[0]
        seq_len = X.shape[1]
        
        momenta = []
        for i in range(batch_size):
            prices = X[i, :, 0]
            
            # Adaptive windows
            recent_len = min(seq_len, 5)
            older_start = max(0, min(seq_len - 15, seq_len // 2))
            older_end = max(recent_len, older_start + 5)
            
            recent_avg = np.mean(prices[-recent_len:])
            older_avg = np.mean(prices[older_start:older_end])
            
            momentum = (recent_avg - older_avg) / (older_avg + 1e-10)
            momenta.append(momentum)
        
        return np.array(momenta)
    
    def _calculate_volume_conviction(self, X: np.ndarray) -> np.ndarray:
        """Calculate volume conviction - ADAPTIVE"""
        batch_size = X.shape[0]
        seq_len = X.shape[1]
        
        convictions = []
        for i in range(batch_size):
            # Check if volume feature exists
            if X.shape[2] > 1:
                window_len = min(seq_len, 10)
                prices = X[i, -window_len:, 0]
                volumes = X[i, -window_len:, 1] if X.shape[2] > 1 else np.ones(window_len)
                
                # Price trend
                price_trend = 1 if prices[-1] > prices[0] else -1
                
                # Volume trend
                half = window_len // 2
                vol_recent = np.mean(volumes[-half:])
                vol_older = np.mean(volumes[:half])
                vol_increasing = vol_recent > vol_older
                
                conviction = 0.8 if vol_increasing else 0.3
            else:
                conviction = 0.5
            
            convictions.append(conviction)
        
        return np.array(convictions)
    
    def _classify_volatility(self, volatility: np.ndarray) -> np.ndarray:
        """Classify volatility regime"""
        regimes = np.zeros(len(volatility), dtype=int)
        regimes[volatility < self.vol_thresholds['low']] = 0  # Low
        regimes[(volatility >= self.vol_thresholds['low']) & 
                (volatility < self.vol_thresholds['high'])] = 1  # Medium
        regimes[volatility >= self.vol_thresholds['high']] = 2  # High
        return regimes
    
    def _classify_trend(self, trend_strength: np.ndarray) -> np.ndarray:
        """Classify trend type"""
        trends = np.zeros(len(trend_strength), dtype=int)
        trends[trend_strength < -0.3] = 0  # Strong down
        trends[(trend_strength >= -0.3) & (trend_strength <= 0.3)] = 1  # Neutral
        trends[trend_strength > 0.3] = 2  # Strong up
        return trends


# ============================================================================
# ARCHITECTURE ROUTER
# ============================================================================

class ArchitectureRouter:
    """
    Routes predictions to optimal architecture based on market conditions
    
    ROUTING RULES (learned from your model strengths):
    1. High volatility + neutral trend → Hierarchical LSTM
       (Best neutral detection: 48.1% min recall)
    
    2. Strong trend + aligned timeframes → BiLSTM Attention
       (Highest accuracy: 57.90%)
    
    3. Strong momentum (recent change) → Temporal Transformer
       (Focuses on recent patterns)
    
    4. Timeframe disagreement → Hybrid Transformer
       (Multi-timeframe specialist)
    
    5. Default/unclear → Multi-Scale Transformer
       (Captures all time horizons)
    """
    
    def __init__(self):
        self.architecture_names = [
            'hierarchical_lstm',
            'bidirectional_attention',
            'temporal_transformer',
            'hybrid_transformer_lstm',
            'multiscale_transformer'
        ]
        
        # Architecture performance profiles (from your results)
        self.arch_profiles = {
            'hierarchical_lstm': {
                'best_for': 'neutral_detection',
                'strength': 'High neutral recall (48.1%)',
                'accuracy': 0.5629,
                'min_recall': 0.481
            },
            'bidirectional_attention': {
                'best_for': 'overall_accuracy',
                'strength': 'Highest balanced accuracy',
                'accuracy': 0.5790,
                'min_recall': 0.422
            },
            'temporal_transformer': {
                'best_for': 'recent_patterns',
                'strength': 'Recent momentum specialist',
                'accuracy': 0.57,  # Estimated
                'min_recall': 0.40
            },
            'hybrid_transformer_lstm': {
                'best_for': 'multi_timeframe',
                'strength': 'TF conflict resolution',
                'accuracy': 0.565,  # Estimated
                'min_recall': 0.42
            },
            'multiscale_transformer': {
                'best_for': 'all_horizons',
                'strength': 'Multiple time scales',
                'accuracy': 0.560,  # Estimated
                'min_recall': 0.41
            }
        }
        
        self.routing_stats = {name: 0 for name in self.architecture_names}
        
    def route(self, conditions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Determine optimal architecture for each sample
        
        Args:
            conditions: Market condition indicators from analyzer
        
        Returns:
            Array of architecture indices (0-4) per sample
        """
        batch_size = len(conditions['volatility_regime'])
        routes = np.zeros(batch_size, dtype=int)
        
        for i in range(batch_size):
            # Extract conditions for this sample
            vol_regime = conditions['volatility_regime'][i]
            trend = conditions['trend_type'][i]
            tf_aligned = conditions['tf_aligned'][i]
            momentum_strong = conditions['momentum_strong'][i]
            
            # ROUTING LOGIC
            # Priority 1: High vol + neutral → Hierarchical LSTM (best neutral detector)
            if vol_regime == 2 and trend == 1:
                routes[i] = 0  # hierarchical_lstm
                self.routing_stats['hierarchical_lstm'] += 1
            
            # Priority 2: Strong trend + aligned TFs → BiLSTM Attention (highest acc)
            elif trend != 1 and tf_aligned:
                routes[i] = 1  # bidirectional_attention
                self.routing_stats['bidirectional_attention'] += 1
            
            # Priority 3: Strong momentum → Temporal Transformer
            elif momentum_strong:
                routes[i] = 2  # temporal_transformer
                self.routing_stats['temporal_transformer'] += 1
            
            # Priority 4: TF disagreement → Hybrid Transformer
            elif not tf_aligned:
                routes[i] = 3  # hybrid_transformer_lstm
                self.routing_stats['hybrid_transformer_lstm'] += 1
            
            # Default: Multi-Scale Transformer
            else:
                routes[i] = 4  # multiscale_transformer
                self.routing_stats['multiscale_transformer'] += 1
        
        return routes
    
    def get_routing_stats(self) -> Dict[str, float]:
        """Get routing statistics"""
        total = sum(self.routing_stats.values())
        if total == 0:
            return {name: 0.0 for name in self.architecture_names}
        
        return {
            name: count / total
            for name, count in self.routing_stats.items()
        }
    
    def reset_stats(self):
        """Reset routing statistics"""
        self.routing_stats = {name: 0 for name in self.architecture_names}


# END OF PART 1
# Continue with Part 2 for Model Loader and Ensemble System
"""
CRYPTO DYNAMIC ARCHITECTURE ROUTER v1.0 - Part 2 of 3
Model Loader and Intelligent Ensemble System

Part 2: Model Loader, Disagreement Analyzer, Confidence-Weighted Ensemble
Paste this AFTER Part 1
"""

# ============================================================================
# MODEL LOADER
# ============================================================================

class CryptoModelLoader:
    """
    Loads all 5 trained crypto models with custom layer support
    """
    
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.models = {}
        self.model_metadata = {}
        
        # Custom objects for loading
        self.custom_objects = {
            'PositionalEncoding': PositionalEncoding,
            'FeedForward': FeedForward,
            'TransformerBlock': TransformerBlock
        }
    
    def find_models(self) -> Dict[str, Path]:
        """Find the latest version of each architecture"""
        print(f"\n🔍 Searching for models in: {self.model_dir}")
        
        architecture_patterns = {
            'hierarchical_lstm': 'crypto_v11*_hierarchical_lstm_*.keras',
            'bidirectional_attention': 'crypto_v11*_bidirectional_attention_*.keras',
            'temporal_transformer': 'crypto_v11*_temporal_transformer_*.keras',
            'hybrid_transformer_lstm': 'crypto_v11*_hybrid_transformer_lstm_*.keras',
            'multiscale_transformer': 'crypto_v11*_multiscale_transformer_*.keras'
        }
        
        found_models = {}
        
        for arch_name, pattern in architecture_patterns.items():
            matches = sorted(self.model_dir.glob(pattern))
            
            if matches:
                # Get the latest (last in sorted order)
                latest = matches[-1]
                found_models[arch_name] = latest
                print(f"   ✓ {arch_name}: {latest.name}")
            else:
                print(f"   ⚠️  {arch_name}: NOT FOUND")
        
        return found_models
    
    def load_all(self) -> Dict[str, Model]:
        """Load all available models"""
        print(f"\n📦 Loading models...")
        
        model_paths = self.find_models()
        
        if len(model_paths) == 0:
            raise ValueError("No models found!")
        
        for arch_name, path in model_paths.items():
            try:
                model = keras.models.load_model(
                    path,
                    custom_objects=self.custom_objects,
                    compile=False
                )
                self.models[arch_name] = model
                
                # Try multiple log file patterns (v11.2 vs v11)
                log_patterns = [
                    path.with_name(path.stem.replace('crypto_v11.2', 'crypto_v11.2_log') + '.json'),
                    path.with_name(path.stem.replace('crypto_v11', 'crypto_v11_log') + '.json'),
                    path.with_name('crypto_v11.2_log_' + path.stem.split('_')[-1] + '.json')
                ]
                
                metadata_found = False
                for log_path in log_patterns:
                    if log_path.exists():
                        try:
                            with open(log_path, 'r') as f:
                                log_data = json.load(f)
                                
                                # Get final metrics
                                if 'balanced_accuracy' in log_data and log_data['balanced_accuracy']:
                                    final_bal_acc = log_data['balanced_accuracy'][-1]
                                    final_min_recall = log_data.get('min_recall', [0.4])[-1]
                                    
                                    self.model_metadata[arch_name] = {
                                        'balanced_accuracy': final_bal_acc,
                                        'min_recall': final_min_recall,
                                        'path': str(path)
                                    }
                                    metadata_found = True
                                    break
                        except Exception as e:
                            continue
                
                if not metadata_found:
                    # Use default metadata based on known performance
                    default_accs = {
                        'hierarchical_lstm': 0.5629,
                        'bidirectional_attention': 0.5790,
                        'temporal_transformer': 0.57,
                        'hybrid_transformer_lstm': 0.565,
                        'multiscale_transformer': 0.56
                    }
                    
                    self.model_metadata[arch_name] = {
                        'balanced_accuracy': default_accs.get(arch_name, 0.56),
                        'min_recall': 0.42,
                        'path': str(path),
                        'source': 'default'
                    }
                
                print(f"      ✓ Loaded: {arch_name}")
                
            except Exception as e:
                print(f"      ❌ Failed to load {arch_name}: {str(e)[:100]}")
        
        if len(self.models) == 0:
            raise ValueError("Failed to load any models!")
        
        print(f"\n✅ Loaded {len(self.models)}/5 models")
        
        return self.models
    
    def get_performance_weights(self) -> Dict[str, float]:
        """Calculate performance-based weights"""
        if not self.model_metadata:
            # Default equal weights
            return {name: 1.0 / len(self.models) for name in self.models.keys()}
        
        # Weight by balanced accuracy
        weights = {}
        total = 0.0
        
        for name in self.models.keys():
            if name in self.model_metadata:
                acc = self.model_metadata[name]['balanced_accuracy']
                weights[name] = acc
                total += acc
            else:
                weights[name] = 0.5  # Default
                total += 0.5
        
        # Normalize
        if total > 0:
            weights = {name: w / total for name, w in weights.items()}
        
        return weights


# ============================================================================
# DISAGREEMENT ANALYZER
# ============================================================================

class DisagreementAnalyzer:
    """
    Analyzes disagreement patterns between architectures
    Uses collective intelligence - when models disagree, uncertainty is high
    """
    
    def __init__(self):
        self.disagreement_history = []
    
    def analyze_disagreement(self, predictions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Analyze disagreement across models
        
        Args:
            predictions: Dict of {architecture_name: probabilities}
                        Each probabilities array: (batch_size, num_classes)
        
        Returns:
            Dict with disagreement metrics per sample
        """
        # Stack predictions (num_models, batch_size, num_classes)
        pred_stack = np.stack(list(predictions.values()), axis=0)
        
        # Get predicted classes per model
        pred_classes = np.argmax(pred_stack, axis=2)  # (num_models, batch_size)
        
        # Disagreement metrics per sample
        batch_size = pred_stack.shape[1]
        disagreement_metrics = {
            'disagreement_rate': np.zeros(batch_size),
            'entropy': np.zeros(batch_size),
            'variance': np.zeros(batch_size),
            'unanimous': np.zeros(batch_size, dtype=bool)
        }
        
        for i in range(batch_size):
            # Classes predicted by each model for sample i
            sample_preds = pred_classes[:, i]
            
            # Disagreement rate: fraction of models that disagree with majority
            unique, counts = np.unique(sample_preds, return_counts=True)
            majority_count = counts.max()
            disagreement_rate = 1.0 - (majority_count / len(sample_preds))
            disagreement_metrics['disagreement_rate'][i] = disagreement_rate
            
            # Unanimous: all models agree
            disagreement_metrics['unanimous'][i] = (len(unique) == 1)
            
            # Entropy of predictions (uncertainty)
            sample_probs = pred_stack[:, i, :]  # (num_models, num_classes)
            avg_probs = sample_probs.mean(axis=0)
            entropy = -np.sum(avg_probs * np.log(avg_probs + 1e-10))
            disagreement_metrics['entropy'][i] = entropy
            
            # Variance in probabilities
            variance = np.mean(np.var(sample_probs, axis=0))
            disagreement_metrics['variance'][i] = variance
        
        return disagreement_metrics
    
    def should_use_ensemble(self, disagreement_metrics: Dict[str, np.ndarray],
                           threshold: float = 0.3) -> np.ndarray:
        """
        Determine if ensemble should be used based on disagreement
        
        High disagreement → use ensemble (collective intelligence)
        Low disagreement → use routed architecture (efficient)
        
        Args:
            disagreement_metrics: From analyze_disagreement()
            threshold: Disagreement threshold
        
        Returns:
            Boolean array: True = use ensemble, False = use routed prediction
        """
        return disagreement_metrics['disagreement_rate'] > threshold


# ============================================================================
# CONFIDENCE CALIBRATOR
# ============================================================================

class ConfidenceCalibrator:
    """
    Calibrates confidence scores for reliable probability estimates
    Critical for production trading decisions
    """
    
    def __init__(self):
        # Learned from validation data
        self.calibration_curve = None
        self.ece = None  # Expected Calibration Error
    
    def fit(self, probabilities: np.ndarray, true_labels: np.ndarray, n_bins: int = 10):
        """
        Learn calibration curve from validation data
        
        Args:
            probabilities: Model predictions (n_samples, n_classes)
            true_labels: Ground truth labels (n_samples,)
            n_bins: Number of confidence bins
        """
        confidences = np.max(probabilities, axis=1)
        predictions = np.argmax(probabilities, axis=1)
        accuracies = (predictions == true_labels).astype(float)
        
        # Create calibration curve
        bins = np.linspace(0, 1, n_bins + 1)
        self.calibration_curve = []
        
        total_ece = 0.0
        total_samples = len(true_labels)
        
        for i in range(n_bins):
            mask = (confidences >= bins[i]) & (confidences < bins[i+1])
            
            if mask.sum() > 0:
                bin_confidence = confidences[mask].mean()
                bin_accuracy = accuracies[mask].mean()
                bin_size = mask.sum()
                
                self.calibration_curve.append({
                    'confidence': bin_confidence,
                    'accuracy': bin_accuracy,
                    'gap': abs(bin_confidence - bin_accuracy),
                    'size': bin_size
                })
                
                # Contribute to ECE
                total_ece += bin_size * abs(bin_confidence - bin_accuracy)
        
        self.ece = total_ece / total_samples
        
        print(f"\n📐 Calibration Statistics:")
        print(f"   ECE: {self.ece:.4f}")
        if self.ece < 0.05:
            print(f"   ✅ EXCELLENT calibration")
        elif self.ece < 0.10:
            print(f"   ✅ GOOD calibration")
        else:
            print(f"   ⚠️  Fair calibration")
    
    def calibrate(self, probabilities: np.ndarray) -> np.ndarray:
        """
        Apply calibration to predictions
        
        Args:
            probabilities: Raw model predictions (n_samples, n_classes)
        
        Returns:
            Calibrated probabilities
        """
        if self.calibration_curve is None:
            return probabilities  # No calibration available
        
        confidences = np.max(probabilities, axis=1)
        calibrated_probs = probabilities.copy()
        
        for i, conf in enumerate(confidences):
            # Find closest bin
            closest_bin = min(
                self.calibration_curve,
                key=lambda x: abs(x['confidence'] - conf)
            )
            
            # Adjust confidence
            adjustment = closest_bin['accuracy'] / (closest_bin['confidence'] + 1e-10)
            calibrated_probs[i] *= adjustment
            
            # Re-normalize
            calibrated_probs[i] /= calibrated_probs[i].sum()
        
        return calibrated_probs


# ============================================================================
# INTELLIGENT ENSEMBLE
# ============================================================================

class IntelligentCryptoEnsemble:
    """
    Main ensemble system combining all innovations
    
    DECISION FLOW:
    1. Analyze market conditions
    2. Route to optimal architecture
    3. Get predictions from routed + ensemble
    4. Analyze disagreement
    5. Use routed (if agreement) or ensemble (if disagreement)
    6. Calibrate final probabilities
    7. Return prediction with confidence + routing info
    """
    
    def __init__(self, model_loader: CryptoModelLoader):
        self.models = model_loader.models
        self.performance_weights = model_loader.get_performance_weights()
        
        self.condition_analyzer = MarketConditionAnalyzer()
        self.router = ArchitectureRouter()
        self.disagreement_analyzer = DisagreementAnalyzer()
        self.calibrator = ConfidenceCalibrator()
        
        self.prediction_history = []
        
        print(f"\n🧠 Intelligent Ensemble Initialized")
        print(f"   Models loaded: {len(self.models)}")
        print(f"   Performance weights:")
        for name, weight in self.performance_weights.items():
            print(f"      {name}: {weight:.4f} ({weight*100:.1f}%)")
    
    def predict(self, X: np.ndarray, return_details: bool = False) -> np.ndarray:
        """
        Intelligent prediction with dynamic routing
        
        Args:
            X: Input features (batch_size, sequence_length, num_features)
            return_details: If True, return routing and disagreement info
        
        Returns:
            Probabilities (batch_size, num_classes)
            If return_details=True: (probabilities, details_dict)
        """
        batch_size = X.shape[0]
        
        # Step 1: Analyze market conditions
        conditions = self.condition_analyzer.analyze_batch(X)
        
        # Step 2: Route to optimal architectures
        routes = self.router.route(conditions)
        
        # Step 3: Get predictions from ALL models
        all_predictions = {}
        for name, model in self.models.items():
            all_predictions[name] = model.predict(X, verbose=0)
        
        # Step 4: Analyze disagreement
        disagreement = self.disagreement_analyzer.analyze_disagreement(all_predictions)
        use_ensemble = self.disagreement_analyzer.should_use_ensemble(disagreement)
        
        # Step 5: Combine routed + ensemble intelligently
        final_predictions = np.zeros((batch_size, config.NUM_CLASSES))
        routing_info = []
        
        arch_names = list(self.models.keys())
        
        for i in range(batch_size):
            routed_arch_idx = routes[i]
            routed_arch_name = arch_names[routed_arch_idx]
            
            # Get routed prediction
            routed_pred = all_predictions[routed_arch_name][i]
            
            # Get ensemble prediction (weighted)
            ensemble_pred = np.zeros(config.NUM_CLASSES)
            for name, preds in all_predictions.items():
                weight = self.performance_weights.get(name, 1.0 / len(self.models))
                ensemble_pred += preds[i] * weight
            ensemble_pred /= ensemble_pred.sum()
            
            # Decide: routed or ensemble?
            if use_ensemble[i]:
                # High disagreement → use ensemble
                final_predictions[i] = ensemble_pred
                decision = 'ensemble'
            else:
                # Low disagreement → use routed
                final_predictions[i] = routed_pred
                decision = 'routed'
            
            routing_info.append({
                'routed_to': routed_arch_name,
                'decision': decision,
                'disagreement_rate': float(disagreement['disagreement_rate'][i]),
                'unanimous': bool(disagreement['unanimous'][i])
            })
        
        # Step 6: Calibrate (if calibrator is fitted)
        final_predictions = self.calibrator.calibrate(final_predictions)
        
        if return_details:
            details = {
                'routing_info': routing_info,
                'disagreement': disagreement,
                'conditions': conditions,
                'all_predictions': all_predictions
            }
            return final_predictions, details
        
        return final_predictions
    
    def fit_calibrator(self, X_val: np.ndarray, y_val: np.ndarray):
        """Fit confidence calibrator on validation data"""
        print(f"\n🔧 Fitting confidence calibrator...")
        
        try:
            # Use smaller sample for speed if validation set is large
            if len(X_val) > 1000:
                print(f"   Using 1000 samples for calibration (of {len(X_val)})")
                sample_idx = np.random.choice(len(X_val), 1000, replace=False)
                X_val_sample = X_val[sample_idx]
                y_val_sample = y_val[sample_idx]
            else:
                X_val_sample = X_val
                y_val_sample = y_val
            
            val_probs = self.predict(X_val_sample, return_details=False)
            self.calibrator.fit(val_probs, y_val_sample)
            
        except Exception as e:
            print(f"   ⚠️  Calibration failed: {str(e)[:100]}")
            print(f"   Continuing without calibration...")
            # Calibrator will just pass through predictions without modification
    
    def get_routing_statistics(self) -> Dict:
        """Get routing statistics"""
        stats = self.router.get_routing_stats()
        
        print(f"\n📊 Routing Statistics:")
        for arch, pct in stats.items():
            print(f"   {arch}: {pct*100:.1f}%")
        
        return stats


# END OF PART 2
# Continue with Part 3 for Evaluation, Export, and Main Execution
"""
CRYPTO MODEL DISTILLATION v1.0 FIXED - Part 3 of 4
Data Loading and Distiller

FIXED:
✅ Handles v8.0 flat features (batch, 56) → reshape to (batch, 1, 56)
✅ Loads multiple symbol files correctly
✅ Proper target format (batch, 6) for combined loss
✅ Progress tracking during soft label generation

Paste this AFTER Part 2
"""

print("="*80)
print("CRYPTO MODEL DISTILLATION v1.0 FIXED - Part 3")
print("="*80)
print("Loading data utilities and distiller...")


# ============================================================================
# DATA LOADER (v8.0 Compatible)
# ============================================================================

class CryptoDataLoader:
    """Load and combine v8.0 preprocessed data"""
    
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.symbols = [
            "BTC/USDT", "ETH/USDT", "SOL/USDT",
            "ETC/USDT", "ADA/USDT", "DOGE/USDT"
        ]
    
    def load_all(self):
        """Load and combine all symbol data"""
        print(f"\n📂 Loading data from {len(self.symbols)} symbols...")
        
        all_X_train, all_y_train = [], []
        all_X_val, all_y_val = [], []
        all_X_test, all_y_test = [], []
        
        loaded_count = 0
        
        for symbol in self.symbols:
            clean_symbol = symbol.replace("/", "")
            pkl_file = self.data_dir / f"{clean_symbol}_processed_v8.0.pkl"
            
            if not pkl_file.exists():
                print(f"   ⚠️  Not found: {pkl_file.name}")
                continue
            
            try:
                with open(pkl_file, 'rb') as f:
                    data = pickle.load(f)
                
                all_X_train.append(data['X_train'])
                all_y_train.append(data['y_train'])
                all_X_val.append(data['X_val'])
                all_y_val.append(data['y_val'])
                all_X_test.append(data['X_test'])
                all_y_test.append(data['y_test'])
                
                loaded_count += 1
                print(f"   ✓ Loaded: {symbol}")
                
            except Exception as e:
                print(f"   ❌ Failed: {symbol} - {str(e)[:80]}")
        
        if loaded_count == 0:
            raise ValueError(f"No data files found in: {self.data_dir}")
        
        # Combine
        X_train = np.vstack(all_X_train)
        y_train = np.concatenate(all_y_train)
        X_val = np.vstack(all_X_val)
        y_val = np.concatenate(all_y_val)
        X_test = np.vstack(all_X_test)
        y_test = np.concatenate(all_y_test)
        
        # Reshape if needed (v8.0 gives flat features)
        if len(X_train.shape) == 2:
            print(f"\n   📐 Reshaping flat features to sequences...")
            X_train = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
            X_val = X_val.reshape(X_val.shape[0], 1, X_val.shape[1])
            X_test = X_test.reshape(X_test.shape[0], 1, X_test.shape[1])
            print(f"      Train: {X_train.shape}")
        
        print(f"\n✅ Combined {loaded_count}/{len(self.symbols)} symbols")
        print(f"   Train: {X_train.shape}")
        print(f"   Val:   {X_val.shape}")
        print(f"   Test:  {X_test.shape}")
        
        # Check class distribution
        for split_name, y in [('Train', y_train), ('Val', y_val), ('Test', y_test)]:
            unique, counts = np.unique(y, return_counts=True)
            dist = {int(k): f"{v/len(y)*100:.1f}%" for k, v in zip(unique, counts)}
            print(f"   {split_name}: {dist}")
        
        return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================================
# DISTILLER (Main Training Logic)
# ============================================================================

class CryptoDistiller:
    """Advanced distillation system"""
    
    def __init__(self, teacher_paths: List[Path], teacher_weights=None):
        self.teacher_ensemble = CryptoTeacherEnsemble(teacher_paths, teacher_weights)
        self.student = None
        self.history = None
        
    def distill(self, X_train, y_train, X_val, y_val,
                temperature=4.0, alpha=0.75, beta=0.15, gamma=0.10,
                epochs=120, batch_size=64):
        """
        Execute distillation training
        
        Args:
            temperature: 4.0 (higher for crypto volatility)
            alpha: 0.75 (soft label weight)
            beta: 0.15 (confidence matching)
            gamma: 0.10 (class balance)
        """
        print(f"\n{'='*70}")
        print(f"🎓 STARTING CRYPTO DISTILLATION")
        print(f"{'='*70}")
        print(f"   Temperature: {temperature}")
        print(f"   Alpha (soft): {alpha}")
        print(f"   Beta (confidence): {beta}")
        print(f"   Gamma (balance): {gamma}")
        print(f"   Epochs: {epochs}")
        print(f"{'='*70}")
        
        # Load teachers
        self.teacher_ensemble.load()
        
        # Build student
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.student = build_crypto_student_v1(input_shape)
        
        print(f"\n👶 Student Model:")
        print(f"   Total params: {self.student.count_params():,}")
        param_size = self.student.count_params() * 4 / (1024**2)
        print(f"   Estimated size: {param_size:.1f}MB")
        
        # ========== GENERATE SOFT LABELS ==========
        print(f"\n🔮 Generating training labels...")
        train_soft, train_conf, train_weights = \
            self.teacher_ensemble.generate_soft_labels_with_metadata(X_train)
        
        print(f"\n🔮 Generating validation labels...")
        val_soft, val_conf, val_weights = \
            self.teacher_ensemble.generate_soft_labels_with_metadata(X_val)
        
        # Combine into target format: [hard, soft_0, soft_1, soft_2, conf, weight]
        y_train_combined = np.column_stack([
            y_train,
            train_soft[:, 0],
            train_soft[:, 1],
            train_soft[:, 2],
            train_conf,
            train_weights
        ])
        
        y_val_combined = np.column_stack([
            y_val,
            val_soft[:, 0],
            val_soft[:, 1],
            val_soft[:, 2],
            val_conf,
            val_weights
        ])
        
        print(f"\n   ✓ Prepared combined targets: {y_train_combined.shape}")
        
        # ========== COMPILE ==========
        optimizer = AdamW(
            learning_rate=0.001,
            weight_decay=0.01,
            clipnorm=1.0
        )
        
        loss = CryptoDistillationLoss(
            temperature=temperature,
            alpha=alpha,
            beta=beta,
            gamma=gamma
        )
        
        self.student.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=['accuracy']
        )
        
        print(f"\n   ✓ Model compiled with multi-objective loss")
        
        # ========== CALLBACKS ==========
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = Path(config.CRYPTO_MODELS_DIR)
        model_dir.mkdir(exist_ok=True, parents=True)
        
        model_path = model_dir / f"crypto_unified_v1_{timestamp}.keras"
        log_path = model_dir / f"crypto_distillation_log_{timestamp}.json"
        
        callbacks = [
            CryptoDistillationMonitor(
                X_val, y_val,
                self.teacher_ensemble,
                log_path=log_path
            ),
            ModelCheckpoint(
                str(model_path),
                monitor='student_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='student_accuracy',
                patience=25,
                mode='max',
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # ========== TRAIN ==========
        print(f"\n{'='*70}")
        print(f"🏋️  TRAINING STUDENT MODEL")
        print(f"{'='*70}")
        print(f"   Batch size: {batch_size}")
        print(f"   Max epochs: {epochs}")
        print(f"   Early stopping: Yes (patience=25)")
        print(f"{'='*70}\n")
        
        self.history = self.student.fit(
            X_train, y_train_combined,
            validation_data=(X_val, y_val_combined),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"\n{'='*70}")
        print(f"✅ DISTILLATION COMPLETE!")
        print(f"{'='*70}")
        print(f"   Model saved: {model_path.name}")
        
        return self.history, model_path
    
    def evaluate(self, X_test, y_test):
        """Comprehensive evaluation"""
        print(f"\n{'='*70}")
        print(f"📊 FINAL EVALUATION")
        print(f"{'='*70}")
        
        # Student
        student_probs = self.student.predict(X_test, verbose=0)
        student_preds = np.argmax(student_probs, axis=1)
        
        # Ensemble
        ensemble_probs = self.teacher_ensemble.predict(X_test, verbose=0)
        ensemble_preds = np.argmax(ensemble_probs, axis=1)
        
        # Metrics
        student_acc = accuracy_score(y_test, student_preds)
        student_bal_acc = balanced_accuracy_score(y_test, student_preds)
        ensemble_acc = accuracy_score(y_test, ensemble_preds)
        ensemble_bal_acc = balanced_accuracy_score(y_test, ensemble_preds)
        
        print(f"\n🏆 Ensemble ({len(self.teacher_ensemble.teachers)} Teachers):")
        print(f"   Accuracy:      {ensemble_acc*100:.2f}%")
        print(f"   Balanced Acc:  {ensemble_bal_acc*100:.2f}%")
        
        print(f"\n👶 Student (Distilled):")
        print(f"   Accuracy:      {student_acc*100:.2f}%")
        print(f"   Balanced Acc:  {student_bal_acc*100:.2f}%")
        
        print(f"\n📉 Gap:")
        gap = ensemble_bal_acc - student_bal_acc
        print(f"   {gap*100:+.2f}%")
        
        if gap < 0.01:
            print(f"   ✅ EXCELLENT! Student matches ensemble")
        elif gap < 0.02:
            print(f"   ✅ VERY GOOD! Close to ensemble")
        elif gap < 0.05:
            print(f"   ✅ GOOD! Acceptable performance")
        else:
            print(f"   ⚠️  Consider retraining")
        
        # Per-class
        cm = confusion_matrix(y_test, student_preds)
        class_names = ['Down', 'Neutral', 'Up']
        
        print(f"\n📋 Per-Class Performance:")
        for cls in range(3):
            tp = cm[cls, cls]
            total = cm[cls, :].sum()
            pred_total = cm[:, cls].sum()
            
            recall = tp / total if total > 0 else 0
            precision = tp / pred_total if pred_total > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            status = "✅" if recall >= 0.30 else "❌"
            print(f"   {status} {class_names[cls]:7s}: Recall={recall*100:5.2f}% | "
                  f"Precision={precision*100:5.2f}% | F1={f1*100:5.2f}%")
        
        min_recall = min([cm[i,i]/cm[i,:].sum() for i in range(3) if cm[i,:].sum() > 0])
        
        print(f"\n📊 Confusion Matrix:")
        print(f"         Down  Neut    Up")
        for i, name in enumerate(['Down', 'Neut', ' Up ']):
            print(f"   {name} {cm[i,0]:4d} {cm[i,1]:4d} {cm[i,2]:4d}")
        
        # Calibration
        ece = CryptoDistillationMonitor.calculate_ece(student_probs, y_test)
        print(f"\n📐 Calibration: ECE = {ece:.4f}")
        if ece < 0.08:
            print(f"   ✅ EXCELLENT")
        elif ece < 0.12:
            print(f"   ✅ GOOD")
        else:
            print(f"   ⚠️  Fair")
        
        # Size
        import tempfile
        temp_path = Path(tempfile.gettempdir()) / "temp_model.keras"
        self.student.save(temp_path)
        student_size = temp_path.stat().st_size / (1024**2)
        temp_path.unlink()
        
        ensemble_size = len(self.teacher_ensemble.teachers) * 50
        
        print(f"\n💾 Efficiency:")
        print(f"   Ensemble: ~{ensemble_size}MB ({len(self.teacher_ensemble.teachers)} models)")
        print(f"   Student:  {student_size:.1f}MB")
        print(f"   Reduction: {ensemble_size/student_size:.1f}x smaller")
        
        print(f"\n⚡ Speed (estimated):")
        print(f"   Ensemble: ~{len(self.teacher_ensemble.teachers)*400}ms")
        print(f"   Student:  ~60-90ms")
        print(f"   Speedup:  ~{len(self.teacher_ensemble.teachers)*6}x faster")
        
        print(f"{'='*70}")
        
        return {
            'student_accuracy': student_acc,
            'student_balanced_acc': student_bal_acc,
            'ensemble_accuracy': ensemble_acc,
            'ensemble_balanced_acc': ensemble_bal_acc,
            'accuracy_gap': gap,
            'min_recall': min_recall,
            'ece': ece,
            'size_mb': student_size,
            'num_teachers': len(self.teacher_ensemble.teachers)
        }


print("✅ Part 3 loaded: Data loading and distiller")
print("="*80 + "\n")

# END OF PART 3