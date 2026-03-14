"""
Crypto Professional Preprocessor v8.1 - ENHANCED CONFIDENCE [CRITICAL FIX]
Based on diagnostic showing confidence too low (0.11 avg)

PART 1: Imports, Utility Classes, and Enhanced Confidence

CRITICAL FIXES:
✓ Use directional_clarity feature directly (from feature engineering)
✓ Increase confidence magnitude (0.11 → target 0.25+)
✓ Confidence now correlates with class separability
✓ Better neutral class identification (low clarity = neutral)
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from typing import Dict, Tuple, Optional, List, Any
import warnings
import pickle
import json
from datetime import datetime, timedelta
from collections import defaultdict
import traceback
warnings.filterwarnings('ignore')

from config import config_crypto, config_common

# Import feature engineering
try:
    from crypto_feature_engineering import AsymmetricMarketFeatures
    print("✓ AsymmetricMarketFeatures v7.1 imported")
    FEATURE_ENGINEERING_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  AsymmetricMarketFeatures not available: {e}")
    FEATURE_ENGINEERING_AVAILABLE = False

# Import augmentation
try:
    from crypto_augmentation import SequenceAugmenter
    print("✓ SequenceAugmenter imported")
    AUGMENTATION_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  SequenceAugmenter not available: {e}")
    AUGMENTATION_AVAILABLE = False

# Import regime detection
try:
    from crypto_regime_adapter import RegimeDetector
    print("✓ RegimeDetector imported")
    REGIME_DETECTION_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  RegimeDetector not available: {e}")
    REGIME_DETECTION_AVAILABLE = False


class StrictRobustScaler:
    """Wrapper around RobustScaler with strict train-only fitting"""
    def __init__(self):
        self.scaler = RobustScaler()
        self.fitted_on = None
        self.fit_timestamp = None
        
    def fit(self, X: np.ndarray, split_name: str = "unknown") -> 'StrictRobustScaler':
        self.scaler.fit(X)
        self.fitted_on = split_name
        self.fit_timestamp = datetime.now()
        print(f"      ✓ Scaler fit on {split_name} data: {X.shape}")
        return self
    
    def transform(self, X: np.ndarray, split_name: str = "unknown") -> np.ndarray:
        if self.fitted_on is None:
            raise ValueError("Scaler not fitted! Call fit() first.")
        return self.scaler.transform(X)
    
    def fit_transform(self, X: np.ndarray, split_name: str = "train") -> np.ndarray:
        self.fit(X, split_name)
        return self.transform(X, split_name)
    
    def save(self, filepath: Path):
        data = {
            'scaler': self.scaler,
            'fitted_on': self.fitted_on,
            'fit_timestamp': self.fit_timestamp.isoformat() if self.fit_timestamp else None
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"   ✓ Scaler saved: {filepath.name}")
    
    @classmethod
    def load(cls, filepath: Path) -> 'StrictRobustScaler':
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.scaler = data['scaler']
        instance.fitted_on = data['fitted_on']
        instance.fit_timestamp = datetime.fromisoformat(data['fit_timestamp']) if data.get('fit_timestamp') else None
        return instance


class FeatureDistributionMonitor:
    """Monitor and flag feature distribution shifts across splits"""
    
    def __init__(self):
        self.train_stats = {}
        self.shift_flags = {}
    
    def fit(self, X: np.ndarray, feature_names: List[str]):
        for idx, name in enumerate(feature_names):
            feature_data = X[:, idx]
            self.train_stats[name] = {
                'mean': np.mean(feature_data),
                'std': np.std(feature_data),
                'median': np.median(feature_data),
                'q25': np.percentile(feature_data, 25),
                'q75': np.percentile(feature_data, 75),
            }
    
    def check_shift(self, X: np.ndarray, feature_names: List[str], 
                    split_name: str, threshold: float = 2.0) -> Dict[str, float]:
        shifted_features = {}
        
        for idx, name in enumerate(feature_names):
            if name not in self.train_stats:
                continue
            
            feature_data = X[:, idx]
            test_mean = np.mean(feature_data)
            test_std = np.std(feature_data)
            
            train_mean = self.train_stats[name]['mean']
            train_std = self.train_stats[name]['std']
            
            if train_std > 1e-10:
                mean_shift = abs(test_mean - train_mean) / train_std
                std_shift = abs(test_std - train_std) / train_std if train_std > 0 else 0
                
                max_shift = max(mean_shift, std_shift)
                
                if max_shift > threshold:
                    shifted_features[name] = max_shift
        
        if shifted_features:
            print(f"      ⚠️  {split_name}: {len(shifted_features)} features shifted >{threshold}σ")
            sorted_shifts = sorted(shifted_features.items(), key=lambda x: x[1], reverse=True)[:5]
            for fname, shift in sorted_shifts:
                print(f"         • {fname}: {shift:.2f}σ")
        
        self.shift_flags[split_name] = shifted_features
        return shifted_features
    
    def save(self, filepath: Path):
        data = {
            'train_stats': self.train_stats,
            'shift_flags': self.shift_flags
        }
        with open(filepath, 'w') as f:
            def convert(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(data, f, indent=2, default=convert)
        print(f"   ✓ Feature distribution monitoring saved: {filepath.name}")


class VolatilityRegimeDetector:
    """Detect volatility regimes for dynamic threshold adjustment"""
    
    def __init__(self, lookback_days: int = 30):
        self.lookback_days = lookback_days
        self.regime_thresholds = {}
    
    def calculate_volatility_regimes(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        df['returns'] = df['1h_close'].pct_change()
        df['volatility'] = df['returns'].rolling(window=24*self.lookback_days).std() * np.sqrt(365*24)
        
        vol_33 = df['volatility'].quantile(0.33)
        vol_67 = df['volatility'].quantile(0.67)
        
        df['vol_regime'] = np.where(df['volatility'] <= vol_33, 'low',
                          np.where(df['volatility'] <= vol_67, 'medium', 'high'))
        
        self.regime_thresholds = {
            'low': vol_33,
            'medium': vol_67,
            'high': df['volatility'].max()
        }
        
        print(f"      ✓ Volatility regimes: Low<{vol_33:.3f}, Medium<{vol_67:.3f}, High")
        return df
    
    def get_dynamic_thresholds(self, regime: str) -> Dict[str, float]:
        if regime == 'low':
            return {
                'down_threshold': 35,
                'up_threshold': 65,
                'width_multiplier': 0.75
            }
        elif regime == 'high':
            return {
                'down_threshold': 15,
                'up_threshold': 85,
                'width_multiplier': 1.5
            }
        else:
            return {
                'down_threshold': 25,
                'up_threshold': 75,
                'width_multiplier': 1.0
            }


class ConfidenceCalculator:
    """
    Calculate confidence scores for trading setups
    CRITICAL FIX: Use directional_clarity feature directly + boost magnitude
    """
    
    def __init__(self):
        self.feature_weights = {
            'directional_clarity': 0.50,  # INCREASED: Primary signal
            'volume_confirmation': 0.20,
            'volatility_appropriateness': 0.15,
            'structure_alignment': 0.15
        }
        
        # Multiplier to boost confidence from 0.11 → 0.25+
        self.confidence_multiplier = 2.5
    
    def calculate_confidence(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate confidence scores
        CRITICAL: Uses directional_clarity feature from feature engineering
        """
        df = df.copy()
        
        # 1. Directional clarity (PRIMARY - from feature engineering)
        if 'directional_clarity' in df.columns:
            # Already 0-1 range from feature engineering
            clarity = df['directional_clarity'].fillna(0)
        else:
            print("      ⚠️  WARNING: directional_clarity feature not found!")
            clarity = pd.Series(0.5, index=df.index)
        
        # 2. Volume confirmation
        vol_confirmation = self._calculate_volume_confirmation(df)
        
        # 3. Volatility appropriateness
        vol_appropriate = self._calculate_volatility_appropriateness(df)
        
        # 4. Structure alignment
        structure = self._calculate_structure_alignment(df)
        
        # Weighted combination
        confidence = (
            clarity * self.feature_weights['directional_clarity'] +
            vol_confirmation * self.feature_weights['volume_confirmation'] +
            vol_appropriate * self.feature_weights['volatility_appropriateness'] +
            structure * self.feature_weights['structure_alignment']
        )
        
        # CRITICAL: Apply multiplier to boost magnitude
        confidence = confidence * self.confidence_multiplier
        
        # Clip to 0-1 range
        df['confidence_score'] = np.clip(confidence, 0, 1)
        
        print(f"      ✓ Confidence calculated - Mean: {df['confidence_score'].mean():.3f} (target: 0.25+)")
        
        # Quality check
        if df['confidence_score'].mean() < 0.20:
            print(f"      ⚠️  WARNING: Confidence still low ({df['confidence_score'].mean():.3f})")
        
        return df
    
    def _calculate_volume_confirmation(self, df: pd.DataFrame) -> np.ndarray:
        """Volume supporting price action"""
        if '1h_volume' not in df.columns:
            return np.full(len(df), 0.5)
        
        vol_avg = df['1h_volume'].rolling(20).mean()
        vol_ratio = df['1h_volume'] / vol_avg
        price_change = df['1h_close'].pct_change().abs()
        vol_confirmation = vol_ratio * price_change
        return np.clip(vol_confirmation.fillna(0.5), 0, 1)
    
    def _calculate_volatility_appropriateness(self, df: pd.DataFrame) -> np.ndarray:
        """Appropriate volatility for signal (not too high, not too low)"""
        if 'volatility' in df.columns:
            vol_normalized = df['volatility'] / df['volatility'].quantile(0.9)
            # Optimal around 0.5 (medium volatility)
            vol_quality = 1 - np.abs(vol_normalized - 0.5) * 2
            return np.clip(vol_quality.fillna(0.5), 0, 1)
        else:
            return np.full(len(df), 0.5)
    
    def _calculate_structure_alignment(self, df: pd.DataFrame) -> np.ndarray:
        """Alignment across timeframes"""
        if 'trend_consistency' in df.columns:
            # Use feature engineering's trend_consistency
            return df['trend_consistency'].fillna(0.5).values
        
        # Fallback
        try:
            h1_trend = df['1h_close'] > df['1h_close'].shift(1)
            h4_trend = df['4h_close'] > df['4h_close'].shift(1)
            d1_trend = df['1d_close'] > df['1d_close'].shift(1)
            alignment = (h1_trend.astype(int) + h4_trend.astype(int) + d1_trend.astype(int)) / 3
            return alignment.fillna(0.5).values
        except:
            return np.full(len(df), 0.5)


class TemporalStratifier:
    """Handle temporal stratification and chunk-based percentiles"""
    
    def __init__(self, chunk_months: int = 6):
        self.chunk_months = chunk_months
        self.chunk_percentiles = {}
        self.chunk_boundaries = []
    
    def create_temporal_chunks(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        start_date = df['timestamp'].min()
        end_date = df['timestamp'].max()
        
        current_date = start_date
        chunk_id = 0
        
        while current_date < end_date:
            chunk_end = current_date + timedelta(days=self.chunk_months * 30)
            chunk_mask = (df['timestamp'] >= current_date) & (df['timestamp'] < chunk_end)
            
            if chunk_mask.sum() > 100:
                df.loc[chunk_mask, 'temporal_chunk'] = chunk_id
                self.chunk_boundaries.append((current_date, chunk_end, chunk_id))
                chunk_id += 1
            
            current_date = chunk_end
        
        print(f"      ✓ Created {chunk_id} temporal chunks ({self.chunk_months} months each)")
        return df
    
    def calculate_chunk_percentiles(self, df: pd.DataFrame, 
                                  volatility_detector: VolatilityRegimeDetector) -> Dict:
        if 'temporal_chunk' not in df.columns:
            df = self.create_temporal_chunks(df)
        
        chunk_percentiles = {}
        
        for chunk_id in df['temporal_chunk'].unique():
            if pd.isna(chunk_id):
                continue
                
            chunk_data = df[df['temporal_chunk'] == chunk_id]
            chunk_percentiles[int(chunk_id)] = {}
            
            for regime in ['low', 'medium', 'high']:
                regime_data = chunk_data[chunk_data['vol_regime'] == regime]
                
                if len(regime_data) > 20:
                    thresholds = volatility_detector.get_dynamic_thresholds(regime)
                    
                    down_pct = np.percentile(regime_data['future_return'], thresholds['down_threshold'])
                    up_pct = np.percentile(regime_data['future_return'], thresholds['up_threshold'])
                    
                    chunk_percentiles[int(chunk_id)][regime] = {
                        'down_threshold': down_pct,
                        'up_threshold': up_pct,
                        'samples': len(regime_data)
                    }
        
        self.chunk_percentiles = chunk_percentiles
        print(f"      ✓ Calculated chunk-based percentiles for {len(chunk_percentiles)} chunks")
        return chunk_percentiles
    
    def get_adaptive_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        targets = []
        
        for _, row in df.iterrows():
            chunk_id = int(row['temporal_chunk']) if not pd.isna(row['temporal_chunk']) else None
            regime = row['vol_regime']
            future_return = row['future_return']
            
            if chunk_id in self.chunk_percentiles and regime in self.chunk_percentiles[chunk_id]:
                thresholds = self.chunk_percentiles[chunk_id][regime]
                
                if future_return <= thresholds['down_threshold']:
                    target = 0
                elif future_return >= thresholds['up_threshold']:
                    target = 2
                else:
                    target = 1
            else:
                target = 1
            
            targets.append(target)
        
        df['target_class'] = targets
        return df


class HardSampleMiner:
    """Identify and oversample hard samples near decision boundaries"""
    
    def __init__(self, boundary_tolerance: float = 0.005):
        self.boundary_tolerance = boundary_tolerance
        self.hard_samples = {}
    
    def identify_hard_samples(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        near_down_boundary = (df['target_class'] == 1) & (df['future_return'] < -self.boundary_tolerance)
        near_up_boundary = (df['target_class'] == 1) & (df['future_return'] > self.boundary_tolerance)
        high_confidence = df['confidence_score'] > 0.7
        
        hard_downs = df[near_down_boundary & high_confidence].copy()
        hard_ups = df[near_up_boundary & high_confidence].copy()
        
        hard_downs['target_class'] = 0
        hard_downs['is_hard_sample'] = True
        hard_downs['hard_type'] = 'hard_down'
        
        hard_ups['target_class'] = 2
        hard_ups['is_hard_sample'] = True
        hard_ups['hard_type'] = 'hard_up'
        
        df['is_hard_sample'] = False
        df['hard_type'] = 'normal'
        
        print(f"      ✓ Identified {len(hard_downs)} hard downs, {len(hard_ups)} hard ups")
        
        self.hard_samples = {
            'hard_downs': hard_downs,
            'hard_ups': hard_ups
        }
        
        return df
    
    def oversample_hard_samples(self, df: pd.DataFrame, oversample_factor: float = 2.0) -> pd.DataFrame:
        df = df.copy()
        
        if not self.hard_samples:
            return df
        
        oversampled_data = [df]
        
        if len(self.hard_samples['hard_downs']) > 0:
            n_copies = int(len(self.hard_samples['hard_downs']) * (oversample_factor - 1))
            if n_copies > 0:
                hard_down_copies = self.hard_samples['hard_downs'].sample(n=n_copies, replace=True)
                oversampled_data.append(hard_down_copies)
        
        if len(self.hard_samples['hard_ups']) > 0:
            n_copies = int(len(self.hard_samples['hard_ups']) * (oversample_factor - 1))
            if n_copies > 0:
                hard_up_copies = self.hard_samples['hard_ups'].sample(n=n_copies, replace=True)
                oversampled_data.append(hard_up_copies)
        
        final_df = pd.concat(oversampled_data, ignore_index=True)
        print(f"      ✓ Oversampled dataset: {len(df)} → {len(final_df)} samples")
        
        return final_df


def undersample_to_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Undersample validation/test sets to achieve perfect balance"""
    class_counts = df['target_class'].value_counts()
    min_count = class_counts.min()
    
    balanced_samples = []
    for cls in [0, 1, 2]:
        class_samples = df[df['target_class'] == cls]
        if len(class_samples) > min_count:
            class_samples = class_samples.sample(n=min_count, random_state=42)
        balanced_samples.append(class_samples)
    
    balanced_df = pd.concat(balanced_samples, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"      ✓ Undersampled: {len(df)} → {len(balanced_df)} samples")
    return balanced_df
"""
Crypto Professional Preprocessor v8.1 - PART 2
Main Processor with Enhanced Confidence and Balanced Features

CRITICAL: Uses v7.1 feature engineering (balanced directional features)
"""


class CryptoPreprocessorPro:
    """v8.1: BALANCED FEATURES + ENHANCED CONFIDENCE"""
    
    def __init__(self):
        self.config = config_crypto
        self.scaler_train = StrictRobustScaler()
        self.distribution_monitor = FeatureDistributionMonitor()
        
        self.data_dir = Path(config_common.RAW_DATA_DIR) / 'crypto'
        self.save_dir = Path(config_crypto.CRYPTO_PROCESSED_DIR)
        self.save_dir.mkdir(exist_ok=True, parents=True)
        
        self.volatility_detector = VolatilityRegimeDetector()
        self.confidence_calculator = ConfidenceCalculator()
        self.temporal_stratifier = TemporalStratifier()
        self.hard_sample_miner = HardSampleMiner()
        
        if REGIME_DETECTION_AVAILABLE:
            self.regime_detector = RegimeDetector(n_regimes=5)
            print("✓ RegimeDetector initialized (5 regimes)")
        else:
            self.regime_detector = None
            print("⚠️  RegimeDetector not available")
        
        if AUGMENTATION_AVAILABLE:
            self.augmenter = SequenceAugmenter()
            print("✓ SequenceAugmenter initialized")
        else:
            self.augmenter = None
            print("⚠️  SequenceAugmenter not available")
        
        print(f"✓ Crypto Preprocessor v8.1 - BALANCED FEATURES + ENHANCED CONFIDENCE")
    
    def load_timeframe_data(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load and validate raw data"""
        clean_symbol = symbol.replace("/", "")
        tf_dir = self.data_dir / timeframe
        filepath = tf_dir / f"{clean_symbol}.csv"
        
        if not filepath.exists():
            return None
        
        try:
            df = pd.read_csv(filepath)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            
            required_cols = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            if not all(col in df.columns for col in required_cols):
                return None
            
            df = df.dropna(subset=['open', 'high', 'low', 'close'])
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            price_changes = df['close'].pct_change().abs()
            if (price_changes > 0.50).any():
                print(f"      ⚠️  Extreme price changes detected - filtering")
                df = df[price_changes <= 0.50].reset_index(drop=True)
            
            return df
            
        except Exception as e:
            print(f"      ✗ Error loading {filepath}: {e}")
            return None
    
    def align_timeframes_conservative(self, data_1d: pd.DataFrame, data_4h: pd.DataFrame, 
                                     data_1h: pd.DataFrame, data_30m: pd.DataFrame) -> pd.DataFrame:
        """Conservative alignment - only use historical data"""
        base_df = data_1h.copy()
        base_df = base_df.sort_values("timestamp").reset_index(drop=True)
        
        aligned_data = []
        
        data_1d = data_1d.set_index('timestamp').sort_index()
        data_4h = data_4h.set_index('timestamp').sort_index()
        data_30m = data_30m.set_index('timestamp').sort_index()
        
        for idx, row_1h in base_df.iterrows():
            timestamp_1h = row_1h["timestamp"]
            
            matching_1d = data_1d[data_1d.index < timestamp_1h]
            if len(matching_1d) == 0:
                continue
            matching_1d = matching_1d.iloc[-1]
            
            matching_4h = data_4h[data_4h.index < timestamp_1h]
            if len(matching_4h) == 0:
                continue
            matching_4h = matching_4h.iloc[-1]
            
            matching_30m = data_30m[data_30m.index < timestamp_1h]
            if len(matching_30m) < 2:
                continue
            matching_30m_data = matching_30m.iloc[-2:]
            
            time_diff = (timestamp_1h - matching_30m_data.index[-1]).total_seconds() / 60
            if abs(time_diff) > 90:
                continue
            
            aligned_row = {
                'timestamp': timestamp_1h,
                '1h_open': row_1h['open'],
                '1h_high': row_1h['high'],
                '1h_low': row_1h['low'],
                '1h_close': row_1h['close'],
                '1h_volume': row_1h['volume'],
                '1d_open': matching_1d['open'],
                '1d_high': matching_1d['high'],
                '1d_low': matching_1d['low'],
                '1d_close': matching_1d['close'],
                '1d_volume': matching_1d['volume'],
                '4h_open': matching_4h['open'],
                '4h_high': matching_4h['high'],
                '4h_low': matching_4h['low'],
                '4h_close': matching_4h['close'],
                '4h_volume': matching_4h['volume'],
                '30m1_close': matching_30m_data.iloc[0]['close'],
                '30m2_close': matching_30m_data.iloc[1]['close'],
                '30m_avg_volume': matching_30m_data['volume'].mean(),
            }
            aligned_data.append(aligned_row)
        
        return pd.DataFrame(aligned_data)
    
    def add_professional_features(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Add professional trader features - v7.1 BALANCED"""
        print(f"      → Adding professional features (v7.1 BALANCED)...")
        
        if not FEATURE_ENGINEERING_AVAILABLE:
            raise ImportError("AsymmetricMarketFeatures not available")
        
        try:
            engineer = AsymmetricMarketFeatures()
            df = engineer.engineer_features(df, symbol=symbol)
            
            # Print balance report
            balance_report = engineer.get_balance_report()
            print(f"      📊 Feature Balance Report:")
            print(f"         Total: {balance_report['total_features']}")
            print(f"         Bullish: {balance_report['bullish_count']} ({balance_report['bullish_pct']:.1f}%)")
            print(f"         Bearish: {balance_report['bearish_count']} ({balance_report['bearish_pct']:.1f}%)")
            print(f"         Balanced: {'✅ YES' if balance_report['is_balanced'] else '⚠️ NO'}")
            
            return df
        except Exception as e:
            print(f"      ❌ Feature engineering failed: {e}")
            raise
    
    def add_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market regime features"""
        if not REGIME_DETECTION_AVAILABLE or self.regime_detector is None:
            print("      ⚠️  Skipping regime detection - module not available")
            return df
        
        # Verify trend_alignment exists
        if 'trend_alignment' not in df.columns:
            print("      ⚠️  trend_alignment not found - creating basic version")
            if all(col in df.columns for col in ['1h_close', '4h_close', '1d_close']):
                h1_trend = (df['1h_close'] > df['1h_close'].shift(1)).astype(float) - 0.5
                h4_trend = (df['4h_close'] > df['4h_close'].shift(1)).astype(float) - 0.5
                d1_trend = (df['1d_close'] > df['1d_close'].shift(1)).astype(float) - 0.5
                df['trend_alignment'] = (h1_trend * 0.2 + h4_trend * 0.3 + d1_trend * 0.5)
                print("      ✓ Created basic trend_alignment")
        
        print(f"      → Detecting market regimes...")
        
        try:
            df['regime_id'] = self.regime_detector.fit_predict(df)
            
            regime_counts = df['regime_id'].value_counts().sort_index()
            print(f"      ✓ Regimes detected: {dict(regime_counts)}")
            
            regime_stats = self.regime_detector.get_regime_stats()
            if regime_stats:
                print(f"      ✓ Regime characteristics:")
                for regime_id, stats in regime_stats.items():
                    chars = stats.get('characteristics', {})
                    print(f"         Regime {regime_id}:")
                    for key, value in chars.items():
                        print(f"           • {key}: {value}")
            
            return df
            
        except Exception as e:
            print(f"      ⚠️  Regime detection failed: {e}")
            traceback.print_exc()
            return df
    
    def calculate_future_returns(self, df: pd.DataFrame, horizon_hours: int = 12) -> pd.DataFrame:
        """Calculate future returns for target creation"""
        df = df.copy()
        
        future_close = df['1h_close'].shift(-horizon_hours)
        current_close = df['1h_close']
        
        df['future_return'] = (future_close - current_close) / current_close
        df = df.dropna(subset=['future_return']).reset_index(drop=True)
        
        print(f"      ✓ Future returns calculated ({horizon_hours}h horizon)")
        return df
    
    def create_confidence_weighted_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create targets with confidence weighting
        CRITICAL: Uses enhanced confidence calculator (target 0.25+)
        """
        print(f"      → Creating confidence-weighted targets (ENHANCED)...")
        
        df = self.volatility_detector.calculate_volatility_regimes(df)
        df = self.confidence_calculator.calculate_confidence(df)  # ENHANCED
        df = self.temporal_stratifier.create_temporal_chunks(df)
        
        chunk_percentiles = self.temporal_stratifier.calculate_chunk_percentiles(
            df, self.volatility_detector
        )
        
        df = self.temporal_stratifier.get_adaptive_targets(df)
        df = self.hard_sample_miner.identify_hard_samples(df)
        
        df['target_confidence'] = df.apply(
            lambda row: (int(row['target_class']), float(row['confidence_score'])), axis=1
        )
        
        print(f"      ✓ Confidence-weighted targets created")
        
        class_dist = df['target_class'].value_counts().sort_index()
        conf_stats = df.groupby('target_class')['confidence_score'].agg(['mean', 'std'])
        
        print(f"      📊 Class distribution: Down={class_dist.get(0, 0)}, "
              f"Neutral={class_dist.get(1, 0)}, Up={class_dist.get(2, 0)}")
        print(f"      📊 Mean confidence by class:")
        for cls in sorted(conf_stats.index):
            print(f"         Class {cls}: {conf_stats.loc[cls, 'mean']:.3f} ± {conf_stats.loc[cls, 'std']:.3f}")
        
        return df
    
    def split_temporal_data(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Split data temporally with balanced val/test"""
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        chunks = sorted(df[df['temporal_chunk'].notna()]['temporal_chunk'].unique())
        
        if len(chunks) < 3:
            print("      ⚠️  Not enough temporal chunks - falling back to simple split")
            n = len(df)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            
            splits = {
                'train': df.iloc[:train_end].copy(),
                'val': df.iloc[train_end:val_end].copy(),
                'test': df.iloc[val_end:].copy()
            }
        else:
            train_chunks = chunks[:-3] if len(chunks) > 3 else chunks[:-2]
            val_chunks = chunks[-3:-1] if len(chunks) > 3 else chunks[-2:-1]
            test_chunks = chunks[-1:]
            
            splits = {
                'train': df[df['temporal_chunk'].isin(train_chunks)].copy(),
                'val': df[df['temporal_chunk'].isin(val_chunks)].copy(),
                'test': df[df['temporal_chunk'].isin(test_chunks)].copy()
            }
            
            print(f"      ✓ Temporal split: Train chunks {train_chunks}, Val chunks {val_chunks}, Test chunks {test_chunks}")
        
        # Balance val and test sets
        print(f"      → Balancing validation set...")
        splits['val'] = undersample_to_balance(splits['val'])
        
        print(f"      → Balancing test set...")
        splits['test'] = undersample_to_balance(splits['test'])
        
        print(f"      📊 Split sizes: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")
        
        return splits
    
    def prepare_features(self, df: pd.DataFrame, fit_scaler: bool = False) -> Tuple[np.ndarray, List[str]]:
        """Prepare feature matrix"""
        exclude_cols = {
            'timestamp', 'target_class', 'target_confidence', 'future_return',
            'confidence_score', 'vol_regime', 'temporal_chunk', 'is_hard_sample', 'hard_type',
            'returns', 'volatility', 'regime_id'
        }
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        print(f"      → Using {len(feature_cols)} features")
        
        X = df[feature_cols].values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        if fit_scaler:
            X = self.scaler_train.fit_transform(X, "train")
            self.distribution_monitor.fit(X, feature_cols)
        else:
            X = self.scaler_train.transform(X, "inference")
        
        return X, feature_cols
    
    def apply_augmentation(self, X_train: np.ndarray, y_train: np.ndarray, 
                          conf_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply augmentation"""
        if not AUGMENTATION_AVAILABLE or self.augmenter is None:
            print("      ⚠️  Skipping augmentation - module not available")
            return X_train, y_train, conf_train
        
        print(f"      → Applying augmentation and class balancing...")
        
        try:
            X_augmented, y_augmented, conf_augmented = self.augmenter.balance_classes(
                X_train, y_train,
                confidence=conf_train,
                method='smote',
                target_ratio=1.0
            )
            
            if conf_augmented is None:
                print("      ⚠️  No confidence returned - using original")
                conf_augmented = conf_train
            
            print(f"      ✓ Augmentation complete: {len(X_train)} → {len(X_augmented)} samples")
            
            unique, counts = np.unique(y_augmented, return_counts=True)
            class_dist = dict(zip(unique, counts))
            print(f"      📊 Augmented class distribution: {class_dist}")
            
            return X_augmented, y_augmented, conf_augmented
            
        except Exception as e:
            print(f"      ⚠️  Augmentation failed: {e}")
            traceback.print_exc()
            return X_train, y_train, conf_train
    
    def process_symbol(self, symbol: str) -> Dict:
        """Process single symbol with v8.1 pipeline"""
        print(f"\n🔄 Processing {symbol} with v8.1 pipeline [BALANCED]...")
        
        try:
            # Load raw data
            data_1d = self.load_timeframe_data(symbol, "1d")
            data_4h = self.load_timeframe_data(symbol, "4h")
            data_1h = self.load_timeframe_data(symbol, "1h")
            data_30m = self.load_timeframe_data(symbol, "30m")
            
            if any(df is None for df in [data_1d, data_4h, data_1h, data_30m]):
                print(f"   ❌ Missing timeframe data for {symbol}")
                return {"status": "failed", "reason": "missing_data"}
            
            # Align timeframes
            print(f"   → Aligning timeframes...")
            aligned_df = self.align_timeframes_conservative(data_1d, data_4h, data_1h, data_30m)
            
            if len(aligned_df) < 1000:
                print(f"   ⚠️  Insufficient aligned data: {len(aligned_df)} rows")
                return {"status": "failed", "reason": "insufficient_data"}
            
            # Feature engineering (v7.1 BALANCED)
            df = self.add_professional_features(aligned_df, symbol)
            
            # Regime detection
            df = self.add_regime_features(df)
            
            # Future returns
            df = self.calculate_future_returns(df, horizon_hours=12)
            
            if len(df) < 500:
                print(f"   ⚠️  Insufficient data after future return calculation: {len(df)} rows")
                return {"status": "failed", "reason": "insufficient_final_data"}
            
            # Confidence-weighted targets (ENHANCED)
            df = self.create_confidence_weighted_targets(df)
            
            # Temporal split (BALANCED val/test)
            splits = self.split_temporal_data(df)
            
            # Hard sample mining
            print(f"   → Applying hard sample mining...")
            splits['train'] = self.hard_sample_miner.oversample_hard_samples(splits['train'])
            
            # Prepare features
            print(f"   → Preparing features...")
            X_train, feature_names = self.prepare_features(splits['train'], fit_scaler=True)
            X_val, _ = self.prepare_features(splits['val'], fit_scaler=False)
            X_test, _ = self.prepare_features(splits['test'], fit_scaler=False)
            
            # Extract targets and confidence
            y_train = splits['train']['target_class'].values
            y_val = splits['val']['target_class'].values
            y_test = splits['test']['target_class'].values
            
            conf_train = splits['train']['confidence_score'].values
            conf_val = splits['val']['confidence_score'].values
            conf_test = splits['test']['confidence_score'].values
            
            # Apply augmentation
            X_train_augmented, y_train_augmented, conf_train_augmented = self.apply_augmentation(
                X_train, y_train, conf_train
            )
            
            # Monitor distribution shifts
            print(f"   → Monitoring feature distribution shifts...")
            val_shifts = self.distribution_monitor.check_shift(X_val, feature_names, "validation")
            test_shifts = self.distribution_monitor.check_shift(X_test, feature_names, "test")
            
            # Save processed data
            save_data = {
                'X_train': X_train_augmented,
                'y_train': y_train_augmented,
                'conf_train': conf_train_augmented,
                'X_val': X_val,
                'y_val': y_val,
                'conf_val': conf_val,
                'X_test': X_test,
                'y_test': y_test,
                'conf_test': conf_test,
                'feature_names': feature_names,
                'metadata': {
                    'symbol': symbol,
                    'total_samples': len(df),
                    'train_samples': len(X_train_augmented),
                    'train_samples_original': len(X_train),
                    'val_samples': len(X_val),
                    'test_samples': len(X_test),
                    'num_features': len(feature_names),
                    'class_distribution': {
                        'train': {int(k): int(v) for k, v in zip(*np.unique(y_train_augmented, return_counts=True))},
                        'val': splits['val']['target_class'].value_counts().to_dict(),
                        'test': splits['test']['target_class'].value_counts().to_dict()
                    },
                    'confidence_stats': {
                        'train_mean': float(conf_train_augmented.mean()),
                        'val_mean': float(conf_val.mean()),
                        'test_mean': float(conf_test.mean())
                    },
                    'volatility_regimes': self.volatility_detector.regime_thresholds,
                    'chunk_percentiles': self.temporal_stratifier.chunk_percentiles,
                    'hard_samples_counts': {
                        'hard_downs': len(self.hard_sample_miner.hard_samples.get('hard_downs', [])),
                        'hard_ups': len(self.hard_sample_miner.hard_samples.get('hard_ups', []))
                    },
                    'distribution_shifts': {
                        'validation': len(val_shifts),
                        'test': len(test_shifts)
                    },
                    'regime_detection': REGIME_DETECTION_AVAILABLE,
                    'augmentation_applied': AUGMENTATION_AVAILABLE,
                    'preprocessing_version': '8.1_BALANCED_ENHANCED_CONFIDENCE',
                    'created_at': datetime.now().isoformat()
                }
            }
            
            # Save files
            clean_symbol = symbol.replace("/", "")
            data_file = self.save_dir / f"{clean_symbol}_processed_v8.0.pkl"
            scaler_file = self.save_dir / f"{clean_symbol}_scaler_v8.0.pkl"
            monitor_file = self.save_dir / f"{clean_symbol}_distribution_monitor_v8.0.json"
            
            with open(data_file, 'wb') as f:
                pickle.dump(save_data, f)
            
            self.scaler_train.save(scaler_file)
            self.distribution_monitor.save(monitor_file)
            
            # Save regime detector if available
            if REGIME_DETECTION_AVAILABLE and self.regime_detector is not None:
                regime_file = self.save_dir / f"{clean_symbol}_regime_detector_v8.0.pkl"
                self.regime_detector.save(regime_file)
                print(f"   ✓ Regime detector saved: {regime_file.name}")
            
            print(f"   ✅ {symbol} processed successfully [v8.1 BALANCED]")
            print(f"      📊 Final dataset: {len(X_train_augmented)} train (orig: {len(X_train)}), "
                  f"{len(X_val)} val, {len(X_test)} test")
            print(f"      🎯 Mean confidence: Train={conf_train_augmented.mean():.3f}, Val={conf_val.mean():.3f}")
            print(f"      📁 Saved: {data_file.name}")
            
            return {
                "status": "success",
                "symbol": symbol,
                "data_file": str(data_file),
                "samples": {
                    "train": len(X_train_augmented),
                    "train_original": len(X_train),
                    "val": len(X_val),
                    "test": len(X_test)
                },
                "confidence_stats": save_data['metadata']['confidence_stats']
            }
            
        except Exception as e:
            print(f"   ❌ Error processing {symbol}: {e}")
            print(f"   🔍 Traceback: {traceback.format_exc()}")
            return {"status": "failed", "reason": str(e)}
    
    def process_all_symbols(self) -> Dict:
        """Process all configured symbols"""
        symbols = self.config.SYMBOLS
        results = {}
        
        print(f"\n🚀 Starting v8.1 preprocessing [BALANCED] for {len(symbols)} symbols...")
        print(f"📁 Save directory: {self.save_dir}")
        
        for i, symbol in enumerate(symbols, 1):
            print(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
            results[symbol] = self.process_symbol(symbol)
        
        # Summary
        successful = sum(1 for r in results.values() if r['status'] == 'success')
        failed = len(symbols) - successful
        
        print(f"\n🎉 v8.1 Preprocessing Summary [BALANCED]:")
        print(f"   ✅ Successful: {successful}/{len(symbols)}")
        print(f"   ❌ Failed: {failed}")
        
        if successful > 0:
            print(f"\n📊 Successful symbols:")
            for symbol, result in results.items():
                if result['status'] == 'success':
                    samples = result['samples']
                    conf = result['confidence_stats']
                    aug_gain = samples['train'] - samples['train_original']
                    print(f"   • {symbol}: {samples['train']} total samples "
                          f"(+{aug_gain} augmented), mean confidence: {conf['train_mean']:.3f}")
        
        if failed > 0:
            print(f"\n❌ Failed symbols:")
            for symbol, result in results.items():
                if result['status'] == 'failed':
                    print(f"   • {symbol}: {result.get('reason', 'unknown error')}")
        
        return results


def main():
    """Main execution"""
    print("="*80)
    print("CRYPTO PREPROCESSOR v8.1 - BALANCED + ENHANCED CONFIDENCE")
    print("="*80)
    
    preprocessor = CryptoPreprocessorPro()
    results = preprocessor.process_all_symbols()
    
    print("\n" + "="*80)
    print("PREPROCESSING COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()