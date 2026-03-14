"""
Crypto Feature Engineering v7.1 - DIRECTIONALLY BALANCED [CRITICAL FIX]
Based on diagnostic analysis showing directional bias

COMPLETE SCRIPT - All methods properly structured

CRITICAL FIXES:
✓ Force 50/50 bullish/bearish feature balance
✓ Add directional clarity features (not just confidence)
✓ Remove redundant trend features
✓ Strengthen neutral class signals
✓ Add bidirectional momentum features

ROOT CAUSE: Top 5 features were ALL trend-based → directional bias
SOLUTION: Balanced feature engineering with explicit neutral signals
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class AsymmetricMarketFeatures:
    """
    Professional crypto feature engineering v7.1 - DIRECTIONALLY BALANCED
    Forces 50/50 bullish/bearish split to prevent model bias
    """
    
    def __init__(self):
        # RESET lists on each init
        self.feature_names = []
        self.bullish_features = []
        self.bearish_features = []
        self.neutral_features = []
        self.directional_clarity_features = []  # NEW
        self.problematic_features = []
        
        # Computed features cache
        self._cached_vol_ma = {}
        self._cached_atr = {}
        
        # Balance tracking
        self.max_bullish = 15  # Hard limit
        self.max_bearish = 15  # Hard limit
        self.max_neutral = 20  # Slightly higher for context
    
    # ========================================================================
    # SAFE MATH OPERATIONS
    # ========================================================================
    
    @staticmethod
    def safe_divide(numerator, denominator, fill_value=0.0):
        """Safe division that preserves pandas index"""
        result = np.where(denominator != 0, numerator / denominator, fill_value)
        if isinstance(numerator, pd.Series):
            return pd.Series(result, index=numerator.index)
        elif isinstance(denominator, pd.Series):
            return pd.Series(result, index=denominator.index)
        else:
            return result
    
    @staticmethod
    def safe_log(x, fill_value=0.0):
        """Safe log that preserves pandas index"""
        result = np.where(x > 0, np.log(x), fill_value)
        if isinstance(x, pd.Series):
            return pd.Series(result, index=x.index)
        return result
    
    @staticmethod
    def safe_clip(series_or_array, min_val=None, max_val=None):
        """Safe clip that handles both Series and ndarray"""
        if isinstance(series_or_array, pd.Series):
            values = series_or_array.values
            index = series_or_array.index
        else:
            values = np.asarray(series_or_array)
            index = None
        
        if min_val is not None and max_val is not None:
            clipped = np.clip(values, min_val, max_val)
        elif min_val is not None:
            clipped = np.maximum(values, min_val)
        elif max_val is not None:
            clipped = np.minimum(values, max_val)
        else:
            clipped = values
        
        if index is not None:
            return pd.Series(clipped, index=index)
        else:
            return pd.Series(clipped)
    
    @staticmethod
    def ensure_series(data, index=None):
        """Convert ndarray to Series with index preservation"""
        if isinstance(data, pd.Series):
            return data
        elif index is not None:
            return pd.Series(data, index=index)
        else:
            return pd.Series(data)
    
    # ========================================================================
    # FOUNDATION FEATURES
    # ========================================================================
    
    def _add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic features - foundation for everything else"""
        for tf in ['1h', '4h', '1d']:
            required_cols = [f'{tf}_open', f'{tf}_high', f'{tf}_low', f'{tf}_close']
            if not all(col in df.columns for col in required_cols):
                continue
            
            o = df[f'{tf}_open']
            h = df[f'{tf}_high']
            l = df[f'{tf}_low']
            c = df[f'{tf}_close']
            
            # Basic metrics
            df[f'{tf}_return'] = self.safe_divide(c - o, o)
            df[f'{tf}_range'] = self.safe_divide(h - l, c)
            df[f'{tf}_body_ratio'] = self.safe_divide(np.abs(c - o), h - l)
        
        return df
    
    def _calculate_atr(self, df: pd.DataFrame, tf: str, period: int) -> pd.Series:
        """Calculate Average True Range - returns Series with caching"""
        cache_key = f'{tf}_atr_{period}'
        
        if cache_key in self._cached_atr:
            return self._cached_atr[cache_key]
        
        high = df[f'{tf}_high']
        low = df[f'{tf}_low']
        close_prev = df[f'{tf}_close'].shift(1)
        
        tr1 = high - low
        tr2 = np.abs(high - close_prev)
        tr3 = np.abs(low - close_prev)
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period, min_periods=max(1, period//2)).mean()
        
        self._cached_atr[cache_key] = atr
        return atr
    
    def _calculate_volume_ma(self, df: pd.DataFrame, tf: str = '1h', window: int = 24) -> pd.Series:
        """Calculate volume moving average with caching"""
        cache_key = f'{tf}_vol_ma_{window}'
        
        if cache_key not in self._cached_vol_ma:
            if f'{tf}_volume' in df.columns:
                vol_ma = df[f'{tf}_volume'].rolling(window, min_periods=window//2).mean()
                self._cached_vol_ma[cache_key] = vol_ma
            else:
                self._cached_vol_ma[cache_key] = None
        
        return self._cached_vol_ma[cache_key]
    
    def _safe_clv(self, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
        """Safe Close Location Value calculation"""
        numerator = (close - low) - (high - close)
        denominator = high - low
        clv = self.safe_divide(numerator, denominator, fill_value=0.0)
        return clv
    
    def _can_add_bullish(self) -> bool:
        """Check if we can add more bullish features"""
        return len(self.bullish_features) < self.max_bullish
    
    def _can_add_bearish(self) -> bool:
        """Check if we can add more bearish features"""
        return len(self.bearish_features) < self.max_bearish
    
    def _can_add_neutral(self) -> bool:
        """Check if we can add more neutral features"""
        return len(self.neutral_features) < self.max_neutral
    
    # ========================================================================
    # A. DIRECTIONAL FEATURE SETS (BALANCED) - CRITICAL FIX
    # ========================================================================
    
    def add_directional_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        CRITICAL FIX: Strictly balanced bullish/bearish features
        MAX 15 BULLISH + 15 BEARISH to prevent directional bias
        """
        print("      → Directional features (STRICTLY BALANCED)...")
        
        vol_ma = self._calculate_volume_ma(df, '1h', 24)
        
        # --- BULLISH SIGNALS (MAX 15) ---
        
        # 1. Volume on breakout UP
        if self._can_add_bullish() and all(col in df.columns for col in ['1h_high', '1h_volume']) and vol_ma is not None:
            past_10_high = df['1h_high'].rolling(10, min_periods=5).max().shift(1)
            breakout_high = df['1h_high'] > past_10_high
            vol_surge = self.safe_divide(df['1h_volume'], vol_ma)
            result = np.where(breakout_high, vol_surge, 0)
            df['volume_on_breakout_up'] = self.ensure_series(result, index=df.index)
            self.bullish_features.append('volume_on_breakout_up')
        
        # 2. Accumulation volume
        if self._can_add_bullish() and '1h_volume' in df.columns and all(col in df.columns for col in ['1h_high', '1h_low', '1h_close']):
            clv = self._safe_clv(df['1h_high'], df['1h_low'], df['1h_close'])
            clv_positive = self.safe_clip(clv, min_val=0)
            accumulation = (clv_positive * df['1h_volume']).rolling(24, min_periods=12).sum()
            vol_total = df['1h_volume'].rolling(24, min_periods=12).sum()
            df['accumulation_volume'] = self.safe_divide(accumulation, vol_total)
            self.bullish_features.append('accumulation_volume')
        
        # 3. Support bounce strength
        if self._can_add_bullish() and all(col in df.columns for col in ['4h_low', '1h_close', '1h_volume']) and vol_ma is not None:
            support = df['4h_low'].rolling(20, min_periods=10).min()
            dist_to_support = self.safe_divide(df['1h_close'] - support, support)
            near_support = ((dist_to_support >= -0.02) & (dist_to_support <= 0.03)).astype(int)
            vol_surge = self.safe_divide(df['1h_volume'], vol_ma)
            df['support_bounce_strength'] = near_support * vol_surge
            self.bullish_features.append('support_bounce_strength')
        
        # 4. Bullish momentum (1h)
        if self._can_add_bullish() and '1h_close' in df.columns:
            mom_3h = self.safe_divide(df['1h_close'] - df['1h_close'].shift(3), df['1h_close'].shift(3))
            mom_positive = self.safe_clip(mom_3h, min_val=0)
            df['bullish_momentum_1h'] = mom_positive
            self.bullish_features.append('bullish_momentum_1h')
        
        # 5. Bullish momentum (4h)
        if self._can_add_bullish() and '4h_close' in df.columns:
            mom_12h = self.safe_divide(df['4h_close'] - df['4h_close'].shift(3), df['4h_close'].shift(3))
            mom_positive = self.safe_clip(mom_12h, min_val=0)
            df['bullish_momentum_4h'] = mom_positive
            self.bullish_features.append('bullish_momentum_4h')
        
        # 6. Higher highs pattern
        if self._can_add_bullish() and '1h_high' in df.columns:
            hh = (df['1h_high'] > df['1h_high'].shift(1)) & (df['1h_high'].shift(1) > df['1h_high'].shift(2))
            df['higher_highs'] = hh.astype(float)
            self.bullish_features.append('higher_highs')
        
        # 7. Bullish body strength
        if self._can_add_bullish() and all(col in df.columns for col in ['1h_open', '1h_close', '1h_high', '1h_low']):
            bullish_candle = (df['1h_close'] > df['1h_open']).astype(float)
            body_size = self.safe_divide(df['1h_close'] - df['1h_open'], df['1h_high'] - df['1h_low'])
            df['bullish_body_strength'] = bullish_candle * body_size
            self.bullish_features.append('bullish_body_strength')
        
        # 8. Positive volume delta
        if self._can_add_bullish() and '1h_volume' in df.columns and '1h_close' in df.columns:
            price_up = (df['1h_close'] > df['1h_close'].shift(1)).astype(float)
            vol_ratio = df['1h_volume'] / df['1h_volume'].rolling(20, min_periods=10).mean()
            df['positive_volume_delta'] = price_up * vol_ratio
            self.bullish_features.append('positive_volume_delta')
        
        # --- BEARISH SIGNALS (MAX 15) - MIRROR OF BULLISH ---
        
        # 1. Volume on breakdown
        if self._can_add_bearish() and all(col in df.columns for col in ['1h_low', '1h_volume']) and vol_ma is not None:
            past_10_low = df['1h_low'].rolling(10, min_periods=5).min().shift(1)
            breakdown_low = df['1h_low'] < past_10_low
            vol_surge = self.safe_divide(df['1h_volume'], vol_ma)
            result = np.where(breakdown_low, vol_surge, 0)
            df['volume_on_breakdown'] = self.ensure_series(result, index=df.index)
            self.bearish_features.append('volume_on_breakdown')
        
        # 2. Distribution patterns
        if self._can_add_bearish() and '1h_volume' in df.columns and all(col in df.columns for col in ['1h_high', '1h_low', '1h_close']):
            clv = self._safe_clv(df['1h_high'], df['1h_low'], df['1h_close'])
            clv_negative = self.safe_clip(clv, max_val=0)
            clv_negative_abs = clv_negative.abs()
            distribution = (clv_negative_abs * df['1h_volume']).rolling(24, min_periods=12).sum()
            vol_total = df['1h_volume'].rolling(24, min_periods=12).sum()
            df['distribution_patterns'] = self.safe_divide(distribution, vol_total)
            self.bearish_features.append('distribution_patterns')
        
        # 3. Resistance rejection strength
        if self._can_add_bearish() and all(col in df.columns for col in ['4h_high', '1h_high', '1h_close', '1h_volume']) and vol_ma is not None:
            resistance = df['4h_high'].rolling(20, min_periods=10).max()
            rejection = ((df['1h_high'] > resistance) & (df['1h_close'] < resistance)).astype(int)
            vol_surge = self.safe_divide(df['1h_volume'], vol_ma)
            df['resistance_rejection_strength'] = rejection * vol_surge
            self.bearish_features.append('resistance_rejection_strength')
        
        # 4. Bearish momentum (1h)
        if self._can_add_bearish() and '1h_close' in df.columns:
            mom_3h = self.safe_divide(df['1h_close'] - df['1h_close'].shift(3), df['1h_close'].shift(3))
            mom_negative = self.safe_clip(mom_3h, max_val=0).abs()
            df['bearish_momentum_1h'] = mom_negative
            self.bearish_features.append('bearish_momentum_1h')
        
        # 5. Bearish momentum (4h)
        if self._can_add_bearish() and '4h_close' in df.columns:
            mom_12h = self.safe_divide(df['4h_close'] - df['4h_close'].shift(3), df['4h_close'].shift(3))
            mom_negative = self.safe_clip(mom_12h, max_val=0).abs()
            df['bearish_momentum_4h'] = mom_negative
            self.bearish_features.append('bearish_momentum_4h')
        
        # 6. Lower lows pattern
        if self._can_add_bearish() and '1h_low' in df.columns:
            ll = (df['1h_low'] < df['1h_low'].shift(1)) & (df['1h_low'].shift(1) < df['1h_low'].shift(2))
            df['lower_lows'] = ll.astype(float)
            self.bearish_features.append('lower_lows')
        
        # 7. Bearish body strength
        if self._can_add_bearish() and all(col in df.columns for col in ['1h_open', '1h_close', '1h_high', '1h_low']):
            bearish_candle = (df['1h_close'] < df['1h_open']).astype(float)
            body_size = self.safe_divide(df['1h_open'] - df['1h_close'], df['1h_high'] - df['1h_low'])
            df['bearish_body_strength'] = bearish_candle * body_size
            self.bearish_features.append('bearish_body_strength')
        
        # 8. Negative volume delta
        if self._can_add_bearish() and '1h_volume' in df.columns and '1h_close' in df.columns:
            price_down = (df['1h_close'] < df['1h_close'].shift(1)).astype(float)
            vol_ratio = df['1h_volume'] / df['1h_volume'].rolling(20, min_periods=10).mean()
            df['negative_volume_delta'] = price_down * vol_ratio
            self.bearish_features.append('negative_volume_delta')
        
        print(f"        ✓ Created {len(self.bullish_features)} bullish signals (max {self.max_bullish})")
        print(f"        ✓ Created {len(self.bearish_features)} bearish signals (max {self.max_bearish})")
        
        # CRITICAL: Verify balance
        if abs(len(self.bullish_features) - len(self.bearish_features)) > 2:
            print(f"        ⚠️  WARNING: Bullish/Bearish imbalance detected!")
        
        return df
    
    """
Crypto Feature Engineering v7.1 - PART 2 (CONTINUATION)
This file continues the AsymmetricMarketFeatures class from Part 1

INSTRUCTIONS:
1. Append this code to Part 1 (before the final class closing)
2. OR import and use the methods independently
3. Maintain proper indentation (all methods should be inside the class)
"""

    # ========================================================================
    # B. DIRECTIONAL CLARITY FEATURES (NEW) - CRITICAL FOR NEUTRAL CLASS
    # ========================================================================
    
    def add_directional_clarity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        NEW: Features that explicitly measure directional ambiguity
        HIGH clarity = strong trend (class 0 or 2)
        LOW clarity = choppy/neutral (class 1)
        """
        print("      → Directional clarity features (NEW)...")
        
        # 1. Bullish vs Bearish feature disagreement
        if len(self.bullish_features) > 0 and len(self.bearish_features) > 0:
            bullish_cols = [f for f in self.bullish_features if f in df.columns]
            bearish_cols = [f for f in self.bearish_features if f in df.columns]
            
            if len(bullish_cols) > 0 and len(bearish_cols) > 0:
                # Normalize to 0-1
                bullish_normalized = df[bullish_cols].apply(
                    lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x,
                    axis=0
                ).fillna(0)
                
                bearish_normalized = df[bearish_cols].apply(
                    lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x,
                    axis=0
                ).fillna(0)
                
                bullish_score = bullish_normalized.mean(axis=1)
                bearish_score = bearish_normalized.mean(axis=1)
                
                # Clarity = absolute difference (HIGH = clear direction, LOW = neutral)
                df['directional_clarity'] = np.abs(bullish_score - bearish_score)
                self.directional_clarity_features.append('directional_clarity')
                
                # Directional bias (positive = bullish, negative = bearish)
                df['directional_bias'] = bullish_score - bearish_score
                self.directional_clarity_features.append('directional_bias')
        
        # 2. Trend consistency across timeframes
        if all(f'{tf}_close' in df.columns for tf in ['1h', '4h', '1d']):
            h1_mom = df['1h_close'].pct_change(3)
            h4_mom = df['4h_close'].pct_change(1)
            d1_mom = df['1d_close'].pct_change(1)
            
            # Sign agreement (all positive or all negative = high clarity)
            same_sign_1h_4h = ((h1_mom > 0) == (h4_mom > 0)).astype(int)
            same_sign_4h_1d = ((h4_mom > 0) == (d1_mom > 0)).astype(int)
            
            df['trend_consistency'] = (same_sign_1h_4h + same_sign_4h_1d) / 2
            self.directional_clarity_features.append('trend_consistency')
        
        # 3. Volatility-adjusted momentum (low vol + low mom = choppy = neutral)
        if '1h_close' in df.columns and '1h_atr' in df.columns:
            mom = df['1h_close'].pct_change(3).abs()
            vol = df['1h_atr'] / df['1h_close']
            
            # Choppiness = low momentum relative to volatility
            df['choppiness_index'] = 1 - self.safe_divide(mom, vol, fill_value=0)
            df['choppiness_index'] = self.safe_clip(df['choppiness_index'], min_val=0, max_val=1)
            self.neutral_features.append('choppiness_index')
        
        # 4. Range compression (tight range = neutral)
        if all(col in df.columns for col in ['1h_high', '1h_low', '1h_close']):
            current_range = df['1h_high'] - df['1h_low']
            avg_range = current_range.rolling(24, min_periods=12).mean()
            df['range_compression'] = 1 - self.safe_divide(current_range, avg_range, fill_value=1)
            df['range_compression'] = self.safe_clip(df['range_compression'], min_val=0, max_val=1)
            self.neutral_features.append('range_compression')
        
        # 5. Sideways movement indicator
        if '1h_close' in df.columns:
            price_change = df['1h_close'].pct_change(10).abs()
            df['sideways_movement'] = 1 / (1 + price_change * 100)  # Sigmoid-like transform
            self.neutral_features.append('sideways_movement')
        
        print(f"        ✓ Created {len(self.directional_clarity_features)} clarity features")
        print(f"        ✓ Created {len(self.neutral_features)} neutral-specific features")
        
        return df
    
    # ========================================================================
    # C. MINIMAL CONTEXT FEATURES (NO TREND BIAS)
    # ========================================================================
    
    def add_minimal_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Minimal context features WITHOUT trend bias
        NO trend_strength, NO trend_with_decay (these dominated before)
        """
        print("      → Minimal context features (NO TREND BIAS)...")
        
        # 1. Volatility regime only
        if '1h_atr' in df.columns and self._can_add_neutral():
            atr = df['1h_atr']
            atr_percentile = atr.rolling(168, min_periods=50).apply(
                lambda x: (x < x.iloc[-1]).sum() / len(x) if len(x) >= 10 else 0.5,
                raw=False
            )
            df['vol_regime'] = pd.cut(
                atr_percentile,
                bins=[0, 0.25, 0.5, 0.75, 1.0],
                labels=[0, 1, 2, 3]
            ).astype(float)
            self.neutral_features.append('vol_regime')
        
        # 2. Volume regime (not directional)
        vol_ma = self._calculate_volume_ma(df, '1h', 24)
        if vol_ma is not None and self._can_add_neutral():
            vol_surge = self.safe_divide(df['1h_volume'], vol_ma)
            df['volume_regime'] = pd.cut(
                vol_surge,
                bins=[0, 0.8, 1.2, 2.0, np.inf],
                labels=[0, 1, 2, 3]
            ).astype(float)
            self.neutral_features.append('volume_regime')
        
        # 3. Range expansion (neutral metric)
        if all(col in df.columns for col in ['1h_high', '1h_low']) and self._can_add_neutral():
            current_range = df['1h_high'] - df['1h_low']
            avg_range = current_range.rolling(24, min_periods=12).mean()
            df['range_expansion_ratio'] = self.safe_divide(current_range, avg_range)
            self.neutral_features.append('range_expansion_ratio')
        
        # 4. Price distance from moving average (absolute, not directional)
        if '1h_close' in df.columns and self._can_add_neutral():
            ma_20 = df['1h_close'].rolling(20, min_periods=10).mean()
            dist_from_ma = self.safe_divide((df['1h_close'] - ma_20).abs(), ma_20)
            df['price_ma_distance'] = dist_from_ma
            self.neutral_features.append('price_ma_distance')
        
        print(f"        ✓ Created {len(self.neutral_features)} context features (max {self.max_neutral})")
        
        return df
    
    # ========================================================================
    # FEATURE QUALITY & BALANCE ENFORCEMENT
    # ========================================================================
    
    def enforce_directional_balance(self) -> List[str]:
        """
        CRITICAL: Force exact 50/50 bullish/bearish balance
        Remove excess from larger group
        """
        print("      → Enforcing directional balance...")
        
        n_bullish = len(self.bullish_features)
        n_bearish = len(self.bearish_features)
        
        removed = []
        
        if n_bullish > n_bearish:
            excess = n_bullish - n_bearish
            to_remove = self.bullish_features[-excess:]  # Remove last added
            removed.extend(to_remove)
            self.bullish_features = self.bullish_features[:-excess]
            print(f"        ⚠ Removed {excess} excess bullish features")
        
        elif n_bearish > n_bullish:
            excess = n_bearish - n_bullish
            to_remove = self.bearish_features[-excess:]
            removed.extend(to_remove)
            self.bearish_features = self.bearish_features[:-excess]
            print(f"        ⚠ Removed {excess} excess bearish features")
        
        print(f"        ✓ Final balance: {len(self.bullish_features)} bullish, {len(self.bearish_features)} bearish")
        
        return removed
    
    def check_feature_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check and fix problematic features"""
        print("      → Checking feature quality...")
        
        problematic = []
        total_rows = len(df)
        
        for feat in self.feature_names:
            if feat not in df.columns:
                problematic.append(f"{feat} (missing)")
                continue
            
            series = df[feat]
            
            # Check: Too many NaNs
            nan_pct = series.isna().sum() / total_rows
            if nan_pct > 0.1:
                problematic.append(f"{feat} (NaN: {nan_pct:.1%})")
                continue
            
            # Check: Constant
            if series.nunique() <= 1:
                problematic.append(f"{feat} (constant)")
                continue
            
            # Check: Mostly zeros
            zero_pct = (series == 0).sum() / total_rows
            if zero_pct > 0.95:
                problematic.append(f"{feat} (mostly zeros: {zero_pct:.1%})")
                continue
            
            # Fix infinite values
            if np.isinf(series).any():
                df[feat] = series.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0)
        
        if problematic:
            print(f"        ⚠ Found {len(problematic)} problematic features")
            problematic_names = [p.split(' ')[0] for p in problematic]
            self.feature_names = [f for f in self.feature_names if f not in problematic_names]
            self.bullish_features = [f for f in self.bullish_features if f not in problematic_names]
            self.bearish_features = [f for f in self.bearish_features if f not in problematic_names]
            self.neutral_features = [f for f in self.neutral_features if f not in problematic_names]
            self.directional_clarity_features = [f for f in self.directional_clarity_features if f not in problematic_names]
            self.problematic_features = problematic
        else:
            print(f"        ✓ All features passed quality checks")
        
        return df
    
    # ========================================================================
    # MAIN PIPELINE
    # ========================================================================
    
    def engineer_features(self, df: pd.DataFrame, symbol: str = "UNKNOWN") -> pd.DataFrame:
        """Main feature engineering pipeline v7.1 - DIRECTIONALLY BALANCED"""
        print(f"\n{'='*70}")
        print(f"   Engineering features v7.1 BALANCED for {symbol}")
        print(f"{'='*70}")
        
        # RESET caches
        self._cached_vol_ma = {}
        self._cached_atr = {}
        
        # Step 1: Foundation
        print("   [1/7] Adding basic features...")
        df = self._add_basic_features(df)
        
        # Step 2: ATR calculation (required for many features)
        print("   [2/7] Calculating ATR...")
        for tf in ['1h', '4h', '1d']:
            if all(col in df.columns for col in [f'{tf}_high', f'{tf}_low', f'{tf}_close']):
                df[f'{tf}_atr'] = self._calculate_atr(df, tf, 14)
        
        # Step 3: BALANCED directional features (CRITICAL)
        print("   [3/7] Adding directional features (STRICTLY BALANCED)...")
        df = self.add_directional_features(df)
        
        # Step 4: Directional clarity features (NEW - helps neutral class)
        print("   [4/7] Adding directional clarity features...")
        df = self.add_directional_clarity_features(df)
        
        # Step 5: Minimal context (NO trend bias)
        print("   [5/7] Adding context features (NO TREND BIAS)...")
        df = self.add_minimal_context_features(df)
        
        # Step 6: Collect feature names
        print("   [6/7] Collecting feature names...")
        all_features = (
            self.bullish_features + 
            self.bearish_features + 
            self.neutral_features +
            self.directional_clarity_features
        )
        self.feature_names = list(dict.fromkeys(all_features))
        
        # Step 7: ENFORCE balance
        print("   [7/7] Enforcing balance and quality checks...")
        removed = self.enforce_directional_balance()
        if removed:
            # Remove from DataFrame and feature list
            df = df.drop(columns=[col for col in removed if col in df.columns], errors='ignore')
            self.feature_names = [f for f in self.feature_names if f not in removed]
        
        # Quality check
        df = self.check_feature_quality(df)
        
        # Final statistics
        print(f"\n{'='*70}")
        print(f"   FEATURE ENGINEERING COMPLETE")
        print(f"{'='*70}")
        print(f"   Total features: {len(self.feature_names)}")
        print(f"   - Bullish signals: {len(self.bullish_features)}")
        print(f"   - Bearish signals: {len(self.bearish_features)}")
        print(f"   - Neutral/context: {len(self.neutral_features)}")
        print(f"   - Clarity metrics: {len(self.directional_clarity_features)}")
        
        # CRITICAL: Verify final balance
        bull_count = len(self.bullish_features)
        bear_count = len(self.bearish_features)
        
        if bull_count == bear_count:
            print(f"\n   ✅ PERFECT BALANCE: {bull_count} bullish = {bear_count} bearish")
        else:
            print(f"\n   ⚠️  IMBALANCE: {bull_count} bullish vs {bear_count} bearish")
        
        # Print feature breakdown
        directional_pct = ((bull_count + bear_count) / len(self.feature_names)) * 100 if len(self.feature_names) > 0 else 0
        print(f"   📊 Directional features: {directional_pct:.1f}% of total")
        print(f"{'='*70}\n")
        
        return df
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def get_feature_list(self) -> List[str]:
        """Return list of engineered feature names"""
        return self.feature_names
    
    def get_feature_categories(self) -> Dict[str, List[str]]:
        """Return features organized by category"""
        return {
            'bullish_signals': self.bullish_features,
            'bearish_signals': self.bearish_features,
            'neutral_features': self.neutral_features,
            'directional_clarity': self.directional_clarity_features
        }
    
    def get_balance_report(self) -> Dict:
        """Get detailed balance report"""
        total = len(self.feature_names)
        
        return {
            'total_features': total,
            'bullish_count': len(self.bullish_features),
            'bearish_count': len(self.bearish_features),
            'neutral_count': len(self.neutral_features),
            'clarity_count': len(self.directional_clarity_features),
            'bullish_pct': (len(self.bullish_features) / total * 100) if total > 0 else 0,
            'bearish_pct': (len(self.bearish_features) / total * 100) if total > 0 else 0,
            'is_balanced': len(self.bullish_features) == len(self.bearish_features),
            'balance_ratio': len(self.bullish_features) / len(self.bearish_features) if len(self.bearish_features) > 0 else 0
        }
    
    def print_balance_report(self):
        """Print detailed balance report"""
        report = self.get_balance_report()
        
        print(f"\n{'='*70}")
        print(f"   FEATURE BALANCE REPORT")
        print(f"{'='*70}")
        print(f"   Total features: {report['total_features']}")
        print(f"   Bullish signals: {report['bullish_count']} ({report['bullish_pct']:.1f}%)")
        print(f"   Bearish signals: {report['bearish_count']} ({report['bearish_pct']:.1f}%)")
        print(f"   Neutral/context: {report['neutral_count']}")
        print(f"   Clarity metrics: {report['clarity_count']}")
        print(f"   Balance ratio: {report['balance_ratio']:.2f}")
        print(f"   Is balanced: {'✅ YES' if report['is_balanced'] else '❌ NO'}")
        print(f"{'='*70}\n")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    
    # Example: Create sample data
    np.random.seed(42)
    n = 1000
    
    # Create sample multi-timeframe data
    dates = pd.date_range(start='2024-01-01', periods=n, freq='1h')
    
    sample_df = pd.DataFrame({
        '1h_open': 40000 + np.random.randn(n).cumsum() * 100,
        '1h_high': 40000 + np.random.randn(n).cumsum() * 100 + 50,
        '1h_low': 40000 + np.random.randn(n).cumsum() * 100 - 50,
        '1h_close': 40000 + np.random.randn(n).cumsum() * 100,
        '1h_volume': np.random.uniform(1000, 5000, n),
        '4h_open': 40000 + np.random.randn(n).cumsum() * 100,
        '4h_high': 40000 + np.random.randn(n).cumsum() * 100 + 100,
        '4h_low': 40000 + np.random.randn(n).cumsum() * 100 - 100,
        '4h_close': 40000 + np.random.randn(n).cumsum() * 100,
        '1d_open': 40000 + np.random.randn(n).cumsum() * 100,
        '1d_high': 40000 + np.random.randn(n).cumsum() * 100 + 200,
        '1d_low': 40000 + np.random.randn(n).cumsum() * 100 - 200,
        '1d_close': 40000 + np.random.randn(n).cumsum() * 100,
    }, index=dates)
    
    # Initialize feature engineer
    feature_engineer = AsymmetricMarketFeatures()
    
    # Engineer features
    df_with_features = feature_engineer.engineer_features(sample_df, symbol="BTC/USDT")
    
    # Print balance report
    feature_engineer.print_balance_report()
    
    # Get feature lists
    feature_categories = feature_engineer.get_feature_categories()
    
    print("\nBullish Features:")
    for feat in feature_categories['bullish_signals']:
        print(f"  - {feat}")
    
    print("\nBearish Features:")
    for feat in feature_categories['bearish_signals']:
        print(f"  - {feat}")
    
    print("\nDirectional Clarity Features:")
    for feat in feature_categories['directional_clarity']:
        print(f"  - {feat}")
    
    print("\nNeutral Features:")
    for feat in feature_categories['neutral_features']:
        print(f"  - {feat}")
    
    print(f"\nFinal DataFrame shape: {df_with_features.shape}")
    print(f"Feature columns: {len(feature_engineer.get_feature_list())}")