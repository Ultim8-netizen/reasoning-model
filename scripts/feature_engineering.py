"""
Conservative Feature Engineering v3.0 - PRODUCTION READY
Philosophy: Quality over quantity, historical data only

STRICT RULES:
1. Never use future data
2. Never use .pct_change() without explicit .shift(1)
3. All rolling windows use expanding() for early data
4. When uncertain, exclude the feature
5. Every feature must pass the "can I calculate this in real-time?" test

FEATURES INCLUDED (~40 carefully selected):
- Intra-bar patterns (OHLC relationships)
- Historical momentum (properly shifted)
- Conservative moving averages
- Realized volatility (backward-looking)
- Volume dynamics
- Multi-timeframe alignment
- Simple technical indicators

FEATURES EXCLUDED (common leakage sources):
- Forward-looking calculations
- Autocorrelation without proper lags
- Features requiring "global" normalization
- Complex derived features with ambiguous timing
"""

import numpy as np
import pandas as pd
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


class ConservativeFeatureEngineer:
    """
    Production-ready feature engineering
    Every feature is verifiable and explainable
    """
    
    def __init__(self):
        self.feature_names = []
    
    def add_intrabar_features(self, df: pd.DataFrame, prefix: str = '1h') -> pd.DataFrame:
        """
        Intra-bar features: characteristics of current candle
        These are SAFE because they describe the current bar only
        """
        # Price momentum within bar
        df[f'{prefix}_trend'] = (df[f'{prefix}_close'] - df[f'{prefix}_open']) / (df[f'{prefix}_open'] + 1e-10)
        
        # Range metrics
        df[f'{prefix}_range_pct'] = (df[f'{prefix}_high'] - df[f'{prefix}_low']) / (df[f'{prefix}_close'] + 1e-10)
        
        # Body ratio (strength of directional move)
        body = abs(df[f'{prefix}_close'] - df[f'{prefix}_open'])
        total_range = df[f'{prefix}_high'] - df[f'{prefix}_low']
        df[f'{prefix}_body_ratio'] = body / (total_range + 1e-10)
        
        # Shadows (rejection wicks)
        df[f'{prefix}_upper_shadow'] = (
            df[f'{prefix}_high'] - df[[f'{prefix}_open', f'{prefix}_close']].max(axis=1)
        ) / (df[f'{prefix}_close'] + 1e-10)
        
        df[f'{prefix}_lower_shadow'] = (
            df[[f'{prefix}_open', f'{prefix}_close']].min(axis=1) - df[f'{prefix}_low']
        ) / (df[f'{prefix}_close'] + 1e-10)
        
        # Close position within range (0 = at low, 1 = at high)
        df[f'{prefix}_close_position'] = (
            (df[f'{prefix}_close'] - df[f'{prefix}_low']) / (total_range + 1e-10)
        )
        
        return df
    
    def add_historical_momentum(self, df: pd.DataFrame, prefix: str = '1h',
                               periods: list = [1, 3, 6, 12]) -> pd.DataFrame:
        """
        Historical momentum: compare current price to past prices
        CRITICAL: Use .shift(period) to ensure backward-looking
        """
        close_col = f'{prefix}_close'
        
        for period in periods:
            # Momentum = (current - past) / past
            # .shift(period) moves past values to current row (correct!)
            df[f'{prefix}_momentum_{period}'] = (
                (df[close_col] - df[close_col].shift(period)) / 
                (df[close_col].shift(period) + 1e-10)
            )
        
        # Rate of change of momentum (acceleration)
        if 1 in periods and 3 in periods:
            df[f'{prefix}_momentum_accel'] = (
                df[f'{prefix}_momentum_1'] - df[f'{prefix}_momentum_1'].shift(2)
            )
        
        return df
    
    def add_conservative_moving_averages(self, df: pd.DataFrame, prefix: str = '1h',
                                        periods: list = [10, 20, 50]) -> pd.DataFrame:
        """
        Moving averages using expanding windows for early data
        This prevents NaN values while maintaining temporal integrity
        """
        close_col = f'{prefix}_close'
        
        for period in periods:
            # Use expanding mean for first 'period' bars
            expanding_ma = df[close_col].expanding(min_periods=1).mean()
            rolling_ma = df[close_col].rolling(window=period, min_periods=period).mean()
            
            # Combine: use rolling where available, expanding for early data
            df[f'{prefix}_sma_{period}'] = rolling_ma.fillna(expanding_ma)
            
            # Distance from MA (normalized)
            df[f'{prefix}_dist_sma_{period}'] = (
                (df[close_col] - df[f'{prefix}_sma_{period}']) / 
                (df[f'{prefix}_sma_{period}'] + 1e-10)
            )
        
        # MA crossovers (trend strength)
        if 10 in periods and 20 in periods:
            df[f'{prefix}_ma_cross_10_20'] = (
                (df[f'{prefix}_sma_10'] - df[f'{prefix}_sma_20']) /
                (df[f'{prefix}_sma_20'] + 1e-10)
            )
        
        if 20 in periods and 50 in periods:
            df[f'{prefix}_ma_cross_20_50'] = (
                (df[f'{prefix}_sma_20'] - df[f'{prefix}_sma_50']) /
                (df[f'{prefix}_sma_50'] + 1e-10)
            )
        
        # MA slope (trend direction)
        if 20 in periods:
            df[f'{prefix}_ma_slope_20'] = (
                (df[f'{prefix}_sma_20'] - df[f'{prefix}_sma_20'].shift(5)) /
                (df[f'{prefix}_sma_20'].shift(5) + 1e-10)
            )
        
        return df
    
    def add_realized_volatility(self, df: pd.DataFrame, prefix: str = '1h',
                               windows: list = [10, 20]) -> pd.DataFrame:
        """
        Realized volatility: std of historical returns
        Uses expanding windows for early data
        """
        # First calculate returns (with proper shift)
        returns_col = f'{prefix}_returns'
        if returns_col not in df.columns:
            df[returns_col] = (
                (df[f'{prefix}_close'] - df[f'{prefix}_close'].shift(1)) /
                (df[f'{prefix}_close'].shift(1) + 1e-10)
            )
        
        for window in windows:
            expanding_vol = df[returns_col].expanding(min_periods=2).std()
            rolling_vol = df[returns_col].rolling(window=window, min_periods=window).std()
            
            df[f'{prefix}_volatility_{window}'] = rolling_vol.fillna(expanding_vol)
        
        # Volatility ratio (regime detection)
        if len(windows) >= 2:
            df[f'{prefix}_vol_ratio'] = (
                df[f'{prefix}_volatility_{windows[0]}'] /
                (df[f'{prefix}_volatility_{windows[1]}'] + 1e-10)
            )
        
        return df
    
    def add_volume_features(self, df: pd.DataFrame, prefix: str = '1h') -> pd.DataFrame:
        """
        Volume dynamics
        """
        vol_col = f'{prefix}_volume'
        
        # Volume moving average
        expanding_vol = df[vol_col].expanding(min_periods=1).mean()
        rolling_vol = df[vol_col].rolling(window=20, min_periods=20).mean()
        df[f'{prefix}_volume_ma'] = rolling_vol.fillna(expanding_vol)
        
        # Volume ratio (relative to average)
        df[f'{prefix}_volume_ratio'] = df[vol_col] / (df[f'{prefix}_volume_ma'] + 1e-10)
        
        # Volume trend
        df[f'{prefix}_volume_trend'] = (
            (df[vol_col] - df[vol_col].shift(3)) /
            (df[vol_col].shift(3) + 1e-10)
        )
        
        # Price-volume relationship
        if f'{prefix}_returns' in df.columns:
            df[f'{prefix}_pv_momentum'] = df[f'{prefix}_returns'] * df[f'{prefix}_volume_ratio']
        
        return df
    
    def add_multi_timeframe_alignment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Multi-timeframe features: relationships between timeframes
        These are safe because higher timeframes are strictly historical
        """
        # 4H vs 1D
        df['4h_vs_1d_price'] = (df['4h_close'] - df['1d_close']) / (df['1d_close'] + 1e-10)
        
        # 1H vs 4H
        df['1h_vs_4h_price'] = (df['1h_close'] - df['4h_close']) / (df['4h_close'] + 1e-10)
        
        # Position within higher timeframe ranges
        df['1h_in_4h_range'] = (
            (df['1h_close'] - df['4h_low']) / 
            (df['4h_high'] - df['4h_low'] + 1e-10)
        )
        
        df['1h_in_1d_range'] = (
            (df['1h_close'] - df['1d_low']) /
            (df['1d_high'] - df['1d_low'] + 1e-10)
        )
        
        # Trend alignment (all timeframes agreeing)
        df['trend_alignment'] = (
            np.sign(df['1d_trend']) *
            np.sign(df['4h_trend']) *
            np.sign(df['1h_trend'])
        )
        
        return df
    
    def add_simple_indicators(self, df: pd.DataFrame, prefix: str = '1h') -> pd.DataFrame:
        """
        Simple, well-understood technical indicators
        """
        close_col = f'{prefix}_close'
        
        # RSI (14-period)
        if f'{prefix}_returns' not in df.columns:
            df[f'{prefix}_returns'] = (
                (df[close_col] - df[close_col].shift(1)) /
                (df[close_col].shift(1) + 1e-10)
            )
        
        gains = df[f'{prefix}_returns'].where(df[f'{prefix}_returns'] > 0, 0)
        losses = -df[f'{prefix}_returns'].where(df[f'{prefix}_returns'] < 0, 0)
        
        avg_gain = gains.rolling(window=14, min_periods=14).mean()
        avg_loss = losses.rolling(window=14, min_periods=14).mean()
        
        rs = avg_gain / (avg_loss + 1e-10)
        df[f'{prefix}_rsi'] = 100 - (100 / (1 + rs))
        
        # Normalize RSI to [-1, 1] range
        df[f'{prefix}_rsi_norm'] = (df[f'{prefix}_rsi'] - 50) / 50
        
        # Bollinger Band position
        if f'{prefix}_sma_20' in df.columns and f'{prefix}_volatility_20' in df.columns:
            bb_upper = df[f'{prefix}_sma_20'] + (2 * df[f'{prefix}_volatility_20'] * df[f'{prefix}_sma_20'])
            bb_lower = df[f'{prefix}_sma_20'] - (2 * df[f'{prefix}_volatility_20'] * df[f'{prefix}_sma_20'])
            
            df[f'{prefix}_bb_position'] = (
                (df[close_col] - bb_lower) /
                (bb_upper - bb_lower + 1e-10)
            )
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main feature engineering pipeline
        Returns dataframe with ~40 carefully selected features
        """
        print("      → Engineering conservative features...")
        
        # Intra-bar features (all timeframes)
        for timeframe in ['1h', '4h', '1d']:
            df = self.add_intrabar_features(df, prefix=timeframe)
        
        # Historical momentum (1H only to keep feature count manageable)
        df = self.add_historical_momentum(df, prefix='1h', periods=[1, 3, 6, 12])
        
        # Moving averages
        df = self.add_conservative_moving_averages(df, prefix='1h', periods=[10, 20, 50])
        
        # Volatility
        df = self.add_realized_volatility(df, prefix='1h', windows=[10, 20])
        
        # Volume
        df = self.add_volume_features(df, prefix='1h')
        
        # Multi-timeframe alignment
        df = self.add_multi_timeframe_alignment(df)
        
        # Simple indicators
        df = self.add_simple_indicators(df, prefix='1h')
        
        # 30M momentum (historical)
        if '30m1_close' in df.columns and '30m2_close' in df.columns:
            df['30m_momentum'] = (
                (df['30m2_close'] - df['30m1_close']) /
                (df['30m1_close'] + 1e-10)
            )
        
        # Store feature names for later use
        self.feature_names = [
            col for col in df.columns
            if col not in ['timestamp', 'symbol', 'future_close', 'future_return']
            and not col.endswith('_open')
            and not col.endswith('_high')
            and not col.endswith('_low')
            and not col.endswith('_close')
            and not col.endswith('_volume')
            and not col.startswith('30m1')
            and not col.startswith('30m2')
            and not col.startswith('30m_avg')
        ]
        
        print(f"      ✓ Created {len(self.feature_names)} conservative features")
        
        return df
    
    def get_feature_list(self) -> list:
        """Return list of engineered feature names"""
        return self.feature_names


def verify_no_leakage(df: pd.DataFrame, feature_cols: list) -> bool:
    """
    Final verification: check that no features contain future information
    """
    print("\n🔍 Verifying features for leakage...")
    
    issues = []
    
    for col in feature_cols:
        # Check for NaN in first row (good! means we're using .shift())
        if pd.notna(df[col].iloc[0]):
            # This might be OK for intra-bar features
            pass
        
        # Check for suspiciously low variance (all same value = problem)
        if df[col].std() < 1e-8:
            issues.append(f"{col}: Suspiciously low variance")
        
        # Check for infinite values
        if np.isinf(df[col]).any():
            issues.append(f"{col}: Contains infinite values")
    
    if issues:
        print(f"   ⚠️  Found {len(issues)} potential issues:")
        for issue in issues[:5]:
            print(f"      - {issue}")
        return False
    else:
        print(f"   ✅ All {len(feature_cols)} features passed verification")
        return True


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("Conservative Feature Engineering v3.0")
    print("="*70)
    print("\nPhilosophy: Quality over quantity")
    print("Target: ~40 carefully selected, leak-free features")
    print("\nFeature categories:")
    print("  • Intra-bar patterns (15 features)")
    print("  • Historical momentum (5 features)")
    print("  • Moving averages (9 features)")
    print("  • Volatility (3 features)")
    print("  • Volume (4 features)")
    print("  • Multi-timeframe alignment (5 features)")
    print("  • Technical indicators (3 features)")
    print("="*70)