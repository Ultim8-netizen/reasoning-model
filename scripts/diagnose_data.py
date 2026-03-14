"""
Data Diagnostic Script
Run this to understand your data quality before training
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from typing import Optional

# Import both configs
from config import config_crypto, config_forex

class DataDiagnostic:
    def __init__(self, market_type: str = 'crypto'):
        """
        Initialize diagnostic tool
        
        Args:
            market_type: 'crypto' or 'forex'
        """
        if market_type.lower() == 'crypto':
            self.config = config_crypto
            self.data_dir = config_crypto.CRYPTO_RAW_DIR
            self.processed_dir = config_crypto.CRYPTO_PROCESSED_DIR
            self.market_name = "CRYPTO"
        elif market_type.lower() == 'forex':
            self.config = config_forex
            self.data_dir = config_forex.FOREX_RAW_DIR
            self.processed_dir = config_forex.FOREX_PROCESSED_DIR
            self.market_name = "FOREX"
        else:
            raise ValueError("market_type must be 'crypto' or 'forex'")
        
        self.market_type = market_type.lower()
    
    def check_raw_data(self) -> bool:
        """Check raw data files"""
        print("=" * 60)
        print(f"🔍 {self.market_name} RAW DATA DIAGNOSTICS")
        print("=" * 60)
        
        csv_files = list(self.data_dir.glob("*.csv"))
        
        if not csv_files:
            print(f"✗ No raw data files found in {self.data_dir}!")
            return False
        
        print(f"\n📂 Found {len(csv_files)} raw data files\n")
        
        for filepath in csv_files:
            symbol = filepath.stem
            try:
                df = pd.read_csv(filepath)
                
                # Check if timestamp column exists
                if "timestamp" not in df.columns:
                    print(f"⚠ {symbol}: No timestamp column found")
                    continue
                
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                
                print(f"{'='*60}")
                print(f"Symbol: {symbol}")
                print(f"{'='*60}")
                print(f"  Rows: {len(df)}")
                print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
                print(f"  Days covered: {(df['timestamp'].max() - df['timestamp'].min()).days}")
                
                # Check for missing data
                required_cols = ["open", "high", "low", "close", "volume"]
                existing_cols = [col for col in required_cols if col in df.columns]
                
                if existing_cols:
                    missing = df[existing_cols].isnull().sum()
                    if missing.sum() > 0:
                        print(f"  ⚠ Missing values: {missing.to_dict()}")
                    else:
                        print(f"  ✓ No missing values")
                    
                    # Price statistics
                    if "close" in df.columns:
                        print(f"\n  Price Statistics:")
                        print(f"    Close - Min: {df['close'].min():.6f}, Max: {df['close'].max():.6f}")
                        print(f"    Mean: {df['close'].mean():.6f}, Std: {df['close'].std():.6f}")
                        
                        # Check for zero/negative prices
                        zero_prices = (df["close"] <= 0).sum()
                        if zero_prices > 0:
                            print(f"    ⚠ WARNING: {zero_prices} zero/negative prices found!")
                        
                        # Daily returns
                        returns = df["close"].pct_change().dropna()
                        print(f"\n  Daily Returns:")
                        print(f"    Mean: {returns.mean():.6f} ({returns.mean()*100:.4f}%)")
                        print(f"    Std: {returns.std():.6f} ({returns.std()*100:.4f}%)")
                        print(f"    Min: {returns.min():.6f} ({returns.min()*100:.2f}%)")
                        print(f"    Max: {returns.max():.6f} ({returns.max()*100:.2f}%)")
                        
                        # Extreme moves
                        extreme_moves = (np.abs(returns) > 0.20).sum()
                        if extreme_moves > 0:
                            print(f"    ⚠ {extreme_moves} days with >20% moves (potential data errors)")
                
                print()
            except Exception as e:
                print(f"✗ Error reading {symbol}: {e}\n")
        
        return True
    
    def check_processed_data(self) -> bool:
        """Check processed data if it exists"""
        print("\n" + "=" * 60)
        print(f"🔍 {self.market_name} PROCESSED DATA DIAGNOSTICS")
        print("=" * 60)
        
        # Look for processed .npz file
        if self.market_type == 'crypto':
            data_path = self.processed_dir / "crypto_processed.npz"
        else:
            data_path = self.processed_dir / "forex_processed.npz"
        
        if not data_path.exists():
            print(f"\n⚠ No processed data found at {data_path}")
            print(f"  Run preprocess_{self.market_type}.py first!")
            return False
        
        data = np.load(data_path)
        X = data["X"]
        y = data["y"]
        
        print(f"\n📊 Processed Data Shape:")
        print(f"  Features (X): {X.shape}")
        print(f"    - Sequences: {X.shape[0]}")
        print(f"    - Timesteps: {X.shape[1]}")
        print(f"    - Features: {X.shape[2]}")
        print(f"  Target (y): {y.shape}")
        
        print(f"\n📈 Target Variable Statistics:")
        print(f"  Mean: {y.mean():.8f}")
        print(f"  Std: {y.std():.8f}")
        print(f"  Min: {y.min():.8f}")
        print(f"  Max: {y.max():.8f}")
        print(f"  Median: {np.median(y):.8f}")
        
        # Check if it's classification or regression
        unique_values = np.unique(y)
        if len(unique_values) <= 10:
            print(f"\n📊 Classification Distribution:")
            print(f"  Unique classes: {unique_values}")
            for val in unique_values:
                count = (y == val).sum()
                print(f"  Class {val}: {count} ({count/len(y)*100:.2f}%)")
        else:
            # Check distribution for regression
            positive_returns = (y > 0).sum()
            negative_returns = (y < 0).sum()
            zero_returns = (y == 0).sum()
            
            print(f"\n📊 Return Distribution:")
            print(f"  Positive: {positive_returns} ({positive_returns/len(y)*100:.2f}%)")
            print(f"  Negative: {negative_returns} ({negative_returns/len(y)*100:.2f}%)")
            print(f"  Zero: {zero_returns} ({zero_returns/len(y)*100:.2f}%)")
        
        # Check for data issues
        print(f"\n🔍 Data Quality Checks:")
        
        # NaN check
        nan_in_X = np.isnan(X).sum()
        nan_in_y = np.isnan(y).sum()
        
        if nan_in_X > 0 or nan_in_y > 0:
            print(f"  ✗ WARNING: Found {nan_in_X} NaN in X, {nan_in_y} NaN in y")
        else:
            print(f"  ✓ No NaN values found")
        
        # Inf check
        inf_in_X = np.isinf(X).sum()
        inf_in_y = np.isinf(y).sum()
        
        if inf_in_X > 0 or inf_in_y > 0:
            print(f"  ✗ WARNING: Found {inf_in_X} Inf in X, {inf_in_y} Inf in y")
        else:
            print(f"  ✓ No Inf values found")
        
        # Feature statistics
        print(f"\n📊 Feature Statistics (per timestep):")
        for i in range(min(5, X.shape[2])):
            feature_data = X[:, :, i].flatten()
            print(f"  Feature {i}: mean={feature_data.mean():.4f}, "
                  f"std={feature_data.std():.4f}, "
                  f"range=[{feature_data.min():.4f}, {feature_data.max():.4f}]")
        
        return True
    
    def visualize_data(self) -> bool:
        """Create visualizations"""
        print("\n" + "=" * 60)
        print("📊 CREATING VISUALIZATIONS")
        print("=" * 60)
        
        # Look for processed .npz file
        if self.market_type == 'crypto':
            data_path = self.processed_dir / "crypto_processed.npz"
        else:
            data_path = self.processed_dir / "forex_processed.npz"
        
        if not data_path.exists():
            print("\n⚠ No processed data to visualize")
            return False
        
        data = np.load(data_path)
        y = data["y"]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. Return distribution
        axes[0, 0].hist(y, bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[0, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_title(f"{self.market_name} - Distribution of Returns", 
                             fontsize=12, fontweight="bold")
        axes[0, 0].set_xlabel("Return")
        axes[0, 0].set_ylabel("Frequency")
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Returns over time (sample)
        sample_size = min(1000, len(y))
        axes[0, 1].plot(y[:sample_size], linewidth=0.8, alpha=0.7)
        axes[0, 1].axhline(y=0, color='red', linestyle='--', linewidth=1)
        axes[0, 1].set_title(f"Returns Over Time (First {sample_size} samples)", 
                             fontsize=12, fontweight="bold")
        axes[0, 1].set_xlabel("Sample Index")
        axes[0, 1].set_ylabel("Return")
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Cumulative returns
        cumulative = np.cumsum(y[:sample_size])
        axes[1, 0].plot(cumulative, linewidth=2, color='green')
        axes[1, 0].set_title("Cumulative Returns", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Sample Index")
        axes[1, 0].set_ylabel("Cumulative Return")
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Q-Q plot (check normality)
        from scipy import stats
        stats.probplot(y, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot (Normality Check)", fontsize=12, fontweight="bold")
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        plot_path = self.processed_dir / f"{self.market_type}_data_diagnostics.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"\n  ✓ Saved diagnostic plots to {plot_path}")
        
        plt.close()
        
        return True
    
    def run_diagnostics(self):
        """Run all diagnostics"""
        print("\n" + "=" * 60)
        print(f"🏥 {self.market_name} DATA HEALTH CHECK")
        print("=" * 60)
        
        # Check raw data
        raw_ok = self.check_raw_data()
        
        # Check processed data
        processed_ok = self.check_processed_data()
        
        # Visualize
        if processed_ok:
            self.visualize_data()
        
        print("\n" + "=" * 60)
        print("✅ DIAGNOSTICS COMPLETE")
        print("=" * 60)
        
        if not raw_ok:
            print(f"\n⚠️  Run fetch_{self.market_type}.py to collect data first!")
        elif not processed_ok:
            print(f"\n⚠️  Run preprocess_{self.market_type}.py to process data!")
        else:
            print("\n✓ Data looks ready for training!")
            print(f"\nNext step: Run train_{self.market_type}.py")
        
        print()

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Diagnose data quality")
    parser.add_argument(
        "--market",
        type=str,
        choices=['crypto', 'forex'],
        default='crypto',
        help="Market type to diagnose (default: crypto)"
    )
    
    args = parser.parse_args()
    
    diagnostic = DataDiagnostic(market_type=args.market)
    diagnostic.run_diagnostics()

if __name__ == "__main__":
    main()