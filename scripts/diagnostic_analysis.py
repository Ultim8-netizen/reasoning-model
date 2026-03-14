"""
COMPREHENSIVE DIAGNOSTIC SUITE - ROOT CAUSE ANALYSIS
Gathers concrete evidence to identify the exact problem

NO TRAINING - ONLY ANALYSIS
"""

import sys
import os
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

from config import config_forex


class ComprehensiveDiagnostics:
    """
    Diagnostic suite to identify root cause of model collapse
    """
    
    def __init__(self):
        self.data_path = config_forex.FOREX_PROCESSED_DIR / "forex_multi_timeframe_leak_free.npz"
        self.results = {}
        
    def load_data(self):
        """Load the preprocessed data"""
        print("\n" + "="*70)
        print("📂 LOADING DATA")
        print("="*70)
        
        if not self.data_path.exists():
            print(f"❌ Data not found: {self.data_path}")
            return False
        
        data = np.load(self.data_path, allow_pickle=True)
        
        self.X_train = data["X_train"]
        self.y_train = data["y_train"]
        self.X_val = data["X_val"]
        self.y_val = data["y_val"]
        self.X_test = data["X_test"]
        self.y_test = data["y_test"]
        
        print(f"✅ Data loaded successfully")
        print(f"   Train: X={self.X_train.shape}, y={self.y_train.shape}")
        print(f"   Val:   X={self.X_val.shape}, y={self.y_val.shape}")
        print(f"   Test:  X={self.X_test.shape}, y={self.y_test.shape}")
        
        return True
    
    # ========================================================================
    # DIAGNOSTIC 1: TARGET DISTRIBUTION & QUALITY
    # ========================================================================
    
    def analyze_target_distribution(self):
        """Analyze if targets are meaningful or just noise"""
        print("\n" + "="*70)
        print("🎯 DIAGNOSTIC 1: TARGET DISTRIBUTION ANALYSIS")
        print("="*70)
        
        results = {}
        
        # Check distribution across splits
        for name, y_data in [("Train", self.y_train), ("Val", self.y_val), ("Test", self.y_test)]:
            unique, counts = np.unique(y_data, return_counts=True)
            total = len(y_data)
            
            print(f"\n{name} Set:")
            for cls, count in zip(unique, counts):
                pct = (count / total) * 100
                cls_name = "Down" if cls == 0 else "Up"
                print(f"  {cls_name}: {count:,} ({pct:.2f}%)")
            
            # Convert numpy types to Python native types for JSON serialization
            results[f'{name.lower()}_distribution'] = {
                str(int(k)): float(v) for k, v in zip(unique, counts / total)
            }
        
        # Check if distribution is suspiciously perfect
        train_dist = results['train_distribution']
        train_balance = float(train_dist['0']) / float(train_dist['1'])
        if 0.98 < train_balance < 1.02:
            print("\n⚠️  WARNING: Data is PERFECTLY balanced (50/50)")
            print("   This is unusual for real financial data")
            print("   Possible causes:")
            print("   • Synthetic balancing was applied")
            print("   • Threshold (0.0) splits data at median")
            print("   • Returns distribution is symmetric")
        
        self.results['target_distribution'] = results
        return results
    
    # ========================================================================
    # DIAGNOSTIC 2: FEATURE-TARGET CORRELATION
    # ========================================================================
    
    def analyze_feature_correlations(self):
        """Check if ANY features correlate with target"""
        print("\n" + "="*70)
        print("📊 DIAGNOSTIC 2: FEATURE-TARGET CORRELATION")
        print("="*70)
        
        # Flatten sequences to 2D for correlation analysis
        # Take last timestep (most recent) as representative
        X_flat = self.X_train[:, -1, :]  # Shape: (samples, features)
        
        # Calculate correlation with target
        correlations = []
        for i in range(X_flat.shape[1]):
            corr = np.corrcoef(X_flat[:, i], self.y_train)[0, 1]
            correlations.append(corr)
        
        correlations = np.array(correlations)
        
        # Remove NaN correlations (constant features)
        valid_corrs = correlations[~np.isnan(correlations)]
        
        print(f"\n📈 Correlation Statistics:")
        print(f"   Number of features: {len(correlations)}")
        print(f"   Valid correlations: {len(valid_corrs)}")
        print(f"   Max correlation: {np.abs(valid_corrs).max():.4f}")
        print(f"   Mean |correlation|: {np.abs(valid_corrs).mean():.4f}")
        print(f"   Features with |corr| > 0.05: {(np.abs(valid_corrs) > 0.05).sum()}")
        print(f"   Features with |corr| > 0.10: {(np.abs(valid_corrs) > 0.10).sum()}")
        
        # Top correlated features
        top_indices = np.argsort(np.abs(correlations))[-10:]
        print(f"\n🔝 Top 10 Most Correlated Features:")
        for idx in reversed(top_indices):
            if not np.isnan(correlations[idx]):
                print(f"   Feature {idx:2d}: correlation = {correlations[idx]:+.4f}")
        
        # Verdict
        max_corr = np.abs(valid_corrs).max()
        if max_corr < 0.02:
            print("\n❌ CRITICAL: No features correlate with target!")
            print("   Max correlation < 0.02 suggests ZERO predictive signal")
            print("   → Features cannot predict target")
        elif max_corr < 0.05:
            print("\n⚠️  WARNING: Very weak correlations")
            print("   Max correlation < 0.05 suggests minimal signal")
            print("   → Prediction will be very difficult")
        elif max_corr < 0.10:
            print("\n💡 Weak but detectable correlations")
            print("   Max correlation 0.05-0.10 suggests some signal")
            print("   → Prediction possible but challenging")
        else:
            print("\n✅ Moderate correlations detected")
            print("   Max correlation > 0.10 suggests usable signal")
            print("   → Features should be predictive")
        
        self.results['correlations'] = {
            'max': float(max_corr),
            'mean': float(np.abs(valid_corrs).mean()),
            'above_005': int((np.abs(valid_corrs) > 0.05).sum()),
            'above_010': int((np.abs(valid_corrs) > 0.10).sum())
        }
        
        # Plot correlation distribution
        self.plot_correlation_distribution(valid_corrs)
        
        return correlations
    
    def plot_correlation_distribution(self, correlations):
        """Plot histogram of correlations"""
        plt.figure(figsize=(10, 6))
        plt.hist(correlations, bins=50, alpha=0.7, edgecolor='black')
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero correlation')
        plt.axvline(x=0.05, color='orange', linestyle='--', alpha=0.7, label='±0.05 threshold')
        plt.axvline(x=-0.05, color='orange', linestyle='--', alpha=0.7)
        plt.xlabel('Correlation with Target')
        plt.ylabel('Number of Features')
        plt.title('Feature-Target Correlation Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = config_forex.FOREX_MODELS_DIR / "diagnostic_correlations.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   📊 Saved: {plot_path.name}")
    
    # ========================================================================
    # DIAGNOSTIC 3: BASELINE MODEL PERFORMANCE
    # ========================================================================
    
    def test_baseline_models(self):
        """Test if simple models can learn from features"""
        print("\n" + "="*70)
        print("🌲 DIAGNOSTIC 3: BASELINE MODEL PERFORMANCE")
        print("="*70)
        
        # Flatten sequences for Random Forest
        X_train_flat = self.X_train.reshape(len(self.X_train), -1)
        X_val_flat = self.X_val.reshape(len(self.X_val), -1)
        X_test_flat = self.X_test.reshape(len(self.X_test), -1)
        
        print("\n🔄 Training Random Forest (100 trees)...")
        print("   (This may take 1-2 minutes)")
        
        # Train Random Forest
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=50,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        rf.fit(X_train_flat, self.y_train)
        
        # Predictions
        y_pred_train = rf.predict(X_train_flat)
        y_pred_val = rf.predict(X_val_flat)
        y_pred_test = rf.predict(X_test_flat)
        
        # Metrics
        train_acc = accuracy_score(self.y_train, y_pred_train)
        train_balanced = balanced_accuracy_score(self.y_train, y_pred_train)
        
        val_acc = accuracy_score(self.y_val, y_pred_val)
        val_balanced = balanced_accuracy_score(self.y_val, y_pred_val)
        
        test_acc = accuracy_score(self.y_test, y_pred_test)
        test_balanced = balanced_accuracy_score(self.y_test, y_pred_test)
        
        print("\n📊 Random Forest Results:")
        print(f"   Train:      Acc={train_acc*100:.2f}%  |  Balanced Acc={train_balanced*100:.2f}%")
        print(f"   Validation: Acc={val_acc*100:.2f}%  |  Balanced Acc={val_balanced*100:.2f}%")
        print(f"   Test:       Acc={test_acc*100:.2f}%  |  Balanced Acc={test_balanced*100:.2f}%")
        
        # Per-class performance
        print("\n📋 Test Set Per-Class Performance:")
        for cls, cls_name in enumerate(['Down', 'Up']):
            mask = (self.y_test == cls)
            if mask.sum() > 0:
                correct = (y_pred_test[mask] == cls).sum()
                total = mask.sum()
                recall = correct / total
                print(f"   {cls_name}: Recall={recall*100:.2f}% ({correct}/{total})")
        
        # Verdict
        print("\n" + "-"*70)
        if test_balanced < 0.52:
            print("❌ CRITICAL FINDING: Random Forest achieves ~random performance!")
            print("   Test Balanced Accuracy < 52%")
            print("   → Features have NO predictive signal")
            print("   → Neural network CANNOT learn from this data")
            print("\n   ROOT CAUSE: Feature engineering problem, not training problem")
        elif test_balanced < 0.55:
            print("⚠️  WARNING: Random Forest achieves weak performance")
            print("   Test Balanced Accuracy 52-55%")
            print("   → Features have MINIMAL predictive signal")
            print("   → Neural network will struggle significantly")
            print("\n   RECOMMENDATION: Improve features or reduce prediction horizon")
        elif test_balanced < 0.60:
            print("💡 Random Forest achieves moderate performance")
            print("   Test Balanced Accuracy 55-60%")
            print("   → Features have USABLE signal")
            print("   → Neural network should be able to learn")
            print("\n   LIKELY CAUSE: Neural network architecture/training issue")
        else:
            print("✅ Random Forest achieves good performance!")
            print("   Test Balanced Accuracy > 60%")
            print("   → Features are HIGHLY predictive")
            print("   → Neural network has major optimization issue")
        print("-"*70)
        
        self.results['baseline_rf'] = {
            'test_accuracy': float(test_acc),
            'test_balanced_accuracy': float(test_balanced),
            'train_accuracy': float(train_acc)
        }
        
        return rf
    
    # ========================================================================
    # DIAGNOSTIC 4: FEATURE VARIANCE ANALYSIS
    # ========================================================================
    
    def analyze_feature_variance(self):
        """Check if normalization destroyed variance"""
        print("\n" + "="*70)
        print("📏 DIAGNOSTIC 4: FEATURE VARIANCE ANALYSIS")
        print("="*70)
        
        # Calculate variance for each feature across time
        feature_stds = []
        for i in range(self.X_train.shape[2]):
            # Variance across all samples and timesteps
            feature_data = self.X_train[:, :, i].flatten()
            std = np.std(feature_data)
            feature_stds.append(std)
        
        feature_stds = np.array(feature_stds)
        
        print(f"\n📊 Feature Variance Statistics:")
        print(f"   Number of features: {len(feature_stds)}")
        print(f"   Mean std: {feature_stds.mean():.4f}")
        print(f"   Min std: {feature_stds.min():.4f}")
        print(f"   Max std: {feature_stds.max():.4f}")
        print(f"   Features with std < 0.1: {(feature_stds < 0.1).sum()}")
        print(f"   Features with std < 0.01: {(feature_stds < 0.01).sum()}")
        
        # Check for constant features
        constant_features = (feature_stds < 1e-6).sum()
        if constant_features > 0:
            print(f"\n⚠️  WARNING: {constant_features} features are nearly constant!")
            print("   These features provide no information")
        
        # Check if variance is reasonable
        if feature_stds.mean() < 0.5:
            print("\n💡 Features have low variance after normalization")
            print("   This is expected with RobustScaler")
        
        # Check range
        feature_ranges = []
        for i in range(self.X_train.shape[2]):
            feature_data = self.X_train[:, :, i].flatten()
            range_val = np.percentile(feature_data, 95) - np.percentile(feature_data, 5)
            feature_ranges.append(range_val)
        
        feature_ranges = np.array(feature_ranges)
        print(f"\n📏 Feature Range Statistics (5th-95th percentile):")
        print(f"   Mean range: {feature_ranges.mean():.4f}")
        print(f"   Min range: {feature_ranges.min():.4f}")
        print(f"   Max range: {feature_ranges.max():.4f}")
        
        self.results['feature_variance'] = {
            'mean_std': float(feature_stds.mean()),
            'constant_features': int(constant_features),
            'mean_range': float(feature_ranges.mean())
        }
    
    # ========================================================================
    # DIAGNOSTIC 5: PREDICTION HORIZON ANALYSIS
    # ========================================================================
    
    def analyze_prediction_horizon(self):
        """Check if 24h horizon is too long"""
        print("\n" + "="*70)
        print("⏰ DIAGNOSTIC 5: PREDICTION HORIZON ANALYSIS")
        print("="*70)
        
        print(f"\n📅 Current Configuration:")
        print(f"   Prediction Horizon: {config_forex.PREDICTION_HORIZON} hours")
        print(f"   Target Type: {config_forex.TARGET_TYPE}")
        print(f"   Threshold: {config_forex.CLASSIFICATION_THRESHOLDS}")
        
        # Load raw data to analyze actual returns
        print("\n🔍 Analyzing underlying return distribution...")
        print("   (Need raw data to calculate actual 24h returns)")
        
        # This would require raw data - we'll note the recommendation
        print("\n💡 RECOMMENDATION:")
        if config_forex.PREDICTION_HORIZON >= 24:
            print("   24-hour prediction horizon is VERY challenging for:")
            print("   • High-frequency features (1H OHLCV)")
            print("   • Forex markets (high noise-to-signal ratio)")
            print("   • Binary classification (up/down)")
            print("\n   SUGGESTION: Try shorter horizons:")
            print("   • 4 hours: More predictable, aligns with 4H timeframe")
            print("   • 6 hours: Balance between predictability and utility")
            print("   • 1 hour: Most predictable but less useful for strategy")
        
        self.results['prediction_horizon'] = {
            'current_hours': int(config_forex.PREDICTION_HORIZON),
            'recommendation': '4-6 hours for better predictability'
        }
    
    # ========================================================================
    # DIAGNOSTIC 6: DATA QUALITY CHECKS
    # ========================================================================
    
    def check_data_quality(self):
        """Check for NaN, Inf, or other data issues"""
        print("\n" + "="*70)
        print("🔬 DIAGNOSTIC 6: DATA QUALITY CHECKS")
        print("="*70)
        
        issues = []
        
        # Check for NaN
        nan_count = np.isnan(self.X_train).sum()
        if nan_count > 0:
            issues.append(f"NaN values: {nan_count}")
            print(f"⚠️  Found {nan_count} NaN values in training data")
        
        # Check for Inf
        inf_count = np.isinf(self.X_train).sum()
        if inf_count > 0:
            issues.append(f"Inf values: {inf_count}")
            print(f"⚠️  Found {inf_count} Inf values in training data")
        
        # Check for extreme outliers (|z-score| > 10)
        extreme_count = (np.abs(self.X_train) > 10).sum()
        extreme_pct = (extreme_count / self.X_train.size) * 100
        if extreme_pct > 1:
            issues.append(f"Extreme outliers: {extreme_pct:.2f}%")
            print(f"⚠️  {extreme_pct:.2f}% of values are extreme outliers (|value| > 10)")
        
        if len(issues) == 0:
            print("✅ No data quality issues detected")
            print("   • No NaN values")
            print("   • No Inf values")
            print("   • No extreme outliers")
        
        self.results['data_quality'] = {
            'issues': issues,
            'clean': len(issues) == 0
        }
    
    # ========================================================================
    # FINAL REPORT
    # ========================================================================
    
    def generate_report(self):
        """Generate comprehensive diagnostic report"""
        print("\n" + "="*70)
        print("📋 COMPREHENSIVE DIAGNOSTIC REPORT")
        print("="*70)
        
        print("\n🎯 KEY FINDINGS:")
        print("-"*70)
        
        # Finding 1: Feature correlations
        max_corr = self.results['correlations']['max']
        print(f"\n1. FEATURE-TARGET CORRELATION:")
        print(f"   Max correlation: {max_corr:.4f}")
        if max_corr < 0.02:
            print("   ❌ CRITICAL: Features have NO predictive signal")
        elif max_corr < 0.05:
            print("   ⚠️  WARNING: Very weak signal")
        else:
            print("   ✅ Detectable signal present")
        
        # Finding 2: Baseline performance
        rf_acc = self.results['baseline_rf']['test_balanced_accuracy']
        print(f"\n2. BASELINE MODEL (Random Forest):")
        print(f"   Test Balanced Accuracy: {rf_acc*100:.2f}%")
        if rf_acc < 0.52:
            print("   ❌ CRITICAL: Cannot beat random guessing")
        elif rf_acc < 0.55:
            print("   ⚠️  WARNING: Weak performance")
        else:
            print("   ✅ Moderate to good performance")
        
        # Finding 3: Data quality
        data_clean = self.results['data_quality']['clean']
        print(f"\n3. DATA QUALITY:")
        if data_clean:
            print("   ✅ No issues detected")
        else:
            print(f"   ⚠️  Issues: {', '.join(self.results['data_quality']['issues'])}")
        
        # ROOT CAUSE DETERMINATION
        print("\n" + "="*70)
        print("🔍 ROOT CAUSE ANALYSIS")
        print("="*70)
        
        if rf_acc < 0.52 and max_corr < 0.05:
            print("\n❌ ROOT CAUSE: FEATURES HAVE NO PREDICTIVE SIGNAL")
            print("\nEvidence:")
            print("  • Random Forest achieves random performance (< 52%)")
            print("  • Features barely correlate with target (< 0.05)")
            print("  • Neural network cannot learn from unpredictive features")
            print("\n🔧 SOLUTIONS:")
            print("  1. REDUCE PREDICTION HORIZON:")
            print("     • Change from 24h to 4h prediction")
            print("     • Features designed for 1-4h timeframe")
            print("  2. IMPROVE FEATURE ENGINEERING:")
            print("     • Add momentum indicators")
            print("     • Include volume-based features")
            print("     • Consider order flow data")
            print("  3. CHANGE TARGET:")
            print("     • Predict magnitude, not just direction")
            print("     • Use probabilistic targets")
        
        elif rf_acc < 0.55 and max_corr < 0.08:
            print("\n⚠️  ROOT CAUSE: MINIMAL SIGNAL IN FEATURES")
            print("\nEvidence:")
            print("  • Random Forest achieves weak performance (52-55%)")
            print("  • Features weakly correlate with target (< 0.08)")
            print("  • Task is at the edge of predictability")
            print("\n🔧 SOLUTIONS:")
            print("  1. REDUCE PREDICTION HORIZON to 4-6 hours")
            print("  2. Add more predictive features")
            print("  3. Consider ensemble of specialized models")
        
        elif rf_acc >= 0.55:
            print("\n💡 ROOT CAUSE: NEURAL NETWORK OPTIMIZATION ISSUE")
            print("\nEvidence:")
            print("  • Random Forest can learn (>= 55% accuracy)")
            print("  • Features have usable signal")
            print("  • Neural network failing where RF succeeds")
            print("\n🔧 SOLUTIONS:")
            print("  1. Simplify neural network architecture")
            print("  2. Adjust learning rate (try 0.01 or 0.0001)")
            print("  3. Change loss function")
            print("  4. Try different optimizers (SGD with momentum)")
            print("  5. Add batch normalization")
        
        print("\n" + "="*70)
        print("📊 NEXT STEPS:")
        print("="*70)
        if rf_acc < 0.52:
            print("\n🎯 IMMEDIATE ACTION REQUIRED:")
            print("   1. Change PREDICTION_HORIZON from 24 to 4 (in config_forex.py)")
            print("   2. Re-run preprocessing (python scripts/preprocess_forex_FIXED.py)")
            print("   3. Re-run this diagnostic to verify improvement")
            print("\n   DO NOT attempt neural network training until RF > 55%")
        else:
            print("\n✅ Data has signal - can proceed with neural network")
            print("   Focus on architecture and optimization improvements")
        
        print("="*70)
    
    # ========================================================================
    # MAIN EXECUTION
    # ========================================================================
    
    def run_all_diagnostics(self):
        """Run complete diagnostic suite"""
        print("\n" + "="*70)
        print("🔬 COMPREHENSIVE ROOT CAUSE DIAGNOSTIC SUITE")
        print("="*70)
        print("Purpose: Identify why neural network collapses")
        print("Method: Evidence-based analysis (no guessing)")
        print("="*70)
        
        if not self.load_data():
            return False
        
        # Run all diagnostics
        self.analyze_target_distribution()
        self.analyze_feature_correlations()
        self.test_baseline_models()
        self.analyze_feature_variance()
        self.analyze_prediction_horizon()
        self.check_data_quality()
        
        # Generate final report
        self.generate_report()
        
        # Save results - convert all numpy types to Python native types
        import json
        results_path = config_forex.FOREX_MODELS_DIR / "diagnostic_results.json"
        
        # Helper function to convert numpy types recursively
        def convert_to_native(obj):
            if isinstance(obj, dict):
                return {str(k): convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        # Convert results to JSON-serializable format
        json_results = convert_to_native(self.results)
        
        with open(results_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        print(f"\n💾 Detailed results saved: {results_path}")
        
        return True


def main():
    """Run comprehensive diagnostics"""
    diagnostics = ComprehensiveDiagnostics()
    success = diagnostics.run_all_diagnostics()
    
    if success:
        print("\n✅ Diagnostic analysis complete!")
        print("   Review the findings above to determine next steps")
    else:
        print("\n❌ Diagnostic analysis failed")
        sys.exit(1)


if __name__ == "__main__":
    main()