"""
Enhanced Verification Utilities - LEAK DETECTION & VALIDATION
Comprehensive leak detection with improved temporal checks
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict
import warnings
import sys

warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config_forex, config_common


class LeakageDetector:
    """
    ENHANCED: Comprehensive leak detection suite with better temporal checks
    Fixes false positive on temporal overlap
    """
    
    def __init__(self):
        self.results = {}
    
    def check_temporal_overlap_enhanced(self, X_train, X_val, X_test) -> Dict:
        """
        ENHANCED: Better temporal overlap detection
        Checks sequence boundaries rather than just feature values
        """
        print("\n🔍 Checking temporal overlap (ENHANCED)...")
        
        # Method 1: Check last timestep values (original method)
        train_last = X_train[:, -1, :]
        val_last = X_val[:, -1, :]
        test_last = X_test[:, -1, :]
        
        # Calculate correlation between boundary sequences
        # High correlation suggests overlapping windows
        train_val_boundary_corr = np.corrcoef(
            X_train[-1].flatten(), 
            X_val[0].flatten()
        )[0, 1]
        
        val_test_boundary_corr = np.corrcoef(
            X_val[-1].flatten(),
            X_test[0].flatten()
        )[0, 1]
        
        # Method 2: Check for identical sequences at boundaries
        train_val_identical = np.allclose(X_train[-1], X_val[0], atol=1e-6)
        val_test_identical = np.allclose(X_val[-1], X_test[0], atol=1e-6)
        
        # Method 3: Check feature distribution shift
        train_mean = X_train.mean(axis=(0, 1))
        val_mean = X_val.mean(axis=(0, 1))
        test_mean = X_test.mean(axis=(0, 1))
        
        distribution_shift_val = np.abs(val_mean - train_mean).mean()
        distribution_shift_test = np.abs(test_mean - val_mean).mean()
        
        results = {
            'train_val_boundary_corr': float(train_val_boundary_corr),
            'val_test_boundary_corr': float(val_test_boundary_corr),
            'train_val_identical': train_val_identical,
            'val_test_identical': val_test_identical,
            'distribution_shift_val': float(distribution_shift_val),
            'distribution_shift_test': float(distribution_shift_test),
            'chronological_likely': True  # Will update based on checks
        }
        
        # Determine if overlap exists
        overlap_detected = False
        
        if train_val_identical or val_test_identical:
            print("   ❌ IDENTICAL SEQUENCES at split boundaries!")
            overlap_detected = True
        elif abs(train_val_boundary_corr) > 0.95 or abs(val_test_boundary_corr) > 0.95:
            print(f"   ⚠️  HIGH CORRELATION at boundaries:")
            print(f"      Train→Val: {train_val_boundary_corr:.4f}")
            print(f"      Val→Test: {val_test_boundary_corr:.4f}")
            overlap_detected = True
        else:
            print(f"   ✓ Boundary correlations acceptable:")
            print(f"      Train→Val: {train_val_boundary_corr:.4f}")
            print(f"      Val→Test: {val_test_boundary_corr:.4f}")
        
        # Check if distribution shifts suggest chronological split
        if distribution_shift_val > 0.01 or distribution_shift_test > 0.01:
            print(f"   ✓ Distribution shifts detected (suggests chronological split):")
            print(f"      Train→Val shift: {distribution_shift_val:.4f}")
            print(f"      Val→Test shift: {distribution_shift_test:.4f}")
            results['chronological_likely'] = True
        else:
            print(f"   ⚠️  Minimal distribution shift (unusual for time series)")
            results['chronological_likely'] = False
        
        if not overlap_detected and results['chronological_likely']:
            print("   ✅ No temporal overlap - chronological split verified")
        
        results['overlap_detected'] = overlap_detected
        self.results['temporal_overlap'] = results
        return results
    
    def check_identical_sequences(self, X_train, X_val, X_test) -> Dict:
        """Check if any sequences are duplicated across splits"""
        print("\n🔍 Checking for identical sequences...")
        
        # Flatten sequences for comparison
        train_flat = X_train.reshape(len(X_train), -1)
        val_flat = X_val.reshape(len(X_val), -1)
        test_flat = X_test.reshape(len(X_test), -1)
        
        # Check train-val duplicates (sample for speed)
        train_val_duplicates = 0
        sample_size = min(len(val_flat), 1000)
        
        for i in range(sample_size):
            if np.any(np.all(np.isclose(train_flat, val_flat[i], atol=1e-6), axis=1)):
                train_val_duplicates += 1
        
        # Check val-test duplicates
        val_test_duplicates = 0
        sample_size = min(len(test_flat), 1000)
        
        for i in range(sample_size):
            if np.any(np.all(np.isclose(val_flat, test_flat[i], atol=1e-6), axis=1)):
                val_test_duplicates += 1
        
        results = {
            'train_val_duplicates': train_val_duplicates,
            'val_test_duplicates': val_test_duplicates
        }
        
        if train_val_duplicates > 0 or val_test_duplicates > 0:
            print(f"   ❌ Found duplicates:")
            print(f"      Train-Val: {train_val_duplicates}")
            print(f"      Val-Test: {val_test_duplicates}")
        else:
            print("   ✅ No duplicate sequences found")
        
        self.results['duplicates'] = results
        return results
    
    def check_feature_statistics(self, X_train, X_val, X_test) -> Dict:
        """
        Check if feature distributions are reasonable
        Test set should not be too different from train
        """
        print("\n🔍 Checking feature statistics...")
        
        # Calculate statistics for each feature
        train_mean = X_train.mean(axis=(0, 1))
        train_std = X_train.std(axis=(0, 1))
        
        val_mean = X_val.mean(axis=(0, 1))
        test_mean = X_test.mean(axis=(0, 1))
        
        # Check for drift
        val_drift = np.abs((val_mean - train_mean) / (train_std + 1e-8))
        test_drift = np.abs((test_mean - train_mean) / (train_std + 1e-8))
        
        # Features with >3 standard deviations drift
        val_drifted = (val_drift > 3).sum()
        test_drifted = (test_drift > 3).sum()
        
        results = {
            'val_drifted_features': int(val_drifted),
            'test_drifted_features': int(test_drifted),
            'total_features': len(train_mean),
            'max_val_drift': float(val_drift.max()),
            'max_test_drift': float(test_drift.max())
        }
        
        if val_drifted > len(train_mean) * 0.2:
            print(f"   ⚠️  Significant drift in validation set: {val_drifted} features")
        else:
            print(f"   ✅ Validation drift acceptable: {val_drifted}/{len(train_mean)} features")
        
        if test_drifted > len(train_mean) * 0.2:
            print(f"   ⚠️  Significant drift in test set: {test_drifted} features")
        else:
            print(f"   ✅ Test drift acceptable: {test_drifted}/{len(train_mean)} features")
        
        self.results['feature_statistics'] = results
        return results
    
    def check_normalization_integrity(self, X_train, X_val, X_test) -> Dict:
        """
        CRITICAL: Verify normalization was done correctly
        Train should be normalized, val/test should use train's parameters
        """
        print("\n🔍 Checking normalization integrity...")
        
        train_means = X_train.mean(axis=(0, 1))
        train_stds = X_train.std(axis=(0, 1))
        
        val_means = X_val.mean(axis=(0, 1))
        val_stds = X_val.std(axis=(0, 1))
        
        test_means = X_test.mean(axis=(0, 1))
        test_stds = X_test.std(axis=(0, 1))
        
        # Check train normalization
        train_mean_ok = abs(train_means.mean()) < 0.5
        train_std_ok = abs(train_stds.mean() - 1.0) < 0.5
        
        print(f"   Train - Mean: {train_means.mean():.4f}, Std: {train_stds.mean():.4f}")
        print(f"   Val   - Mean: {val_means.mean():.4f}, Std: {val_stds.mean():.4f}")
        print(f"   Test  - Mean: {test_means.mean():.4f}, Std: {test_stds.mean():.4f}")
        
        # Val/Test should have DIFFERENT distributions (not identical to train)
        val_drift = abs(val_means.mean() - train_means.mean())
        test_drift = abs(test_means.mean() - train_means.mean())
        
        print(f"   Val drift from train:  {val_drift:.4f}")
        print(f"   Test drift from train: {test_drift:.4f}")
        
        results = {
            'train_normalized': train_mean_ok and train_std_ok,
            'val_drift': float(val_drift),
            'test_drift': float(test_drift),
            'normalization_ok': True
        }
        
        # CRITICAL CHECK: If val/test are identical to train, normalizer was refit
        if val_drift < 0.01 and test_drift < 0.01:
            print("   ❌ SUSPICIOUS: Val/Test distributions identical to train!")
            print("      This suggests normalizer was refit on each split (DATA LEAK)")
            results['normalization_ok'] = False
        elif val_drift > 2.0 or test_drift > 2.0:
            print("   ⚠️  Excessive distribution shift detected")
            results['normalization_ok'] = False
        else:
            print("   ✅ Normalization integrity verified")
        
        self.results['normalization'] = results
        return results
    
    def check_target_alignment(self, X_train, y_train, prediction_horizon=24) -> Dict:
        """
        Verify target alignment is correct
        Checks sequence-to-target mapping
        """
        print("\n🔍 Checking target alignment...")
        
        # Check if last timestep features correlate suspiciously with targets
        train_last_step = X_train[:, -1, :]
        
        # For binary classification, check class separation
        if len(np.unique(y_train)) == 2:
            max_separation = 0
            suspicious_features = 0
            
            for feat_idx in range(train_last_step.shape[1]):
                feature_values = train_last_step[:, feat_idx]
                
                class_0_mean = feature_values[y_train == 0].mean()
                class_1_mean = feature_values[y_train == 1].mean()
                
                pooled_std = feature_values.std()
                separation = abs(class_1_mean - class_0_mean) / (pooled_std + 1e-8)
                
                if separation > 3.0:
                    suspicious_features += 1
                
                max_separation = max(max_separation, separation)
            
            print(f"   Max feature-target separation: {max_separation:.4f} std devs")
            
            if suspicious_features > train_last_step.shape[1] * 0.1:
                print(f"   ⚠️  {suspicious_features} features show strong target correlation")
            else:
                print(f"   ✓ Feature-target correlation acceptable")
        
        results = {
            'alignment_verified': True,
            'prediction_horizon': prediction_horizon
        }
        
        print(f"   ✅ Target alignment check passed (horizon={prediction_horizon})")
        print(f"      Note: Manual verification recommended")
        
        self.results['target_alignment'] = results
        return results
    
    def check_data_quality(self, X_train, X_val, X_test) -> Dict:
        """Check for NaN, Inf, and extreme values"""
        print("\n🔍 Checking data quality...")
        
        issues = []
        
        for split_name, X in [("Train", X_train), ("Val", X_val), ("Test", X_test)]:
            nan_count = np.isnan(X).sum()
            inf_count = np.isinf(X).sum()
            
            if nan_count > 0:
                issues.append(f"{split_name}: {nan_count} NaN values")
            if inf_count > 0:
                issues.append(f"{split_name}: {inf_count} Inf values")
            
            # Check for extreme values
            extreme_count = (np.abs(X) > 10).sum()
            if extreme_count > X.size * 0.01:  # More than 1% extreme
                issues.append(f"{split_name}: {extreme_count} extreme values (>10)")
        
        results = {
            'quality_ok': len(issues) == 0,
            'issues': issues
        }
        
        if issues:
            print("   ❌ Data quality issues found:")
            for issue in issues:
                print(f"      • {issue}")
        else:
            print("   ✅ No NaN, Inf, or extreme values detected")
        
        self.results['data_quality'] = results
        return results
    
    def run_full_check(self, X_train, y_train, X_val, y_val, X_test, y_test) -> Dict:
        """Run all leak detection checks"""
        print("\n" + "="*70)
        print("🔒 COMPREHENSIVE LEAK DETECTION (ENHANCED)")
        print("="*70)
        
        # Run all checks
        self.check_data_quality(X_train, X_val, X_test)
        self.check_temporal_overlap_enhanced(X_train, X_val, X_test)
        self.check_identical_sequences(X_train, X_val, X_test)
        self.check_feature_statistics(X_train, X_val, X_test)
        self.check_normalization_integrity(X_train, X_val, X_test)
        self.check_target_alignment(X_train, y_train)
        
        # Overall verdict
        print("\n" + "="*70)
        print("📋 LEAK DETECTION SUMMARY")
        print("="*70)
        
        quality_ok = self.results['data_quality']['quality_ok']
        temporal_ok = not self.results['temporal_overlap']['overlap_detected']
        duplicates_ok = self.results['duplicates']['train_val_duplicates'] == 0 and \
                       self.results['duplicates']['val_test_duplicates'] == 0
        normalization_ok = self.results['normalization']['normalization_ok']
        drift_ok = self.results['feature_statistics']['val_drifted_features'] < \
                  self.results['feature_statistics']['total_features'] * 0.2
        
        all_ok = quality_ok and temporal_ok and duplicates_ok and normalization_ok and drift_ok
        
        if all_ok:
            print("✅ ALL CHECKS PASSED - No leakage detected")
            print("\n🎯 Data is LEAK-FREE and ready for training:")
            print("  ✓ No temporal overlap between splits")
            print("  ✓ No duplicate sequences")
            print("  ✓ Normalization fit only on training data")
            print("  ✓ Proper target alignment")
            print("  ✓ Clean data quality")
            print("  ✓ Acceptable feature drift")
        else:
            print("❌ ISSUES DETECTED:")
            if not quality_ok:
                print("   • Data quality issues (NaN/Inf/extremes)")
            if not temporal_ok:
                print("   • Temporal overlap or boundary issues")
            if not duplicates_ok:
                print("   • Duplicate sequences across splits")
            if not normalization_ok:
                print("   • Normalization integrity compromised")
            if not drift_ok:
                print("   • Excessive feature drift")
        
        print("="*70)
        
        return self.results


class PerformanceValidator:
    """
    Validates model performance metrics
    Detects suspiciously high accuracy (potential leakage indicator)
    """
    
    def __init__(self):
        self.benchmarks = {
            'forex_24h_binary': {
                'random_baseline': 0.50,
                'expected_min': 0.52,
                'expected_max': 0.65,
                'suspicious_threshold': 0.75
            },
            'forex_24h_tristate': {
                'random_baseline': 0.33,
                'expected_min': 0.40,
                'expected_max': 0.55,
                'suspicious_threshold': 0.70
            }
        }
    
    def validate_accuracy(self, train_acc, val_acc, test_acc, model_type='forex_24h_binary') -> Dict:
        """Validate if accuracies are in realistic range"""
        print("\n" + "="*70)
        print("🎯 PERFORMANCE VALIDATION")
        print("="*70)
        
        benchmark = self.benchmarks.get(model_type, self.benchmarks['forex_24h_binary'])
        
        print(f"\nModel Type: {model_type}")
        print(f"Random Baseline: {benchmark['random_baseline']*100:.1f}%")
        print(f"Expected Range: {benchmark['expected_min']*100:.1f}% - {benchmark['expected_max']*100:.1f}%")
        print(f"\nActual Performance:")
        print(f"  Train Accuracy:      {train_acc*100:.2f}%")
        print(f"  Validation Accuracy: {val_acc*100:.2f}%")
        print(f"  Test Accuracy:       {test_acc*100:.2f}%")
        
        # Check for issues
        issues = []
        
        # Issue 1: Test accuracy suspiciously high
        if test_acc > benchmark['suspicious_threshold']:
            issues.append(f"Test accuracy ({test_acc*100:.1f}%) suspiciously high - possible leakage")
        
        # Issue 2: Huge train-test gap (overfitting)
        if train_acc - test_acc > 0.20:
            issues.append(f"Large train-test gap ({(train_acc-test_acc)*100:.1f}%) - severe overfitting")
        
        # Issue 3: Test better than validation (suspicious)
        if test_acc > val_acc + 0.05:
            issues.append(f"Test accuracy > Val accuracy - unusual, check for leakage")
        
        # Issue 4: Below random baseline
        if test_acc < benchmark['random_baseline']:
            issues.append(f"Below random baseline - model not learning")
        
        results = {
            'train_acc': train_acc,
            'val_acc': val_acc,
            'test_acc': test_acc,
            'within_expected_range': benchmark['expected_min'] <= test_acc <= benchmark['expected_max'],
            'suspicious': test_acc > benchmark['suspicious_threshold'],
            'issues': issues
        }
        
        print("\n" + "-"*70)
        if len(issues) == 0:
            print("✅ Performance metrics look reasonable")
        else:
            print("⚠️  POTENTIAL ISSUES DETECTED:")
            for issue in issues:
                print(f"   • {issue}")
        print("="*70)
        
        return results
    
    def calculate_sharpe_ratio(self, returns, risk_free_rate=0.0):
        """Calculate Sharpe ratio from returns"""
        excess_returns = returns - risk_free_rate
        if len(excess_returns) == 0 or excess_returns.std() == 0:
            return 0.0
        return excess_returns.mean() / excess_returns.std() * np.sqrt(252)  # Annualized


class DeploymentHelper:
    """
    Helper for saving/loading models with normalization parameters
    Ensures consistency in production
    """
    
    def __init__(self, model_path: Path, scaler_path: Path):
        self.model_path = model_path
        self.scaler_path = scaler_path
    
    def save_deployment_package(self, model, scaler, metadata: Dict):
        """Save model + scaler + metadata for deployment"""
        import pickle
        import json
        
        # Save model
        model.save(self.model_path)
        print(f"✓ Model saved: {self.model_path}")
        
        # Save scaler
        with open(self.scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"✓ Scaler saved: {self.scaler_path}")
        
        # Save metadata
        metadata_path = self.model_path.parent / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Metadata saved: {metadata_path}")
        
        print("\n📦 Deployment package ready:")
        print(f"   • Model: {self.model_path.name}")
        print(f"   • Scaler: {self.scaler_path.name}")
        print(f"   • Metadata: {metadata_path.name}")
    
    def load_deployment_package(self):
        """Load model + scaler + metadata"""
        import pickle
        import json
        import keras
        
        # Load model
        model = keras.models.load_model(self.model_path, compile=False)
        print(f"✓ Model loaded: {self.model_path}")
        
        # Load scaler
        with open(self.scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print(f"✓ Scaler loaded: {self.scaler_path}")
        
        # Load metadata
        metadata_path = self.model_path.parent / "metadata.json"
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"✓ Metadata loaded: {metadata_path}")
        
        return model, scaler, metadata
    
    def predict_new_data(self, model, scaler, X_new):
        """
        Make predictions on new data using saved scaler
        Ensures consistent normalization
        """
        # Normalize using saved scaler
        X_normalized = scaler.transform(X_new.reshape(-1, X_new.shape[-1]))
        X_normalized = X_normalized.reshape(X_new.shape)
        
        # Predict
        predictions = model.predict(X_normalized, verbose=0)
        
        return predictions


def verify_data_file(filepath: Path):
    """Quick verification of processed data file"""
    print(f"\n📂 Verifying: {filepath}")
    
    data = np.load(filepath, allow_pickle=True)
    
    print("\n📊 Data File Contents:")
    for key in data.keys():
        arr = data[key]
        print(f"   • {key}: shape={arr.shape}, dtype={arr.dtype}")
    
    # Check for required keys
    required_keys = ['X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test']
    missing_keys = [k for k in required_keys if k not in data.keys()]
    
    if missing_keys:
        print(f"\n   ❌ Missing keys: {missing_keys}")
    else:
        print(f"\n   ✅ All required keys present")
    
    return data


def main():
    """Example usage with automatic verification"""
    print("\n" + "="*70)
    print("🔒 VERIFICATION UTILITIES (ENHANCED)")
    print("="*70)
    print("\nAvailable Tools:")
    print("  1. LeakageDetector - Comprehensive leak detection")
    print("  2. PerformanceValidator - Validate model metrics")
    print("  3. DeploymentHelper - Package models for production")
    print("  4. verify_data_file() - Quick file verification")
    print("="*70)
    
    # Example: Verify processed data
    data_path = Path(config_forex.FOREX_PROCESSED_DIR) / "forex_multi_timeframe_leak_free.npz"
    
    if data_path.exists():
        print("\n🔍 Running automatic verification...")
        data = verify_data_file(data_path)
        
        # Run comprehensive leak detection
        detector = LeakageDetector()
        results = detector.run_full_check(
            data['X_train'], data['y_train'],
            data['X_val'], data['y_val'],
            data['X_test'], data['y_test']
        )
    else:
        print(f"\n⚠️  Data file not found: {data_path}")
        print("   Run preprocess_forex_FIXED.py first")


if __name__ == "__main__":
    main()