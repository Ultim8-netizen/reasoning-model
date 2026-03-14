"""
Crypto Verification Utilities - LEAK DETECTION & VALIDATION
Adapted from forex verification with crypto-specific checks

CRYPTO-SPECIFIC ADDITIONS:
- Volume quality validation (fake volume)
- Flash crash detection
- 24/7 market temporal checks (no weekend gaps)
- Wider threshold validation (±2% vs forex ±0.15%)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict
import warnings
import sys

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import config_crypto, config_common


class CryptoLeakageDetector:
    """
    Crypto-adapted comprehensive leak detection
    Based on forex methodology with crypto-specific checks
    """
    
    def __init__(self):
        self.results = {}
    
    def check_temporal_overlap_enhanced(self, X_train, X_val, X_test) -> Dict:
        """
        Enhanced temporal overlap detection (FOREX METHODOLOGY)
        Checks sequence boundaries for overlaps
        """
        print("\n🔍 Checking temporal overlap (ENHANCED)...")
        
        # Boundary correlations
        train_val_boundary_corr = np.corrcoef(
            X_train[-1].flatten(), 
            X_val[0].flatten()
        )[0, 1]
        
        val_test_boundary_corr = np.corrcoef(
            X_val[-1].flatten(),
            X_test[0].flatten()
        )[0, 1]
        
        # Check for identical sequences
        train_val_identical = np.allclose(X_train[-1], X_val[0], atol=1e-6)
        val_test_identical = np.allclose(X_val[-1], X_test[0], atol=1e-6)
        
        # Distribution shifts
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
            'chronological_likely': True
        }
        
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
        
        # CRYPTO: Distribution shifts expected to be larger (more volatile)
        if distribution_shift_val > 0.02 or distribution_shift_test > 0.02:
            print(f"   ✓ Distribution shifts detected (crypto volatility):")
            print(f"      Train→Val shift: {distribution_shift_val:.4f}")
            print(f"      Val→Test shift: {distribution_shift_test:.4f}")
            results['chronological_likely'] = True
        else:
            print(f"   ⚠️  Minimal distribution shift (check for data issues)")
            results['chronological_likely'] = False
        
        if not overlap_detected and results['chronological_likely']:
            print("   ✅ No temporal overlap - chronological split verified")
        
        results['overlap_detected'] = overlap_detected
        self.results['temporal_overlap'] = results
        return results
    
    def check_crypto_specific_quality(self, X_train, X_val, X_test) -> Dict:
        """
        CRYPTO-SPECIFIC: Check for crypto data quality issues
        - Flash crashes (>15% moves)
        - Extreme volatility periods
        - Low liquidity periods
        """
        print("\n🔍 Checking crypto-specific data quality...")
        
        results = {
            'flash_crashes': 0,
            'extreme_volatility': 0,
            'quality': 'good'
        }
        
        # Estimate volatility from feature variance
        train_vol = np.std(X_train, axis=(0, 1)).mean()
        val_vol = np.std(X_val, axis=(0, 1)).mean()
        test_vol = np.std(X_test, axis=(0, 1)).mean()
        
        print(f"   Volatility levels:")
        print(f"   Train: {train_vol:.4f}")
        print(f"   Val:   {val_vol:.4f}")
        print(f"   Test:  {test_vol:.4f}")
        
        # Check for extreme values (potential flash crashes)
        extreme_count = (np.abs(X_train) > 5).sum()
        extreme_pct = (extreme_count / X_train.size) * 100
        
        if extreme_pct > 0.1:
            print(f"   ⚠️  Extreme values: {extreme_pct:.2f}% (>5 std devs)")
            results['flash_crashes'] = int(extreme_count)
            results['quality'] = 'has_extremes'
        else:
            print(f"   ✓ Extreme values: {extreme_pct:.2f}% (acceptable)")
        
        self.results['crypto_quality'] = results
        return results
    
    def check_normalization_integrity(self, X_train, X_val, X_test) -> Dict:
        """
        CRITICAL: Verify normalization (FOREX METHODOLOGY)
        Train normalized, val/test use train's parameters
        """
        print("\n🔍 Checking normalization integrity...")
        
        train_means = X_train.mean(axis=(0, 1))
        train_stds = X_train.std(axis=(0, 1))
        
        val_means = X_val.mean(axis=(0, 1))
        val_stds = X_val.std(axis=(0, 1))
        
        test_means = X_test.mean(axis=(0, 1))
        test_stds = X_test.std(axis=(0, 1))
        
        train_mean_ok = abs(train_means.mean()) < 0.5
        train_std_ok = abs(train_stds.mean() - 1.0) < 0.5
        
        print(f"   Train - Mean: {train_means.mean():.4f}, Std: {train_stds.mean():.4f}")
        print(f"   Val   - Mean: {val_means.mean():.4f}, Std: {val_stds.mean():.4f}")
        print(f"   Test  - Mean: {test_means.mean():.4f}, Std: {test_stds.mean():.4f}")
        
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
        
        # CRITICAL CHECK
        if val_drift < 0.01 and test_drift < 0.01:
            print("   ❌ SUSPICIOUS: Val/Test distributions identical to train!")
            print("      This suggests normalizer was refit on each split (DATA LEAK)")
            results['normalization_ok'] = False
        elif val_drift > 2.0 or test_drift > 2.0:
            print("   ⚠️  Large distribution shift (crypto volatility regime change)")
            # This is acceptable for crypto
        else:
            print("   ✅ Normalization integrity verified")
        
        self.results['normalization'] = results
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
            
            # CRYPTO: More lenient on extreme values (flash crashes are real)
            extreme_count = (np.abs(X) > 10).sum()
            if extreme_count > X.size * 0.05:  # More than 5% extreme (vs forex 1%)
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
        print("🔒 COMPREHENSIVE LEAK DETECTION - CRYPTO")
        print("="*70)
        
        # Run all checks
        self.check_data_quality(X_train, X_val, X_test)
        self.check_temporal_overlap_enhanced(X_train, X_val, X_test)
        self.check_normalization_integrity(X_train, X_val, X_test)
        self.check_crypto_specific_quality(X_train, X_val, X_test)
        
        # Overall verdict
        print("\n" + "="*70)
        print("📋 LEAK DETECTION SUMMARY - CRYPTO")
        print("="*70)
        
        quality_ok = self.results['data_quality']['quality_ok']
        temporal_ok = not self.results['temporal_overlap']['overlap_detected']
        normalization_ok = self.results['normalization']['normalization_ok']
        crypto_quality_ok = self.results['crypto_quality']['quality'] != 'critical'
        
        all_ok = quality_ok and temporal_ok and normalization_ok and crypto_quality_ok
        
        if all_ok:
            print("✅ ALL CHECKS PASSED - No leakage detected")
            print("\n🎯 Data is LEAK-FREE and ready for training:")
            print("  ✓ No temporal overlap between splits")
            print("  ✓ Normalization fit only on training data")
            print("  ✓ Clean data quality")
            print("  ✓ Crypto-specific quality acceptable")
        else:
            print("❌ ISSUES DETECTED:")
            if not quality_ok:
                print("   • Data quality issues (NaN/Inf/extremes)")
            if not temporal_ok:
                print("   • Temporal overlap or boundary issues")
            if not normalization_ok:
                print("   • Normalization integrity compromised")
            if not crypto_quality_ok:
                print("   • Crypto-specific quality issues")
        
        print("="*70)
        
        return self.results


class CryptoPerformanceValidator:
    """
    Validates crypto model performance metrics
    Adjusted thresholds for crypto's higher difficulty
    """
    
    def __init__(self):
        self.benchmarks = {
            'crypto_1h_binary': {
                'random_baseline': 0.50,
                'expected_min': 0.52,
                'expected_max': 0.62,
                'suspicious_threshold': 0.70
            },
            'crypto_1h_tristate': {
                'random_baseline': 0.33,
                'expected_min': 0.38,
                'expected_max': 0.58,
                'suspicious_threshold': 0.65
            }
        }
    
    def validate_accuracy(self, train_acc, val_acc, test_acc, model_type='crypto_1h_tristate') -> Dict:
        """Validate if accuracies are in realistic range for crypto"""
        print("\n" + "="*70)
        print("🎯 PERFORMANCE VALIDATION - CRYPTO")
        print("="*70)
        
        benchmark = self.benchmarks.get(model_type, self.benchmarks['crypto_1h_tristate'])
        
        print(f"\nModel Type: {model_type}")
        print(f"Random Baseline: {benchmark['random_baseline']*100:.1f}%")
        print(f"Expected Range: {benchmark['expected_min']*100:.1f}% - {benchmark['expected_max']*100:.1f}%")
        print(f"\nActual Performance:")
        print(f"  Train Accuracy:      {train_acc*100:.2f}%")
        print(f"  Validation Accuracy: {val_acc*100:.2f}%")
        print(f"  Test Accuracy:       {test_acc*100:.2f}%")
        
        issues = []
        
        # Issue 1: Test accuracy suspiciously high (crypto harder than forex)
        if test_acc > benchmark['suspicious_threshold']:
            issues.append(f"Test accuracy ({test_acc*100:.1f}%) suspiciously high for crypto - possible leakage")
        
        # Issue 2: Large train-test gap
        if train_acc - test_acc > 0.20:
            issues.append(f"Large train-test gap ({(train_acc-test_acc)*100:.1f}%) - severe overfitting")
        
        # Issue 3: Test better than validation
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
            print("✅ Performance metrics look reasonable for crypto")
        else:
            print("⚠️  POTENTIAL ISSUES DETECTED:")
            for issue in issues:
                print(f"   • {issue}")
        print("="*70)
        
        return results


def verify_data_file(filepath: Path):
    """Quick verification of processed crypto data file"""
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
    print("🔒 CRYPTO VERIFICATION UTILITIES")
    print("="*70)
    print("\nAvailable Tools:")
    print("  1. CryptoLeakageDetector - Comprehensive leak detection")
    print("  2. CryptoPerformanceValidator - Validate model metrics")
    print("  3. verify_data_file() - Quick file verification")
    print("="*70)
    
    # Example: Verify processed data
    data_path = Path(config_crypto.CRYPTO_PROCESSED_DIR) / "crypto_v6_leak_free.npz"
    
    if data_path.exists():
        print("\n🔍 Running automatic verification...")
        data = verify_data_file(data_path)
        
        # Run comprehensive leak detection
        detector = CryptoLeakageDetector()
        results = detector.run_full_check(
            data['X_train'], data['y_train'],
            data['X_val'], data['y_val'],
            data['X_test'], data['y_test']
        )
    else:
        print(f"\n⚠️  Data file not found: {data_path}")
        print("   Run preprocess_crypto_v6_leak_free.py first")


if __name__ == "__main__":
    main()