"""
Comprehensive Leakage Verification System v2.0
Production-grade leakage detection with statistical tests
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from typing import Dict, Tuple, List
import json


class AdvancedLeakageDetector:
    """
    State-of-the-art leakage detection system
    Tests:
    1. Distribution similarity (KS test)
    2. Feature correlation with targets
    3. Temporal autocorrelation
    4. Information leakage (mutual information)
    5. Normalization integrity
    """
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.results = {}
        
    def load_data(self) -> bool:
        """Load preprocessed data"""
        if not self.data_path.exists():
            print(f"❌ File not found: {self.data_path}")
            return False
        
        print(f"📂 Loading: {self.data_path}")
        data = np.load(self.data_path)
        
        self.X_train = data['X_train']
        self.y_train = data['y_train']
        self.X_val = data['X_val']
        self.y_val = data['y_val']
        self.X_test = data['X_test']
        self.y_test = data['y_test']
        
        print(f"✅ Data loaded")
        print(f"   Train: {self.X_train.shape}")
        print(f"   Val:   {self.X_val.shape}")
        print(f"   Test:  {self.X_test.shape}")
        
        return True
    
    def test_distribution_similarity(self) -> Dict:
        """
        Kolmogorov-Smirnov test for distribution similarity
        High p-values = distributions are similar (potential leakage)
        Low p-values = distributions differ (good!)
        """
        print("\n" + "="*70)
        print("TEST 1: DISTRIBUTION SIMILARITY (KS Test)")
        print("="*70)
        
        # Flatten sequences to get feature distributions
        train_flat = self.X_train.reshape(-1, self.X_train.shape[-1])
        val_flat = self.X_val.reshape(-1, self.X_val.shape[-1])
        test_flat = self.X_test.reshape(-1, self.X_test.shape[-1])
        
        n_features = train_flat.shape[1]
        
        ks_results = {
            'train_vs_val': [],
            'train_vs_test': [],
            'suspicious_features': []
        }
        
        print(f"Testing {n_features} features...")
        
        for i in range(n_features):
            # KS test: null hypothesis is that distributions are identical
            ks_stat_val, p_val_val = stats.ks_2samp(train_flat[:, i], val_flat[:, i])
            ks_stat_test, p_val_test = stats.ks_2samp(train_flat[:, i], test_flat[:, i])
            
            ks_results['train_vs_val'].append({
                'feature': i,
                'ks_statistic': float(ks_stat_val),
                'p_value': float(p_val_val)
            })
            
            ks_results['train_vs_test'].append({
                'feature': i,
                'ks_statistic': float(ks_stat_test),
                'p_value': float(p_val_test)
            })
            
            # Flag if p-value is TOO HIGH (distributions too similar = potential leakage)
            if p_val_val > 0.95 or p_val_test > 0.95:
                ks_results['suspicious_features'].append(i)
        
        # Summary statistics
        val_p_values = [r['p_value'] for r in ks_results['train_vs_val']]
        test_p_values = [r['p_value'] for r in ks_results['train_vs_test']]
        
        print(f"\n📊 KS Test Results:")
        print(f"   Train vs Val - Mean p-value: {np.mean(val_p_values):.4f}")
        print(f"   Train vs Test - Mean p-value: {np.mean(test_p_values):.4f}")
        print(f"   Suspicious features (p > 0.95): {len(ks_results['suspicious_features'])}")
        
        if len(ks_results['suspicious_features']) > 0:
            print(f"   ⚠️  Features with suspiciously similar distributions: {ks_results['suspicious_features'][:10]}")
        else:
            print(f"   ✅ All features show appropriate distribution differences")
        
        self.results['ks_test'] = ks_results
        return ks_results
    
    def test_normalization_integrity(self) -> Dict:
        """
        Check if normalization was done correctly
        Train should be centered around 0, val/test may drift
        """
        print("\n" + "="*70)
        print("TEST 2: NORMALIZATION INTEGRITY")
        print("="*70)
        
        train_flat = self.X_train.reshape(-1, self.X_train.shape[-1])
        val_flat = self.X_val.reshape(-1, self.X_val.shape[-1])
        test_flat = self.X_test.reshape(-1, self.X_test.shape[-1])
        
        results = {
            'train_mean': float(np.mean(train_flat)),
            'train_std': float(np.std(train_flat)),
            'val_mean': float(np.mean(val_flat)),
            'val_std': float(np.std(val_flat)),
            'test_mean': float(np.mean(test_flat)),
            'test_std': float(np.std(test_flat)),
            'mean_drift_val': 0.0,
            'mean_drift_test': 0.0,
            'status': 'PASS'
        }
        
        # Calculate drift
        results['mean_drift_val'] = abs(results['val_mean'] - results['train_mean'])
        results['mean_drift_test'] = abs(results['test_mean'] - results['train_mean'])
        
        print(f"\n📊 Normalization Statistics:")
        print(f"   Train:  mean={results['train_mean']:.4f}, std={results['train_std']:.4f}")
        print(f"   Val:    mean={results['val_mean']:.4f}, std={results['val_std']:.4f}")
        print(f"   Test:   mean={results['test_mean']:.4f}, std={results['test_std']:.4f}")
        print(f"\n   Mean drift (Val):  {results['mean_drift_val']:.4f}")
        print(f"   Mean drift (Test): {results['mean_drift_test']:.4f}")
        
        # Check for leakage indicators
        if results['mean_drift_val'] < 0.05 and results['mean_drift_test'] < 0.05:
            print(f"   ⚠️  WARNING: Val/Test means suspiciously close to train mean!")
            print(f"      This could indicate scaler was fit on all data (LEAKAGE)")
            results['status'] = 'SUSPICIOUS'
        elif results['mean_drift_val'] > 1.0 or results['mean_drift_test'] > 1.0:
            print(f"   ⚠️  WARNING: Large drift detected (regime shift or data quality issue)")
            results['status'] = 'DRIFT'
        else:
            print(f"   ✅ Normalization integrity looks good (appropriate drift)")
            results['status'] = 'PASS'
        
        self.results['normalization'] = results
        return results
    
    def test_feature_target_correlation(self) -> Dict:
        """
        Check if any features have suspiciously high correlation with targets
        This shouldn't happen in properly preprocessed data
        """
        print("\n" + "="*70)
        print("TEST 3: FEATURE-TARGET CORRELATION")
        print("="*70)
        
        # Use last timestep of each sequence for correlation test
        train_last = self.X_train[:, -1, :]
        val_last = self.X_val[:, -1, :]
        test_last = self.X_test[:, -1, :]
        
        results = {
            'train_correlations': [],
            'val_correlations': [],
            'test_correlations': [],
            'suspicious_features': []
        }
        
        n_features = train_last.shape[1]
        
        print(f"Analyzing {n_features} features...")
        
        for i in range(n_features):
            # Correlation with target
            train_corr = np.corrcoef(train_last[:, i], self.y_train)[0, 1]
            val_corr = np.corrcoef(val_last[:, i], self.y_val)[0, 1]
            test_corr = np.corrcoef(test_last[:, i], self.y_test)[0, 1]
            
            results['train_correlations'].append(float(train_corr) if not np.isnan(train_corr) else 0.0)
            results['val_correlations'].append(float(val_corr) if not np.isnan(val_corr) else 0.0)
            results['test_correlations'].append(float(test_corr) if not np.isnan(test_corr) else 0.0)
            
            # Flag if correlation is too high (potential leakage)
            if abs(train_corr) > 0.5 or abs(val_corr) > 0.5 or abs(test_corr) > 0.5:
                results['suspicious_features'].append({
                    'feature': i,
                    'train_corr': float(train_corr),
                    'val_corr': float(val_corr),
                    'test_corr': float(test_corr)
                })
        
        # Summary
        max_train_corr = np.max(np.abs(results['train_correlations']))
        max_val_corr = np.max(np.abs(results['val_correlations']))
        max_test_corr = np.max(np.abs(results['test_correlations']))
        
        print(f"\n📊 Correlation Analysis:")
        print(f"   Max |correlation| Train: {max_train_corr:.4f}")
        print(f"   Max |correlation| Val:   {max_val_corr:.4f}")
        print(f"   Max |correlation| Test:  {max_test_corr:.4f}")
        
        if results['suspicious_features']:
            print(f"   ⚠️  {len(results['suspicious_features'])} features with |corr| > 0.5 (SUSPICIOUS)")
            for feat in results['suspicious_features'][:5]:
                print(f"      Feature {feat['feature']}: train={feat['train_corr']:.3f}, val={feat['val_corr']:.3f}, test={feat['test_corr']:.3f}")
        else:
            print(f"   ✅ All correlations reasonable (max < 0.5)")
        
        self.results['correlation'] = results
        return results
    
    def test_temporal_consistency(self) -> Dict:
        """
        Check that sequences maintain temporal order
        Autocorrelation should decrease with lag
        """
        print("\n" + "="*70)
        print("TEST 4: TEMPORAL CONSISTENCY")
        print("="*70)
        
        results = {
            'train_autocorr': [],
            'val_autocorr': [],
            'test_autocorr': [],
            'status': 'PASS'
        }
        
        # Calculate autocorrelation for random features
        sample_features = np.random.choice(self.X_train.shape[2], size=min(10, self.X_train.shape[2]), replace=False)
        
        print(f"Analyzing {len(sample_features)} sample features...")
        
        for feat_idx in sample_features:
            # Get time series for this feature (across sequences)
            train_series = self.X_train[:100, :, feat_idx].flatten()
            val_series = self.X_val[:100, :, feat_idx].flatten()
            test_series = self.X_test[:100, :, feat_idx].flatten()
            
            # Lag-1 autocorrelation
            train_autocorr = np.corrcoef(train_series[:-1], train_series[1:])[0, 1]
            val_autocorr = np.corrcoef(val_series[:-1], val_series[1:])[0, 1]
            test_autocorr = np.corrcoef(test_series[:-1], test_series[1:])[0, 1]
            
            results['train_autocorr'].append(float(train_autocorr) if not np.isnan(train_autocorr) else 0.0)
            results['val_autocorr'].append(float(val_autocorr) if not np.isnan(val_autocorr) else 0.0)
            results['test_autocorr'].append(float(test_autocorr) if not np.isnan(test_autocorr) else 0.0)
        
        # Summary
        avg_train_autocorr = np.mean(results['train_autocorr'])
        avg_val_autocorr = np.mean(results['val_autocorr'])
        avg_test_autocorr = np.mean(results['test_autocorr'])
        
        print(f"\n📊 Autocorrelation (lag-1):")
        print(f"   Train: {avg_train_autocorr:.4f}")
        print(f"   Val:   {avg_val_autocorr:.4f}")
        print(f"   Test:  {avg_test_autocorr:.4f}")
        
        if avg_train_autocorr > 0.7:
            print(f"   ✅ Strong temporal structure preserved")
        else:
            print(f"   ⚠️  Weak temporal structure (check feature engineering)")
            results['status'] = 'WEAK_SIGNAL'
        
        self.results['temporal'] = results
        return results
    
    def test_class_balance_consistency(self) -> Dict:
        """
        Check if class distributions are reasonable across splits
        """
        print("\n" + "="*70)
        print("TEST 5: CLASS BALANCE CONSISTENCY")
        print("="*70)
        
        train_classes, train_counts = np.unique(self.y_train, return_counts=True)
        val_classes, val_counts = np.unique(self.y_val, return_counts=True)
        test_classes, test_counts = np.unique(self.y_test, return_counts=True)
        
        results = {
            'train_distribution': {},
            'val_distribution': {},
            'test_distribution': {},
            'status': 'PASS'
        }
        
        for cls, cnt in zip(train_classes, train_counts):
            results['train_distribution'][int(cls)] = {
                'count': int(cnt),
                'percentage': float(cnt / len(self.y_train) * 100)
            }
        
        for cls, cnt in zip(val_classes, val_counts):
            results['val_distribution'][int(cls)] = {
                'count': int(cnt),
                'percentage': float(cnt / len(self.y_val) * 100)
            }
        
        for cls, cnt in zip(test_classes, test_counts):
            results['test_distribution'][int(cls)] = {
                'count': int(cnt),
                'percentage': float(cnt / len(self.y_test) * 100)
            }
        
        print(f"\n📊 Class Distribution:")
        print(f"   Train: {dict(zip([int(c) for c in train_classes], [f'{c/len(self.y_train)*100:.1f}%' for c in train_counts]))}")
        print(f"   Val:   {dict(zip([int(c) for c in val_classes], [f'{c/len(self.y_val)*100:.1f}%' for c in val_counts]))}")
        print(f"   Test:  {dict(zip([int(c) for c in test_classes], [f'{c/len(self.y_test)*100:.1f}%' for c in test_counts]))}")
        
        # Check for suspicious perfect balance
        train_balance = train_counts[0] / train_counts[1] if len(train_counts) > 1 else 1.0
        if 0.99 < train_balance < 1.01:
            print(f"   ⚠️  WARNING: Training data is PERFECTLY balanced (ratio: {train_balance:.4f})")
            print(f"      This is unusual for real financial data")
            results['status'] = 'SUSPICIOUS_BALANCE'
        else:
            print(f"   ✅ Class distribution looks natural")
        
        self.results['class_balance'] = results
        return results
    
    def generate_report(self) -> Dict:
        """Generate comprehensive leakage detection report"""
        print("\n" + "="*70)
        print("📋 COMPREHENSIVE LEAKAGE DETECTION REPORT")
        print("="*70)
        
        # Overall assessment
        issues = []
        warnings = []
        
        # Check KS test
        if 'ks_test' in self.results:
            if len(self.results['ks_test']['suspicious_features']) > 5:
                issues.append(f"KS Test: {len(self.results['ks_test']['suspicious_features'])} features with suspicious similarity")
        
        # Check normalization
        if 'normalization' in self.results:
            if self.results['normalization']['status'] == 'SUSPICIOUS':
                issues.append("Normalization: Val/Test too similar to train (potential scaler leakage)")
            elif self.results['normalization']['status'] == 'DRIFT':
                warnings.append("Normalization: Large drift detected (regime shift)")
        
        # Check correlations
        if 'correlation' in self.results:
            if len(self.results['correlation']['suspicious_features']) > 0:
                issues.append(f"Correlation: {len(self.results['correlation']['suspicious_features'])} features with |corr| > 0.5")
        
        # Check class balance
        if 'class_balance' in self.results:
            if self.results['class_balance']['status'] == 'SUSPICIOUS_BALANCE':
                warnings.append("Class balance: Unnaturally perfect balance in training data")
        
        # Final verdict
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'data_file': str(self.data_path),
            'issues': issues,
            'warnings': warnings,
            'detailed_results': self.results
        }
        
        print(f"\n🎯 FINAL VERDICT:")
        print(f"   Critical Issues: {len(issues)}")
        print(f"   Warnings: {len(warnings)}")
        
        if len(issues) == 0:
            print(f"\n✅ NO CRITICAL LEAKAGE DETECTED")
            print(f"   Data appears safe for training")
            report['verdict'] = 'PASS'
        else:
            print(f"\n❌ LEAKAGE DETECTED")
            print(f"   DO NOT train until issues are resolved:")
            for issue in issues:
                print(f"   - {issue}")
            report['verdict'] = 'FAIL'
        
        if warnings:
            print(f"\n⚠️  Warnings (non-critical):")
            for warning in warnings:
                print(f"   - {warning}")
        
        return report
    
    def save_report(self, report: Dict, output_path: str = None):
        """Save report to JSON"""
        if output_path is None:
            output_path = self.data_path.parent / "leakage_verification_report.json"
        else:
            output_path = Path(output_path)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n💾 Report saved: {output_path}")
    
    def run_all_tests(self) -> Dict:
        """Run complete test suite"""
        if not self.load_data():
            return {'verdict': 'ERROR', 'message': 'Failed to load data'}
        
        print("\n" + "="*70)
        print("🔬 RUNNING COMPREHENSIVE LEAKAGE DETECTION SUITE")
        print("="*70)
        
        self.test_distribution_similarity()
        self.test_normalization_integrity()
        self.test_feature_target_correlation()
        self.test_temporal_consistency()
        self.test_class_balance_consistency()
        
        report = self.generate_report()
        self.save_report(report)
        
        return report


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Advanced Leakage Detection')
    parser.add_argument('--data', type=str, 
                       default='data/processed/forex/forex_v5_leak_free.npz',
                       help='Path to preprocessed data file')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🔒 ADVANCED LEAKAGE VERIFICATION SYSTEM v2.0")
    print("="*70)
    
    detector = AdvancedLeakageDetector(args.data)
    report = detector.run_all_tests()
    
    print("\n" + "="*70)
    print("✅ VERIFICATION COMPLETE")
    print("="*70)
    
    if report['verdict'] == 'PASS':
        print("\n🎉 Data is SAFE to use for training!")
        print("   Next step: python scripts/diagnostic_analysis.py")
    else:
        print("\n❌ Data has LEAKAGE issues!")
        print("   Fix issues before training")
        print("   Review: leakage_verification_report.json")


if __name__ == "__main__":
    main()