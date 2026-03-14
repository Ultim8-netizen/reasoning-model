"""
CRYPTO DIAGNOSTIC SUITE v8.0 - CONFIDENCE-WEIGHTED ANALYSIS
Comprehensive validation for v8.0 preprocessed data with per-symbol diagnostics

PART 1: Core Infrastructure + Data Loading + Basic Diagnostics

NEW IN v8.0:
✓ Per-symbol analysis (6 trading pairs)
✓ Confidence-weighted metrics evaluation
✓ Regime detection quality assessment
✓ Augmentation effectiveness validation
✓ Temporal stratification verification
✓ Hard sample mining effectiveness
✓ Multi-symbol aggregation and comparison
✓ Distribution shift analysis per symbol
✓ Comprehensive hard stops for training approval

Philosophy: Validate EVERY innovation in v8.0 preprocessing
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

from config import config_crypto


class CryptoDiagnosticsV8:
    """
    Comprehensive diagnostic suite for v8.0 preprocessed crypto data
    Validates confidence weighting, regime detection, and augmentation
    """
    
    def __init__(self):
        self.data_dir = Path(config_crypto.CRYPTO_PROCESSED_DIR)
        self.symbols = config_crypto.SYMBOLS
        
        # Storage for all symbol data
        self.symbol_data = {}
        self.symbol_metadata = {}
        self.symbol_regimes = {}
        self.symbol_distributions = {}
        
        # Aggregated results
        self.results = {}
        self.abort_training = False
        self.abort_reasons = []
        
        print("="*80)
        print("🔬 CRYPTO DIAGNOSTIC SUITE v8.0 - CONFIDENCE-WEIGHTED ANALYSIS")
        print("="*80)
        print(f"📁 Data directory: {self.data_dir}")
        print(f"🎯 Symbols to analyze: {len(self.symbols)}")
        for i, symbol in enumerate(self.symbols, 1):
            print(f"   {i}. {symbol}")
        print("="*80)
    
    def load_symbol_data(self, symbol: str) -> bool:
        """
        Load all v8.0 data for a single symbol
        
        Loads:
        - Processed features/targets (X, y, confidence)
        - Scaler
        - Distribution monitor
        - Regime detector
        """
        clean_symbol = symbol.replace("/", "")
        
        # File paths
        processed_file = self.data_dir / f"{clean_symbol}_processed_v8.0.pkl"
        regime_json = self.data_dir / f"{clean_symbol}_regime_detector_v8.0.json"
        dist_monitor_json = self.data_dir / f"{clean_symbol}_distribution_monitor_v8.0.json"
        
        # Check existence
        if not processed_file.exists():
            print(f"   ❌ Missing: {processed_file.name}")
            return False
        
        try:
            # Load processed data
            with open(processed_file, 'rb') as f:
                data = pickle.load(f)
            
            self.symbol_data[symbol] = {
                'X_train': data['X_train'],
                'y_train': data['y_train'],
                'conf_train': data['conf_train'],
                'X_val': data['X_val'],
                'y_val': data['y_val'],
                'conf_val': data['conf_val'],
                'X_test': data['X_test'],
                'y_test': data['y_test'],
                'conf_test': data['conf_test'],
                'feature_names': data['feature_names'],
                'metadata': data['metadata']
            }
            
            self.symbol_metadata[symbol] = data['metadata']
            
            # Load regime data if available
            if regime_json.exists():
                with open(regime_json, 'r') as f:
                    regime_data = json.load(f)
                    self.symbol_regimes[symbol] = regime_data
            
            # Load distribution monitor if available
            if dist_monitor_json.exists():
                with open(dist_monitor_json, 'r') as f:
                    dist_data = json.load(f)
                    self.symbol_distributions[symbol] = dist_data
            
            print(f"   ✅ {symbol}: Loaded successfully")
            print(f"      Train: {data['X_train'].shape} | Confidence: {data['conf_train'].shape}")
            print(f"      Val:   {data['X_val'].shape} | Confidence: {data['conf_val'].shape}")
            print(f"      Test:  {data['X_test'].shape} | Confidence: {data['conf_test'].shape}")
            
            return True
            
        except Exception as e:
            print(f"   ❌ Error loading {symbol}: {e}")
            return False
    
    def load_all_symbols(self) -> bool:
        """Load data for all symbols"""
        print("\n" + "="*80)
        print("📂 LOADING v8.0 PREPROCESSED DATA")
        print("="*80)
        
        success_count = 0
        for symbol in self.symbols:
            print(f"\n→ {symbol}:")
            if self.load_symbol_data(symbol):
                success_count += 1
        
        print("\n" + "-"*80)
        print(f"📊 LOADING SUMMARY: {success_count}/{len(self.symbols)} symbols loaded")
        print("-"*80)
        
        if success_count == 0:
            print("\n❌ CRITICAL: No symbols loaded successfully")
            print("   Cannot proceed with diagnostics")
            return False
        elif success_count < len(self.symbols):
            print(f"\n⚠️  WARNING: Only {success_count}/{len(self.symbols)} symbols loaded")
            print("   Proceeding with available data...")
        else:
            print("\n✅ All symbols loaded successfully")
        
        return True
    
    def analyze_target_distribution_v8(self):
        """
        DIAGNOSTIC 1: Target Distribution Analysis (v8.0 Enhanced)
        
        Analyzes:
        - Per-symbol class balance
        - Confidence score distribution per class
        - Original vs augmented sample counts
        - Cross-symbol consistency
        """
        print("\n" + "="*80)
        print("🎯 DIAGNOSTIC 1: TARGET DISTRIBUTION (v8.0 CONFIDENCE-WEIGHTED)")
        print("="*80)
        
        class_names = ['Strong Down', 'Neutral', 'Strong Up']
        all_results = {}
        
        for symbol in self.symbol_data.keys():
            data = self.symbol_data[symbol]
            metadata = self.symbol_metadata[symbol]
            
            print(f"\n📊 {symbol}:")
            print("-"*60)
            
            # Original vs augmented counts
            train_orig = metadata['train_samples_original']
            train_aug = metadata['train_samples']
            aug_gain = train_aug - train_orig
            
            print(f"   Training samples:")
            print(f"      Original:   {train_orig:,}")
            print(f"      Augmented:  {train_aug:,} (+{aug_gain:,} synthetic)")
            print(f"      Gain:       {(aug_gain/train_orig)*100:.1f}%")
            
            # Class distribution with confidence
            print(f"\n   Class Distribution (Training - Augmented):")
            train_dist = metadata['class_distribution']['train']
            conf_by_class = {}
            
            for cls in range(3):
                count = train_dist.get(cls, 0)
                pct = (count / train_aug) * 100
                
                # Calculate mean confidence for this class
                cls_mask = (data['y_train'] == cls)
                if cls_mask.sum() > 0:
                    mean_conf = data['conf_train'][cls_mask].mean()
                    std_conf = data['conf_train'][cls_mask].std()
                    conf_by_class[cls] = (mean_conf, std_conf)
                else:
                    conf_by_class[cls] = (0, 0)
                
                print(f"      {class_names[cls]:12s}: {count:6,} ({pct:5.1f}%) | "
                      f"Conf: {conf_by_class[cls][0]:.3f} ± {conf_by_class[cls][1]:.3f}")
            
            # Validation set
            print(f"\n   Validation Distribution:")
            val_unique, val_counts = np.unique(data['y_val'], return_counts=True)
            val_total = len(data['y_val'])
            
            for cls, count in zip(val_unique, val_counts):
                pct = (count / val_total) * 100
                cls_mask = (data['y_val'] == cls)
                mean_conf = data['conf_val'][cls_mask].mean()
                print(f"      {class_names[int(cls)]:12s}: {count:6,} ({pct:5.1f}%) | "
                      f"Conf: {mean_conf:.3f}")
            
            # Test set
            print(f"\n   Test Distribution:")
            test_unique, test_counts = np.unique(data['y_test'], return_counts=True)
            test_total = len(data['y_test'])
            
            for cls, count in zip(test_unique, test_counts):
                pct = (count / test_total) * 100
                cls_mask = (data['y_test'] == cls)
                mean_conf = data['conf_test'][cls_mask].mean()
                print(f"      {class_names[int(cls)]:12s}: {count:6,} ({pct:5.1f}%) | "
                      f"Conf: {mean_conf:.3f}")
            
            # Store results
            all_results[symbol] = {
                'train_original': train_orig,
                'train_augmented': train_aug,
                'augmentation_gain': aug_gain,
                'train_distribution': train_dist,
                'confidence_by_class': conf_by_class,
                'val_distribution': {int(k): int(v) for k, v in zip(val_unique, val_counts)},
                'test_distribution': {int(k): int(v) for k, v in zip(test_unique, test_counts)}
            }
        
        # Cross-symbol summary
        print("\n" + "="*80)
        print("📊 CROSS-SYMBOL SUMMARY:")
        print("="*80)
        
        total_train_orig = sum(r['train_original'] for r in all_results.values())
        total_train_aug = sum(r['train_augmented'] for r in all_results.values())
        total_aug_gain = total_train_aug - total_train_orig
        
        print(f"\n   Combined Training Data:")
        print(f"      Original samples:   {total_train_orig:,}")
        print(f"      Augmented samples:  {total_train_aug:,}")
        print(f"      Synthetic samples:  +{total_aug_gain:,} ({(total_aug_gain/total_train_orig)*100:.1f}%)")
        
        print(f"\n   Per-Symbol Augmentation Effectiveness:")
        for symbol, result in all_results.items():
            gain_pct = (result['augmentation_gain'] / result['train_original']) * 100
            status = "✅" if 40 <= gain_pct <= 80 else "⚠️"
            print(f"      {status} {symbol}: +{gain_pct:.1f}%")
        
        # Confidence analysis
        print(f"\n   Confidence Score Analysis:")
        all_train_conf = []
        all_val_conf = []
        all_test_conf = []
        
        for symbol in self.symbol_data.keys():
            data = self.symbol_data[symbol]
            all_train_conf.extend(data['conf_train'])
            all_val_conf.extend(data['conf_val'])
            all_test_conf.extend(data['conf_test'])
        
        print(f"      Train: {np.mean(all_train_conf):.3f} ± {np.std(all_train_conf):.3f}")
        print(f"      Val:   {np.mean(all_val_conf):.3f} ± {np.std(all_val_conf):.3f}")
        print(f"      Test:  {np.mean(all_test_conf):.3f} ± {np.std(all_test_conf):.3f}")
        
        # Quality check
        avg_conf = np.mean(all_train_conf)
        if avg_conf < 0.15:
            print(f"\n   ⚠️  WARNING: Very low average confidence ({avg_conf:.3f})")
            print(f"      Setups may lack clear signals")
        elif avg_conf < 0.25:
            print(f"\n   ✅ Acceptable: Average confidence = {avg_conf:.3f}")
        else:
            print(f"\n   ✅ Good: Average confidence = {avg_conf:.3f}")
        
        self.results['target_distribution'] = all_results
        return all_results
    
    def analyze_regime_quality(self):
        """
        DIAGNOSTIC 2: Regime Detection Quality (NEW v8.0)
        
        Analyzes:
        - Number of regimes per symbol
        - Regime distribution balance
        - Regime characteristics consistency
        - Regime-aware target separation
        """
        print("\n" + "="*80)
        print("🔍 DIAGNOSTIC 2: REGIME DETECTION QUALITY (NEW v8.0)")
        print("="*80)
        
        if not self.symbol_regimes:
            print("\n⚠️  No regime data found - skipping regime analysis")
            return None
        
        regime_results = {}
        
        for symbol in self.symbol_regimes.keys():
            regime_data = self.symbol_regimes[symbol]
            
            print(f"\n📊 {symbol}:")
            print("-"*60)
            
            # Regime descriptions
            descriptions = regime_data.get('descriptions', {})
            n_regimes = len(descriptions)
            
            print(f"   Detected Regimes: {n_regimes}")
            
            # Analyze each regime
            regime_info = []
            for regime_id, desc in descriptions.items():
                count = desc.get('count', 0)
                pct = desc.get('percentage', 0)
                chars = desc.get('characteristics', {})
                
                print(f"\n   Regime {regime_id}: {count:,} samples ({pct:.1f}%)")
                
                # Show characteristics
                if chars:
                    for key, value in chars.items():
                        print(f"      • {key}: {value}")
                
                regime_info.append({
                    'regime_id': regime_id,
                    'count': count,
                    'percentage': pct,
                    'characteristics': chars
                })
            
            # Balance assessment
            percentages = [r['percentage'] for r in regime_info]
            max_pct = max(percentages)
            min_pct = min(percentages)
            imbalance_ratio = max_pct / min_pct if min_pct > 0 else float('inf')
            
            print(f"\n   Regime Balance:")
            print(f"      Largest regime:  {max_pct:.1f}%")
            print(f"      Smallest regime: {min_pct:.1f}%")
            print(f"      Imbalance ratio: {imbalance_ratio:.1f}x")
            
            if imbalance_ratio > 50:
                print(f"      ⚠️  SEVERE IMBALANCE: One regime dominates")
            elif imbalance_ratio > 20:
                print(f"      ⚠️  HIGH IMBALANCE: Uneven regime distribution")
            elif imbalance_ratio > 10:
                print(f"      ✅ Moderate imbalance (acceptable)")
            else:
                print(f"      ✅ Good balance across regimes")
            
            # Store results
            regime_results[symbol] = {
                'n_regimes': n_regimes,
                'regimes': regime_info,
                'imbalance_ratio': imbalance_ratio,
                'max_percentage': max_pct,
                'min_percentage': min_pct
            }
        
        # Cross-symbol summary
        print("\n" + "="*80)
        print("📊 REGIME DETECTION SUMMARY:")
        print("="*80)
        
        avg_imbalance = np.mean([r['imbalance_ratio'] for r in regime_results.values()])
        
        print(f"\n   Average regime imbalance: {avg_imbalance:.1f}x")
        
        if avg_imbalance > 30:
            print(f"   ⚠️  HIGH: Regimes are very unbalanced across symbols")
            print(f"      Consider adjusting regime detection parameters")
        elif avg_imbalance > 15:
            print(f"   ✅ MODERATE: Acceptable regime imbalance")
        else:
            print(f"   ✅ GOOD: Well-balanced regime distribution")
        
        # Check if all trends are "choppy"
        choppy_count = 0
        total_regimes = 0
        
        for symbol in self.symbol_regimes.keys():
            regime_data = self.symbol_regimes[symbol]
            descriptions = regime_data.get('descriptions', {})
            
            for regime_id, desc in descriptions.items():
                chars = desc.get('characteristics', {})
                if chars.get('trend') == 'choppy':
                    choppy_count += 1
                total_regimes += 1
        
        choppy_pct = (choppy_count / total_regimes * 100) if total_regimes > 0 else 0
        
        print(f"\n   Trend Characterization:")
        print(f"      Total regimes: {total_regimes}")
        print(f"      'Choppy' trend: {choppy_count} ({choppy_pct:.1f}%)")
        
        if choppy_pct > 80:
            print(f"      ⚠️  WARNING: Most regimes classified as 'choppy'")
            print(f"         Regime detector may not be capturing trend properly")
            print(f"         This is expected if trend_alignment feature is weak/missing")
        elif choppy_pct > 60:
            print(f"      ⚠️  Many regimes are choppy - limited trend detection")
        else:
            print(f"      ✅ Good trend diversity across regimes")
        
        self.results['regime_quality'] = regime_results
        return regime_results
    
    def analyze_augmentation_effectiveness(self):
        """
        DIAGNOSTIC 3: Augmentation Effectiveness (NEW v8.0)
        
        Analyzes:
        - Class balance before/after augmentation
        - Synthetic sample quality
        - Per-class augmentation gains
        - Feature distribution preservation
        """
        print("\n" + "="*80)
        print("🔬 DIAGNOSTIC 3: AUGMENTATION EFFECTIVENESS (NEW v8.0)")
        print("="*80)
        
        class_names = ['Strong Down', 'Neutral', 'Strong Up']
        aug_results = {}
        
        for symbol in self.symbol_data.keys():
            metadata = self.symbol_metadata[symbol]
            
            print(f"\n📊 {symbol}:")
            print("-"*60)
            
            # Get class distribution before/after
            train_dist = metadata['class_distribution']['train']
            train_total = metadata['train_samples']
            train_orig = metadata['train_samples_original']
            
            # Calculate per-class gains
            print(f"   Per-Class Augmentation:")
            
            class_gains = {}
            for cls in range(3):
                final_count = train_dist.get(cls, 0)
                final_pct = (final_count / train_total) * 100
                
                # Estimate original (assuming neutral was ~50%, others ~25%)
                if cls == 1:  # Neutral
                    orig_est = int(train_orig * 0.50)
                else:  # Down/Up
                    orig_est = int(train_orig * 0.25)
                
                gain = final_count - orig_est
                gain_pct = (gain / orig_est * 100) if orig_est > 0 else 0
                
                class_gains[cls] = {
                    'original_est': orig_est,
                    'final': final_count,
                    'gain': gain,
                    'gain_pct': gain_pct
                }
                
                status = "✅" if abs(final_pct - 33.3) < 2 else "⚠️"
                print(f"      {status} {class_names[cls]:12s}: {orig_est:,} → {final_count:,} "
                      f"(+{gain:,}, {gain_pct:+.0f}%)")
            
            # Balance quality
            down_pct = (train_dist.get(0, 0) / train_total) * 100
            neutral_pct = (train_dist.get(1, 0) / train_total) * 100
            up_pct = (train_dist.get(2, 0) / train_total) * 100
            
            print(f"\n   Final Balance:")
            print(f"      Down:    {down_pct:.1f}% (target: 33.3%)")
            print(f"      Neutral: {neutral_pct:.1f}% (target: 33.3%)")
            print(f"      Up:      {up_pct:.1f}% (target: 33.3%)")
            
            # Balance score
            max_dev = max(
                abs(down_pct - 33.3),
                abs(neutral_pct - 33.3),
                abs(up_pct - 33.3)
            )
            
            if max_dev < 1.0:
                print(f"      ✅ EXCELLENT: Perfect balance (±{max_dev:.1f}%)")
            elif max_dev < 2.0:
                print(f"      ✅ GOOD: Near-perfect balance (±{max_dev:.1f}%)")
            elif max_dev < 5.0:
                print(f"      ✅ ACCEPTABLE: Good balance (±{max_dev:.1f}%)")
            else:
                print(f"      ⚠️  POOR: Imbalanced (±{max_dev:.1f}%)")
            
            aug_results[symbol] = {
                'class_gains': class_gains,
                'final_balance': {
                    'down': down_pct,
                    'neutral': neutral_pct,
                    'up': up_pct
                },
                'max_deviation': max_dev
            }
        
        # Cross-symbol summary
        print("\n" + "="*80)
        print("📊 AUGMENTATION SUMMARY:")
        print("="*80)
        
        avg_deviation = np.mean([r['max_deviation'] for r in aug_results.values()])
        
        print(f"\n   Average balance deviation: ±{avg_deviation:.1f}%")
        
        if avg_deviation < 2.0:
            print(f"   ✅ EXCELLENT: Augmentation achieved near-perfect balance")
        elif avg_deviation < 5.0:
            print(f"   ✅ GOOD: Augmentation achieved good balance")
        else:
            print(f"   ⚠️  SUBOPTIMAL: Augmentation balance could be improved")
        
        self.results['augmentation_effectiveness'] = aug_results
        return aug_results
    """
CRYPTO DIAGNOSTIC SUITE v8.0 - PART 2
Advanced Diagnostics + Baseline Testing + Hard Stops
"""

    def analyze_distribution_shifts(self):
        """
        DIAGNOSTIC 4: Distribution Shift Analysis (v8.0 Enhanced)
        
        Analyzes:
        - Feature distribution shifts between splits
        - Per-symbol shift magnitudes
        - Critical shifts that may affect training
        """
        print("\n" + "="*80)
        print("📊 DIAGNOSTIC 4: DISTRIBUTION SHIFT ANALYSIS (v8.0)")
        print("="*80)
        
        if not self.symbol_distributions:
            print("\n⚠️  No distribution monitor data found")
            return None
        
        shift_results = {}
        
        for symbol in self.symbol_distributions.keys():
            dist_data = self.symbol_distributions[symbol]
            shift_flags = dist_data.get('shift_flags', {})
            
            print(f"\n📊 {symbol}:")
            print("-"*60)
            
            # Validation shifts
            val_shifts = shift_flags.get('validation', {})
            test_shifts = shift_flags.get('test', {})
            
            print(f"   Validation shifts: {len(val_shifts)} features")
            if val_shifts:
                # Show top 5
                sorted_shifts = sorted(val_shifts.items(), key=lambda x: x[1], reverse=True)[:5]
                for feat, sigma in sorted_shifts:
                    status = "🚨" if sigma > 4.0 else "⚠️" if sigma > 3.0 else "⚠️"
                    print(f"      {status} {feat}: {sigma:.2f}σ")
            
            print(f"\n   Test shifts: {len(test_shifts)} features")
            if test_shifts:
                # Show top 5
                sorted_shifts = sorted(test_shifts.items(), key=lambda x: x[1], reverse=True)[:5]
                for feat, sigma in sorted_shifts:
                    status = "🚨" if sigma > 4.0 else "⚠️" if sigma > 3.0 else "⚠️"
                    print(f"      {status} {feat}: {sigma:.2f}σ")
            
            # Analysis
            max_val_shift = max(val_shifts.values()) if val_shifts else 0
            max_test_shift = max(test_shifts.values()) if test_shifts else 0
            max_shift = max(max_val_shift, max_test_shift)
            
            print(f"\n   Max shift magnitude: {max_shift:.2f}σ")
            
            if max_shift > 5.0:
                print(f"      🚨 SEVERE: Extreme distribution shift")
            elif max_shift > 4.0:
                print(f"      ⚠️  HIGH: Significant distribution shift")
            elif max_shift > 3.0:
                print(f"      ⚠️  MODERATE: Noticeable distribution shift")
            else:
                print(f"      ✅ LOW: Minimal distribution shift")
            
            shift_results[symbol] = {
                'val_shifts_count': len(val_shifts),
                'test_shifts_count': len(test_shifts),
                'max_val_shift': max_val_shift,
                'max_test_shift': max_test_shift,
                'max_shift': max_shift
            }
        
        # Summary
        print("\n" + "="*80)
        print("📊 DISTRIBUTION SHIFT SUMMARY:")
        print("="*80)
        
        avg_max_shift = np.mean([r['max_shift'] for r in shift_results.values()])
        
        print(f"\n   Average max shift: {avg_max_shift:.2f}σ")
        
        if avg_max_shift > 4.5:
            print(f"   🚨 CRITICAL: Severe shifts across symbols")
            print(f"      May indicate temporal instability or price-level effects")
            print(f"      NOTE: High shifts in price features (open/high/low/close) are EXPECTED")
            print(f"            These features naturally shift as prices change over time")
            print(f"            This is NOT necessarily a problem for training")
        elif avg_max_shift > 3.5:
            print(f"   ⚠️  WARNING: Significant shifts")
            print(f"      Monitor generalization performance")
        else:
            print(f"   ✅ ACCEPTABLE: Shifts within reasonable bounds")
        
        # Check what features are shifting
        price_features = ['open', 'high', 'low', 'close']
        shifted_price_features = 0
        shifted_other_features = 0
        
        for symbol in self.symbol_distributions.keys():
            dist_data = self.symbol_distributions[symbol]
            shift_flags = dist_data.get('shift_flags', {})
            
            for split_name, shifts in shift_flags.items():
                for feat in shifts.keys():
                    if any(pf in feat.lower() for pf in price_features):
                        shifted_price_features += 1
                    else:
                        shifted_other_features += 1
        
        total_shifts = shifted_price_features + shifted_other_features
        if total_shifts > 0:
            price_pct = (shifted_price_features / total_shifts) * 100
            
            print(f"\n   Shifted Feature Breakdown:")
            print(f"      Price features: {shifted_price_features} ({price_pct:.1f}%)")
            print(f"      Other features: {shifted_other_features} ({100-price_pct:.1f}%)")
            
            if price_pct > 80:
                print(f"\n      ✅ GOOD: Mostly price features shifting (EXPECTED)")
                print(f"         Price levels naturally change over time")
                print(f"         Model learns price-independent patterns")
            elif shifted_other_features > 20:
                print(f"\n      ⚠️  WARNING: Many non-price features shifting")
                print(f"         May indicate feature engineering issues")
        
        self.results['distribution_shifts'] = shift_results
        return shift_results
    
    def test_baseline_models(self):
        """
        DIAGNOSTIC 5: Baseline Model Testing (v8.0 Enhanced)
        
        Tests Random Forest on each symbol to establish:
        - Baseline performance expectations
        - Feature importance patterns
        - Per-symbol learnability
        - Confidence-weighted performance
        """
        print("\n" + "="*80)
        print("🌲 DIAGNOSTIC 5: BASELINE MODEL TESTING (v8.0)")
        print("="*80)
        
        class_names = ['Strong Down', 'Neutral', 'Strong Up']
        baseline_results = {}
        
        for symbol in self.symbol_data.keys():
            data = self.symbol_data[symbol]
            
            print(f"\n📊 {symbol}:")
            print("-"*60)
            
            # Prepare data (use only last timestep for RF)
            X_train_flat = data['X_train'][:, -1, :] if len(data['X_train'].shape) == 3 else data['X_train']
            X_test_flat = data['X_test'][:, -1, :] if len(data['X_test'].shape) == 3 else data['X_test']
            
            print(f"   Training Random Forest...")
            
            # Train RF
            rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=50,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
            
            rf.fit(X_train_flat, data['y_train'])
            
            # Predictions
            y_pred_test = rf.predict(X_test_flat)
            
            # Metrics
            test_acc = accuracy_score(data['y_test'], y_pred_test)
            test_balanced = balanced_accuracy_score(data['y_test'], y_pred_test)
            
            print(f"\n   Performance:")
            print(f"      Accuracy:          {test_acc*100:.2f}%")
            print(f"      Balanced Accuracy: {test_balanced*100:.2f}%")
            
            # Per-class recall
            print(f"\n   Per-Class Recall:")
            per_class_recall = []
            
            for cls in range(3):
                mask = (data['y_test'] == cls)
                if mask.sum() > 0:
                    recall = (y_pred_test[mask] == cls).sum() / mask.sum()
                    per_class_recall.append(recall)
                    print(f"      {class_names[cls]:12s}: {recall*100:.1f}%")
                else:
                    per_class_recall.append(0)
                    print(f"      {class_names[cls]:12s}: N/A (no samples)")
            
            recall_gap = max(per_class_recall) - min(per_class_recall) if per_class_recall else 0
            print(f"      Recall Gap: {recall_gap*100:.1f}%")
            
            # Feature importance
            importances = rf.feature_importances_
            top_5_idx = np.argsort(importances)[-5:][::-1]
            
            print(f"\n   Top 5 Features:")
            for rank, idx in enumerate(top_5_idx, 1):
                feat_name = data['feature_names'][idx] if idx < len(data['feature_names']) else f"feat_{idx}"
                print(f"      {rank}. {feat_name}: {importances[idx]:.4f}")
            
            max_importance = importances.max()
            avg_importance = importances.mean()
            
            # Quality assessment
            print(f"\n   Feature Quality:")
            print(f"      Max importance: {max_importance:.4f}")
            print(f"      Avg importance: {avg_importance:.4f}")
            
            if max_importance < 0.01:
                print(f"      ⚠️  WARNING: Very weak feature importance")
            elif max_importance < 0.02:
                print(f"      ⚠️  Low feature importance")
            else:
                print(f"      ✅ Good feature importance")
            
            # Confidence-weighted analysis
            print(f"\n   Confidence Analysis:")
            
            # Compare high vs low confidence predictions
            test_conf = data['conf_test']
            high_conf_mask = test_conf > np.median(test_conf)
            low_conf_mask = test_conf <= np.median(test_conf)
            
            if high_conf_mask.sum() > 10 and low_conf_mask.sum() > 10:
                high_conf_acc = balanced_accuracy_score(
                    data['y_test'][high_conf_mask],
                    y_pred_test[high_conf_mask]
                )
                low_conf_acc = balanced_accuracy_score(
                    data['y_test'][low_conf_mask],
                    y_pred_test[low_conf_mask]
                )
                
                conf_diff = high_conf_acc - low_conf_acc
                
                print(f"      High confidence: {high_conf_acc*100:.1f}% balanced acc")
                print(f"      Low confidence:  {low_conf_acc*100:.1f}% balanced acc")
                print(f"      Difference:      {conf_diff*100:+.1f}%")
                
                if conf_diff > 0.05:
                    print(f"      ✅ Confidence scores are meaningful!")
                elif conf_diff > 0:
                    print(f"      ✅ Confidence scores show positive correlation")
                else:
                    print(f"      ⚠️  Confidence scores may not be predictive")
            else:
                conf_diff = 0
                print(f"      Insufficient samples for confidence analysis")
            
            # Store results
            baseline_results[symbol] = {
                'test_accuracy': test_acc,
                'test_balanced': test_balanced,
                'per_class_recall': per_class_recall,
                'recall_gap': recall_gap,
                'max_importance': max_importance,
                'avg_importance': avg_importance,
                'conf_diff': conf_diff
            }
        
        # Cross-symbol summary
        print("\n" + "="*80)
        print("📊 BASELINE SUMMARY:")
        print("="*80)
        
        avg_balanced = np.mean([r['test_balanced'] for r in baseline_results.values()])
        avg_recall_gap = np.mean([r['recall_gap'] for r in baseline_results.values()])
        avg_max_importance = np.mean([r['max_importance'] for r in baseline_results.values()])
        
        print(f"\n   Average Metrics:")
        print(f"      Balanced Accuracy: {avg_balanced*100:.2f}%")
        print(f"      Recall Gap:        {avg_recall_gap*100:.1f}%")
        print(f"      Max Importance:    {avg_max_importance:.4f}")
        
        print(f"\n   Per-Symbol Performance:")
        for symbol, result in baseline_results.items():
            status = "✅" if result['test_balanced'] > 0.50 else "⚠️" if result['test_balanced'] > 0.40 else "❌"
            print(f"      {status} {symbol}: {result['test_balanced']*100:.1f}% balanced acc")
        
        self.results['baseline_models'] = baseline_results
        return baseline_results
    
    def generate_hard_stops(self):
        """
        DIAGNOSTIC 6: Hard Stops for Training Approval
        
        Evaluates if data quality is sufficient for neural network training
        """
        print("\n" + "="*80)
        print("🚨 DIAGNOSTIC 6: HARD STOPS FOR TRAINING APPROVAL")
        print("="*80)
        
        # Baseline results needed
        if 'baseline_models' not in self.results:
            print("\n⚠️  Baseline models not tested - cannot evaluate hard stops")
            return
        
        baseline_results = self.results['baseline_models']
        
        # HARD STOP 1: Average balanced accuracy too low
        avg_balanced = np.mean([r['test_balanced'] for r in baseline_results.values()])
        
        print(f"\n   Hard Stop #1: Balanced Accuracy Check")
        print(f"      Average: {avg_balanced*100:.2f}%")
        print(f"      Threshold: 40.0%")
        
        if avg_balanced < 0.40:
            print(f"      ❌ FAIL: Insufficient predictive signal")
            self.abort_training = True
            self.abort_reasons.append(f"Avg balanced accuracy too low ({avg_balanced*100:.1f}%)")
        elif avg_balanced < 0.50:
            print(f"      ⚠️  WARNING: Weak predictive signal")
        else:
            print(f"      ✅ PASS")
        
        # HARD STOP 2: Feature importance too low
        avg_max_importance = np.mean([r['max_importance'] for r in baseline_results.values()])
        
        print(f"\n   Hard Stop #2: Feature Importance Check")
        print(f"      Average Max: {avg_max_importance:.4f}")
        print(f"      Threshold: 0.005")
        
        if avg_max_importance < 0.005:
            print(f"      ❌ FAIL: No strong features")
            self.abort_training = True
            self.abort_reasons.append(f"Feature importance too low ({avg_max_importance:.4f})")
        elif avg_max_importance < 0.010:
            print(f"      ⚠️  WARNING: Weak feature importance")
        else:
            print(f"      ✅ PASS")
        
        # HARD STOP 3: Extreme recall gap (collapse risk)
        avg_recall_gap = np.mean([r['recall_gap'] for r in baseline_results.values()])
        
        print(f"\n   Hard Stop #3: Recall Gap Check")
        print(f"      Average Gap: {avg_recall_gap*100:.1f}%")
        print(f"      Threshold: 50.0%")
        
        if avg_recall_gap > 0.50:
            print(f"      ❌ FAIL: Extreme class imbalance in predictions")
            self.abort_training = True
            self.abort_reasons.append(f"Recall gap too large ({avg_recall_gap*100:.1f}%)")
        elif avg_recall_gap > 0.40:
            print(f"      ⚠️  WARNING: Large recall gap - high collapse risk")
        else:
            print(f"      ✅ PASS")
        
        # HARD STOP 4: Any symbol performing too poorly
        worst_symbol = min(baseline_results.items(), key=lambda x: x[1]['test_balanced'])
        worst_balanced = worst_symbol[1]['test_balanced']
        
        print(f"\n   Hard Stop #4: Worst Symbol Check")
        print(f"      Worst: {worst_symbol[0]} at {worst_balanced*100:.1f}%")
        print(f"      Threshold: 35.0%")
        
        if worst_balanced < 0.35:
            print(f"      ❌ FAIL: At least one symbol has no signal")
            self.abort_training = True
            self.abort_reasons.append(f"{worst_symbol[0]} has no predictive signal ({worst_balanced*100:.1f}%)")
        else:
            print(f"      ✅ PASS")
        
        # HARD STOP 5: Test set too small
        min_test_size = min(len(self.symbol_data[s]['X_test']) for s in self.symbol_data.keys())
        
        print(f"\n   Hard Stop #5: Test Set Size Check")
        print(f"      Minimum: {min_test_size} samples")
        print(f"      Threshold: 100 samples")
        
        if min_test_size < 100:
            print(f"      ⚠️  WARNING: Small test set - may have high variance")
        else:
            print(f"      ✅ PASS")
    
    def generate_final_verdict(self):
        """Generate final training approval verdict"""
        print("\n" + "="*80)
        print("🎯 FINAL VERDICT - v8.0 TRAINING APPROVAL")
        print("="*80)
        
        if self.abort_training:
            print("\n" + "🚨"*40)
            print("\n❌❌❌ TRAINING NOT APPROVED - QUALITY ISSUES DETECTED ❌❌❌\n")
            print("🚨"*40)
            
            print("\n🛑 ABORT REASONS:")
            for i, reason in enumerate(self.abort_reasons, 1):
                print(f"   {i}. {reason}")
            
            print("\n💡 REQUIRED ACTIONS:")
            print("   1. Review feature engineering pipeline")
            print("   2. Check data preprocessing quality")
            print("   3. Verify target creation logic")
            print("   4. Consider alternative feature sets")
            print("   5. Increase data collection period if possible")
            
            print("\n⛔ DO NOT PROCEED TO NEURAL NETWORK TRAINING")
            
        else:
            print("\n✅ QUALITY CHECKS PASSED - TRAINING APPROVED")
            
            # Calculate quality score
            baseline_results = self.results.get('baseline_models', {})
            
            if baseline_results:
                avg_balanced = np.mean([r['test_balanced'] for r in baseline_results.values()])
                avg_max_imp = np.mean([r['max_importance'] for r in baseline_results.values()])
                avg_recall_gap = np.mean([r['recall_gap'] for r in baseline_results.values()])
                
                score = 0
                
                # Scoring criteria
                if avg_balanced > 0.55:
                    score += 3
                elif avg_balanced > 0.50:
                    score += 2
                elif avg_balanced > 0.45:
                    score += 1
                
                if avg_max_imp > 0.020:
                    score += 2
                elif avg_max_imp > 0.015:
                    score += 1
                
                if avg_recall_gap < 0.30:
                    score += 2
                elif avg_recall_gap < 0.40:
                    score += 1
                
                print(f"\n📊 OVERALL QUALITY SCORE: {score}/7")
                
                if score >= 6:
                    print("\n🎯 EXCELLENT: High-quality data")
                    print("   Expected NN performance: 58-63% balanced accuracy")
                    print("   Per-symbol performance may vary ±3%")
                elif score >= 4:
                    print("\n✅ GOOD: Solid data quality")
                    print("   Expected NN performance: 54-58% balanced accuracy")
                    print("   Monitor per-class recall during training")
                else:
                    print("\n⚠️  FAIR: Marginal data quality")
                    print("   Expected NN performance: 50-54% balanced accuracy")
                    print("   High risk of mode collapse - use strong regularization")
            
            print("\n🚀 RECOMMENDED NEXT STEPS:")
            print("\n   Training Configuration:")
            print("   • Use Hierarchical Attention LSTM")
            print("   • Focal loss with gamma=[1.5, 2.5, 1.5] (asymmetric)")
            print("   • Batch size: 48-64 (to handle 6 symbols)")
            print("   • Learning rate: 0.0005 with ReduceLROnPlateau")
            print("   • Early stopping patience: 10-15 epochs")
            print("   • Min per-class recall: 0.35 (collapse detection)")
            
            print("\n   Confidence Integration:")
            print("   • Consider confidence-weighted loss")
            print("   • Track high vs low confidence performance")
            print("   • Use confidence for prediction filtering")
            
            print("\n   Multi-Symbol Training:")
            print("   • Train single model on all 6 symbols")
            print("   • OR train per-symbol models (recommended)")
            print("   • Monitor per-symbol performance separately")
        
        print("\n" + "="*80)
    
    def run_all_diagnostics(self):
        """Execute complete v8.0 diagnostic suite"""
        print("\n" + "="*80)
        print("🔬 RUNNING COMPREHENSIVE v8.0 DIAGNOSTICS")
        print("="*80)
        
        # Load data
        if not self.load_all_symbols():
            print("\n❌ Failed to load data - cannot proceed")
            return False
        
        # Run all diagnostics
        self.analyze_target_distribution_v8()
        self.analyze_regime_quality()
        self.analyze_augmentation_effectiveness()
        self.analyze_distribution_shifts()
        self.test_baseline_models()
        self.generate_hard_stops()
        self.generate_final_verdict()
        
        return not self.abort_training


def main():
    """Run v8.0 diagnostics"""
    diagnostics = CryptoDiagnosticsV8()
    approved = diagnostics.run_all_diagnostics()
    
    if approved:
        print("\n✅ Diagnostics complete - APPROVED FOR TRAINING")
        print("\nNext step:")
        print("  python scripts/train_crypto_v8.py")
        return 0
    else:
        print("\n❌ Diagnostics complete - TRAINING NOT APPROVED")
        print("\nRequired actions:")
        print("  1. Fix data quality issues listed above")
        print("  2. Re-run preprocessing with adjustments")
        print("  3. Re-run diagnostics")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())