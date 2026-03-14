"""
Confidence-Based Prediction Filtering
Only trade when model is confident

In real trading, accuracy on confident predictions matters more
than overall accuracy
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt

from config import config_forex
import keras


class ConfidenceFilter:
    """Filter predictions based on model confidence"""
    
    def __init__(self, model_path):
        """Load trained model"""
        self.model = keras.models.load_model(model_path, compile=False)
        print(f"✓ Model loaded: {Path(model_path).name}")
    
    def analyze_confidence_threshold(self, X_test, y_test, thresholds=None):
        """
        Analyze accuracy at different confidence thresholds
        
        Args:
            X_test: Test features
            y_test: Test labels
            thresholds: List of confidence thresholds to test
        """
        if thresholds is None:
            thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        
        print("\n" + "="*70)
        print("🎯 CONFIDENCE THRESHOLD ANALYSIS")
        print("="*70)
        
        # Get predictions
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred_class = np.argmax(y_pred_proba, axis=1)
        max_confidence = np.max(y_pred_proba, axis=1)
        
        results = []
        
        print(f"\n{'Threshold':<12} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'Coverage':<12}")
        print("-" * 70)
        
        for threshold in thresholds:
            # Filter predictions by confidence
            confident_mask = max_confidence >= threshold
            
            if confident_mask.sum() == 0:
                continue
            
            # Calculate metrics on confident predictions only
            y_true_conf = y_test[confident_mask]
            y_pred_conf = y_pred_class[confident_mask]
            
            accuracy = accuracy_score(y_true_conf, y_pred_conf)
            precision = precision_score(y_true_conf, y_pred_conf, average='weighted', zero_division=0)
            recall = recall_score(y_true_conf, y_pred_conf, average='weighted', zero_division=0)
            coverage = confident_mask.sum() / len(y_test)
            
            results.append({
                'threshold': threshold,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'coverage': coverage,
                'num_predictions': confident_mask.sum()
            })
            
            print(f"{threshold:<12.2f} {accuracy*100:<12.1f}% {precision*100:<12.1f}% "
                  f"{recall*100:<12.1f}% {coverage*100:<12.1f}%")
        
        # Find optimal threshold
        df_results = pd.DataFrame(results)
        
        # Optimal = highest accuracy with >20% coverage
        valid_results = df_results[df_results['coverage'] >= 0.2]
        
        if len(valid_results) > 0:
            optimal_idx = valid_results['accuracy'].idxmax()
            optimal = valid_results.loc[optimal_idx]
            
            print("\n" + "="*70)
            print("🏆 RECOMMENDED THRESHOLD")
            print("="*70)
            print(f"Threshold: {optimal['threshold']:.2f}")
            print(f"Accuracy: {optimal['accuracy']*100:.1f}% (on confident predictions)")
            print(f"Precision: {optimal['precision']*100:.1f}%")
            print(f"Recall: {optimal['recall']*100:.1f}%")
            print(f"Coverage: {optimal['coverage']*100:.1f}% ({optimal['num_predictions']:,} predictions)")
            print("="*70)
            
            print(f"\n💡 INTERPRETATION:")
            print(f"• Use this threshold in live trading")
            print(f"• Only trade when max(probabilities) >= {optimal['threshold']:.2f}")
            print(f"• You'll skip ~{(1-optimal['coverage'])*100:.0f}% of potential trades")
            print(f"• But your accuracy on executed trades will be {optimal['accuracy']*100:.1f}%")
        
        # Plot
        self.plot_confidence_curve(df_results)
        
        return df_results
    
    def plot_confidence_curve(self, results_df):
        """Plot accuracy vs coverage tradeoff"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Accuracy vs Threshold
        ax1.plot(results_df['threshold'], results_df['accuracy']*100, 
                marker='o', linewidth=2, markersize=8, color='#2E86AB')
        ax1.set_xlabel('Confidence Threshold', fontsize=12)
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.set_title('Accuracy vs Confidence Threshold', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 100])
        
        # Plot 2: Accuracy vs Coverage
        ax2.plot(results_df['coverage']*100, results_df['accuracy']*100,
                marker='s', linewidth=2, markersize=8, color='#A23B72')
        ax2.set_xlabel('Coverage (%)', fontsize=12)
        ax2.set_ylabel('Accuracy (%)', fontsize=12)
        ax2.set_title('Accuracy vs Coverage Tradeoff', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, 100])
        ax2.set_ylim([0, 100])
        
        plt.tight_layout()
        
        save_path = Path(config_forex.FOREX_MODELS_DIR) / 'confidence_analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Plot saved: {save_path.name}")
    
    def simulate_confident_trading(self, X_test, y_test, threshold=0.7):
        """
        Simulate trading with confidence filtering
        Shows realistic performance
        """
        print("\n" + "="*70)
        print(f"📈 SIMULATED TRADING (Confidence >= {threshold})")
        print("="*70)
        
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred_class = np.argmax(y_pred_proba, axis=1)
        max_confidence = np.max(y_pred_proba, axis=1)
        
        # Filter by confidence
        confident_mask = max_confidence >= threshold
        
        print(f"\nTotal opportunities: {len(y_test):,}")
        print(f"Confident predictions: {confident_mask.sum():,} ({confident_mask.sum()/len(y_test)*100:.1f}%)")
        print(f"Skipped (low confidence): {(~confident_mask).sum():,}")
        
        if confident_mask.sum() == 0:
            print("\n⚠️  No confident predictions at this threshold!")
            return
        
        # Performance on confident predictions
        y_true_conf = y_test[confident_mask]
        y_pred_conf = y_pred_class[confident_mask]
        
        accuracy = accuracy_score(y_true_conf, y_pred_conf)
        
        print(f"\n{'Metric':<20} {'Value':<15}")
        print("-" * 35)
        print(f"{'Accuracy':<20} {accuracy*100:.2f}%")
        
        # Per-class breakdown
        class_names = ['Strong Down', 'Neutral', 'Strong Up'] if config_forex.NUM_CLASSES == 3 else ['Down', 'Up']
        
        print(f"\nPer-Class Performance (on confident predictions):")
        for cls in range(len(class_names)):
            mask = y_true_conf == cls
            if mask.sum() > 0:
                cls_accuracy = (y_pred_conf[mask] == cls).sum() / mask.sum()
                print(f"  {class_names[cls]:<12}: {cls_accuracy*100:.1f}% ({mask.sum():,} samples)")
        
        # Simulation
        print(f"\n💰 TRADING SIMULATION:")
        print(f"  If you traded only on confident signals:")
        print(f"  • Win rate: {accuracy*100:.1f}%")
        print(f"  • Trades executed: {confident_mask.sum():,}")
        print(f"  • Trades skipped: {(~confident_mask).sum():,}")
        
        # Calculate expected value (simplified)
        if config_forex.NUM_CLASSES == 2:
            # Binary: assume +1% gain on correct, -1% loss on wrong
            expected_return = (accuracy * 0.01) - ((1 - accuracy) * 0.01)
            print(f"  • Expected return per trade: {expected_return*100:.2f}%")
        
        print("="*70)


def main():
    """Run confidence analysis"""
    
    # Find latest model
    model_dir = Path(config_forex.FOREX_MODELS_DIR)
    model_files = list(model_dir.glob("forex_unified_*.keras"))
    
    if not model_files:
        print("❌ No trained model found. Train a model first.")
        sys.exit(1)
    
    latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
    
    # Load test data
    print("📂 Loading test data...")
    data_path = Path(config_forex.FOREX_PROCESSED_DIR) / "forex_multi_timeframe_enhanced.npz"
    
    if not data_path.exists():
        print("❌ No processed data found.")
        sys.exit(1)
    
    data = np.load(data_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    
    # Use test split
    split_idx = int(len(X) * config_forex.TRAIN_TEST_SPLIT)
    X_test = X[split_idx:]
    y_test = y[split_idx:]
    
    print(f"  ✓ Test set: {len(X_test):,} samples")
    
    # Analyze
    analyzer = ConfidenceFilter(str(latest_model))
    results = analyzer.analyze_confidence_threshold(X_test, y_test)
    
    # Simulate trading
    recommended_threshold = results.loc[results['accuracy'].idxmax(), 'threshold']
    analyzer.simulate_confident_trading(X_test, y_test, threshold=recommended_threshold)


if __name__ == "__main__":
    main()