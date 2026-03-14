"""
Crypto Model Evaluation - ENHANCED
Comprehensive analysis with trading metrics and visualizations
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, Any

import keras
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from config import config_crypto as config
from utils.metrics import TradingMetrics

class CryptoEvaluator:
    """Comprehensive crypto model evaluation"""
    
    def __init__(self):
        self.metrics = TradingMetrics()
        self.model: Any = None
        
    def load_model_and_data(self, model_path: Optional[Path] = None) -> Tuple[Any, Any, Any]:
        """Load trained model and test data"""
        print("=" * 60)
        print("📊 CRYPTO MODEL EVALUATION")
        print("=" * 60)
        
        # Load processed data
        data_path = config.CRYPTO_PROCESSED_DIR / "crypto_processed.npz"
        
        if not data_path.exists():
            print("\n✗ No processed data found!")
            print("  Run preprocess_crypto.py first!")
            return None, None, None
        
        print(f"\n📂 Loading data from: {data_path.name}")
        data = np.load(data_path, allow_pickle=True)
        
        X = data["X"]
        y = data["y"]
        
        print(f"  ✓ Loaded - X: {X.shape}, y: {y.shape}")
        
        # Split data (same as training)
        split_idx = int(len(X) * config.TRAIN_TEST_SPLIT)
        X_test = X[split_idx:]
        y_test = y[split_idx:]
        
        print(f"  ✓ Test set: {len(X_test)} samples")
        
        # Load model
        if model_path is None:
            # Find most recent model
            models = list(config.CRYPTO_MODELS_DIR.glob("crypto_model_*.h5"))
            
            if not models:
                print(f"\n✗ No models found in {config.CRYPTO_MODELS_DIR}")
                return None, None, None
            
            model_path = max(models, key=lambda p: p.stat().st_mtime)
        
        print(f"\n📦 Loading model: {model_path.name}")
        self.model = keras.models.load_model(model_path)
        
        return self.model, X_test, y_test
    
    def predict(self, X_test: Any) -> Tuple[Any, Any]:
        """Generate predictions"""
        if self.model is None:
            raise ValueError("Model is not loaded. Call load_model_and_data() first.")
        
        print("\n🔮 Generating predictions...")
        
        y_pred_proba = self.model.predict(X_test, verbose=0)
        
        if config.TARGET_TYPE == 'regression':
            y_pred = y_pred_proba.flatten()
        else:
            y_pred = np.argmax(y_pred_proba, axis=1)
        
        print("  ✓ Predictions generated")
        
        return y_pred, y_pred_proba
    
    def evaluate_classification(self, y_test: Any, y_pred: Any, y_pred_proba: Any) -> Dict[str, Any]:
        """Classification metrics"""
        print("\n" + "=" * 60)
        print("🎯 CLASSIFICATION METRICS")
        print("=" * 60)
        
        # Basic metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        num_classes = len(np.unique(y_test))
        avg_method = 'weighted' if num_classes > 2 else 'binary'
        
        precision = precision_score(y_test, y_pred, average=avg_method, zero_division=0)
        recall = recall_score(y_test, y_pred, average=avg_method, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=avg_method, zero_division=0)
        
        print(f"\n  Accuracy:  {accuracy*100:.2f}%")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n  Confusion Matrix:")
        print(cm)
        
        # Per-class metrics
        print(f"\n  Per-Class Report:")
        report = classification_report(y_test, y_pred, zero_division=0)
        print(report)
        
        # Performance check
        if accuracy > 0.60:
            print("\n  ✅ Excellent performance! Ready for backtesting.")
        elif accuracy > 0.55:
            print("\n  ✅ Good performance! Consider ensemble methods.")
        elif accuracy > 0.52:
            print("\n  ⚠️  Marginal edge. Use strict risk management.")
        else:
            print("\n  ❌ Performance too low. Model needs improvement.")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
    
    def analyze_confidence(self, y_test: Any, y_pred: Any, y_pred_proba: Any) -> pd.DataFrame:
        """Analyze prediction confidence"""
        print("\n" + "=" * 60)
        print("🔍 CONFIDENCE ANALYSIS")
        print("=" * 60)
        
        max_probs = np.max(y_pred_proba, axis=1)
        
        print(f"\n  Average confidence: {max_probs.mean():.3f}")
        print(f"  Confidence std: {max_probs.std():.3f}")
        print(f"  Min confidence: {max_probs.min():.3f}")
        print(f"  Max confidence: {max_probs.max():.3f}")
        
        # Accuracy by confidence bins
        bins = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        bin_labels = ['<0.4', '0.4-0.5', '0.5-0.6', '0.6-0.7', '0.7-0.8', '0.8-0.9', '0.9-1.0']
        
        confidence_bins = pd.cut(max_probs, bins=bins, labels=bin_labels)
        
        df = pd.DataFrame({
            'confidence': confidence_bins,
            'correct': (y_test == y_pred).astype(int)
        })
        
        acc_by_conf = df.groupby('confidence').agg({
            'correct': ['mean', 'count']
        })
        
        print(f"\n  Accuracy by Confidence:")
        print(acc_by_conf.to_string())
        
        # High-confidence errors
        errors = (y_test != y_pred)
        high_conf_errors = np.sum((errors) & (max_probs > 0.7))
        total_errors = np.sum(errors)
        
        print(f"\n  Total errors: {total_errors}")
        print(f"  High-confidence errors (>0.7): {high_conf_errors}")
        
        if high_conf_errors > total_errors * 0.2:
            print("  ⚠️  Model is overconfident on some errors!")
        
        return acc_by_conf
    
    def plot_confusion_matrix(self, cm: Any, save_path: Path) -> None:
        """Plot confusion matrix"""
        if config.TARGET_TYPE == 'binary':
            labels = ['Down', 'Up']
        elif config.TARGET_TYPE == 'tristate':
            labels = ['Strong Down', 'Neutral', 'Strong Up']
        else:
            labels = [f'Class {i}' for i in range(len(cm))]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        plt.title('Crypto Model - Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n  ✓ Saved: {save_path.name}")
        plt.close()
    
    def plot_confidence_distribution(self, y_pred_proba: Any, save_path: Path) -> None:
        """Plot confidence distributions"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Max confidence
        max_probs = np.max(y_pred_proba, axis=1)
        axes[0].hist(max_probs, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
        axes[0].axvline(0.5, color='r', linestyle='--', linewidth=2, label='Random threshold')
        axes[0].set_title('Prediction Confidence Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Max Probability')
        axes[0].set_ylabel('Count')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Per-class probabilities
        for i in range(y_pred_proba.shape[1]):
            label = f'Class {i}'
            if config.TARGET_TYPE == 'tristate':
                label = ['Strong Down', 'Neutral', 'Strong Up'][i]
            axes[1].hist(y_pred_proba[:, i], bins=30, alpha=0.5, label=label)
        
        axes[1].set_title('Class Probability Distribution', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Probability')
        axes[1].set_ylabel('Count')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path.name}")
        plt.close()
    
    def plot_accuracy_by_confidence(self, acc_by_conf: pd.DataFrame, save_path: Path) -> None:
        """Plot accuracy vs confidence"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy by confidence
        acc_data = acc_by_conf['correct']['mean']
        acc_data.plot(kind='bar', ax=axes[0], color='steelblue')
        axes[0].axhline(0.5, color='r', linestyle='--', linewidth=2, label='Random')
        axes[0].set_title('Accuracy by Prediction Confidence', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Confidence Bin')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)
        
        # Sample count by confidence
        count_data = acc_by_conf['correct']['count']
        count_data.plot(kind='bar', ax=axes[1], color='coral')
        axes[1].set_title('Sample Count by Confidence', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Confidence Bin')
        axes[1].set_ylabel('Count')
        axes[1].grid(alpha=0.3)
        axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path.name}")
        plt.close()
    
    def run(self, model_path: Optional[Path] = None) -> bool:
        """Run complete evaluation"""
        # Load
        model, X_test, y_test = self.load_model_and_data(model_path)
        if model is None or X_test is None or y_test is None:
            return False
        
        # Predict
        y_pred, y_pred_proba = self.predict(X_test)
        
        # Evaluate
        if config.TARGET_TYPE == 'regression':
            # Regression metrics
            from sklearn.metrics import mean_squared_error, mean_absolute_error
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            print(f"\n  MSE: {mse:.6f}")
            print(f"  MAE: {mae:.6f}")
            print(f"  RMSE: {np.sqrt(mse):.6f}")
            
            # Directional accuracy
            directional_acc = np.mean((y_test > 0) == (y_pred > 0))
            print(f"  Directional Accuracy: {directional_acc*100:.2f}%")
        else:
            # Classification
            results = self.evaluate_classification(y_test, y_pred, y_pred_proba)
            acc_by_conf = self.analyze_confidence(y_test, y_pred, y_pred_proba)
            
            # Generate plots
            print("\n📈 Generating visualizations...")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            self.plot_confusion_matrix(
                results['confusion_matrix'],
                config.CRYPTO_MODELS_DIR / f"crypto_confusion_{timestamp}.png"
            )
            
            self.plot_confidence_distribution(
                y_pred_proba,
                config.CRYPTO_MODELS_DIR / f"crypto_confidence_{timestamp}.png"
            )
            
            self.plot_accuracy_by_confidence(
                acc_by_conf,
                config.CRYPTO_MODELS_DIR / f"crypto_acc_by_conf_{timestamp}.png"
            )
        
        print("\n" + "=" * 60)
        print("✅ CRYPTO EVALUATION COMPLETE!")
        print("=" * 60)
        print(f"\n📁 Visualizations saved to: {config.CRYPTO_MODELS_DIR}")
        
        return True

def main():
    evaluator = CryptoEvaluator()
    evaluator.run()

if __name__ == "__main__":
    main()