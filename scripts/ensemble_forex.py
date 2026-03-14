"""
Forex Model Ensemble - Combine Multiple Trained Models

This script:
1. Loads multiple trained models
2. Generates predictions from each
3. Combines predictions using various strategies:
   - Soft voting (average probabilities)
   - Hard voting (majority vote)
   - Weighted voting (based on validation performance)
4. Evaluates ensemble performance

Usage:
    python scripts/ensemble_forex.py --models model1.keras model2.keras model3.keras
    
Or automatically find all models from a training run:
    python scripts/ensemble_forex.py --auto
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path
import argparse
import json
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt

import keras
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, roc_auc_score
)

from config import config_forex as config


class ForexEnsemble:
    """
    Ensemble predictor for forex models
    """
    
    def __init__(self, model_paths: List[Path], model_names: List[str] = None):
        self.model_paths = model_paths
        self.model_names = model_names or [f"Model_{i+1}" for i in range(len(model_paths))]
        self.models = []
        self.model_weights = None
        
    def load_models(self):
        """Load all models"""
        print(f"\n📦 Loading {len(self.model_paths)} models...")
        
        for i, (path, name) in enumerate(zip(self.model_paths, self.model_names)):
            if not path.exists():
                print(f"   ❌ Model not found: {path}")
                continue
                
            try:
                model = keras.models.load_model(path, compile=False)
                self.models.append({
                    'model': model,
                    'path': path,
                    'name': name
                })
                print(f"   ✓ Loaded {name}: {path.name}")
            except Exception as e:
                print(f"   ❌ Failed to load {name}: {e}")
        
        if len(self.models) == 0:
            raise ValueError("No models loaded successfully!")
        
        print(f"\n✅ Successfully loaded {len(self.models)} models")
        
    def calculate_model_weights(self, X_val, y_val):
        """
        Calculate weights for each model based on validation performance
        Better models get higher weights
        """
        print(f"\n⚖️  Calculating model weights based on validation performance...")
        
        balanced_accs = []
        
        for model_dict in self.models:
            model = model_dict['model']
            name = model_dict['name']
            
            # Get predictions
            y_pred_prob = model.predict(X_val, verbose=0)
            y_pred_class = np.argmax(y_pred_prob, axis=1)
            
            # Calculate balanced accuracy
            bal_acc = balanced_accuracy_score(y_val, y_pred_class)
            balanced_accs.append(bal_acc)
            
            print(f"   {name}: {bal_acc*100:.2f}%")
        
        # Convert to weights (softmax of accuracies)
        balanced_accs = np.array(balanced_accs)
        
        # Temperature scaling (temperature=2 makes weights less extreme)
        temperature = 2.0
        exp_accs = np.exp(balanced_accs / temperature)
        weights = exp_accs / exp_accs.sum()
        
        self.model_weights = weights
        
        print(f"\n   Calculated weights:")
        for name, weight in zip(self.model_names, weights):
            print(f"   {name}: {weight:.4f} ({weight*100:.1f}%)")
        
        return weights
    
    def predict_soft_voting(self, X, use_weights=False):
        """
        Soft voting: Average predicted probabilities
        
        Args:
            X: Input data
            use_weights: If True, use weighted average based on model performance
        """
        all_probs = []
        
        for model_dict in self.models:
            model = model_dict['model']
            probs = model.predict(X, verbose=0)
            all_probs.append(probs)
        
        # Stack predictions: (n_models, n_samples, n_classes)
        all_probs = np.array(all_probs)
        
        if use_weights and self.model_weights is not None:
            # Weighted average
            weights = self.model_weights.reshape(-1, 1, 1)  # Shape for broadcasting
            ensemble_probs = np.sum(all_probs * weights, axis=0)
        else:
            # Simple average
            ensemble_probs = np.mean(all_probs, axis=0)
        
        return ensemble_probs
    
    def predict_hard_voting(self, X):
        """
        Hard voting: Majority vote on predicted classes
        """
        all_preds = []
        
        for model_dict in self.models:
            model = model_dict['model']
            probs = model.predict(X, verbose=0)
            preds = np.argmax(probs, axis=1)
            all_preds.append(preds)
        
        # Stack predictions: (n_models, n_samples)
        all_preds = np.array(all_preds)
        
        # Majority vote
        ensemble_preds = []
        for i in range(all_preds.shape[1]):
            votes = all_preds[:, i]
            # Get most common prediction
            unique, counts = np.unique(votes, return_counts=True)
            majority = unique[np.argmax(counts)]
            ensemble_preds.append(majority)
        
        return np.array(ensemble_preds)
    
    def evaluate(self, X_test, y_test, method='soft_weighted'):
        """
        Evaluate ensemble performance
        
        Args:
            X_test: Test data
            y_test: Test labels
            method: 'soft', 'soft_weighted', 'hard'
        """
        print(f"\n{'='*70}")
        print(f"🎯 ENSEMBLE EVALUATION - {method.upper()}")
        print(f"{'='*70}")
        
        # Get individual model predictions first
        print(f"\n📊 Individual Model Performance:")
        individual_results = []
        
        for model_dict in self.models:
            model = model_dict['model']
            name = model_dict['name']
            
            y_pred_prob = model.predict(X_test, verbose=0)
            y_pred_class = np.argmax(y_pred_prob, axis=1)
            
            acc = accuracy_score(y_test, y_pred_class)
            bal_acc = balanced_accuracy_score(y_test, y_pred_class)
            
            try:
                roc_auc = roc_auc_score(y_test, y_pred_prob[:, 1])
            except:
                roc_auc = 0.5
            
            individual_results.append({
                'name': name,
                'accuracy': acc,
                'balanced_accuracy': bal_acc,
                'roc_auc': roc_auc
            })
            
            print(f"   {name:30s}: Acc={acc*100:5.2f}%  BalAcc={bal_acc*100:5.2f}%  AUC={roc_auc:.4f}")
        
        # Get ensemble predictions
        if method == 'hard':
            ensemble_preds = self.predict_hard_voting(X_test)
            # For hard voting, we don't have probabilities, so create dummy probs
            ensemble_probs = np.zeros((len(ensemble_preds), 2))
            ensemble_probs[np.arange(len(ensemble_preds)), ensemble_preds] = 1.0
        elif method == 'soft_weighted':
            ensemble_probs = self.predict_soft_voting(X_test, use_weights=True)
            ensemble_preds = np.argmax(ensemble_probs, axis=1)
        else:  # 'soft'
            ensemble_probs = self.predict_soft_voting(X_test, use_weights=False)
            ensemble_preds = np.argmax(ensemble_probs, axis=1)
        
        # Calculate ensemble metrics
        acc = accuracy_score(y_test, ensemble_preds)
        bal_acc = balanced_accuracy_score(y_test, ensemble_preds)
        
        try:
            roc_auc = roc_auc_score(y_test, ensemble_probs[:, 1])
        except:
            roc_auc = 0.5
        
        print(f"\n{'='*70}")
        print(f"🎉 ENSEMBLE RESULTS:")
        print(f"   Accuracy:         {acc*100:.2f}%")
        print(f"   Balanced Acc:     {bal_acc*100:.2f}%")
        print(f"   ROC AUC:          {roc_auc:.4f}")
        
        # Compare to best individual
        best_individual = max(individual_results, key=lambda x: x['balanced_accuracy'])
        improvement = (bal_acc - best_individual['balanced_accuracy']) * 100
        
        print(f"\n📈 Comparison to Best Individual Model:")
        print(f"   Best Individual:  {best_individual['name']}")
        print(f"   Individual Acc:   {best_individual['balanced_accuracy']*100:.2f}%")
        print(f"   Ensemble Acc:     {bal_acc*100:.2f}%")
        print(f"   Improvement:      {improvement:+.2f}%")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, ensemble_preds)
        
        print(f"\n📊 Confusion Matrix:")
        print(f"                    Predicted")
        print(f"                Down      Up")
        print(f"   Actual Down   {cm[0,0]:4d}    {cm[0,1]:4d}")
        print(f"          Up     {cm[1,0]:4d}    {cm[1,1]:4d}")
        
        # Per-class metrics
        print(f"\n📋 Per-Class Metrics:")
        for cls, cls_name in enumerate(['Down', 'Up']):
            tp = cm[cls, cls]
            fn = cm[cls, 1-cls]
            fp = cm[1-cls, cls]
            
            total_actual = tp + fn
            total_predicted = tp + fp
            
            recall = tp / total_actual if total_actual > 0 else 0
            precision = tp / total_predicted if total_predicted > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            print(f"   {cls_name}: Recall={recall*100:5.2f}%  Precision={precision*100:5.2f}%  F1={f1*100:5.2f}%")
        
        print(f"{'='*70}")
        
        return {
            'accuracy': acc,
            'balanced_accuracy': bal_acc,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'individual_results': individual_results,
            'improvement': improvement
        }
    
    def compare_all_methods(self, X_val, y_val, X_test, y_test):
        """
        Compare all ensemble methods
        """
        print(f"\n{'='*70}")
        print(f"🔬 COMPARING ALL ENSEMBLE METHODS")
        print(f"{'='*70}")
        
        # Calculate weights using validation set
        self.calculate_model_weights(X_val, y_val)
        
        methods = ['soft', 'soft_weighted', 'hard']
        results = {}
        
        for method in methods:
            print(f"\n\n{'='*70}")
            print(f"Method: {method.upper()}")
            print(f"{'='*70}")
            
            result = self.evaluate(X_test, y_test, method=method)
            results[method] = result
        
        # Summary comparison
        print(f"\n\n{'='*70}")
        print(f"📊 FINAL COMPARISON")
        print(f"{'='*70}")
        
        print(f"\n{'Method':<20} {'Accuracy':<12} {'Bal. Acc':<12} {'ROC AUC':<10} {'vs Best':<10}")
        print(f"{'-'*70}")
        
        for method, result in results.items():
            print(f"{method:<20} "
                  f"{result['accuracy']*100:>6.2f}%     "
                  f"{result['balanced_accuracy']*100:>6.2f}%     "
                  f"{result['roc_auc']:>6.4f}    "
                  f"{result['improvement']:>+6.2f}%")
        
        # Recommend best method
        best_method = max(results.items(), key=lambda x: x[1]['balanced_accuracy'])
        
        print(f"\n{'='*70}")
        print(f"🏆 RECOMMENDATION: {best_method[0].upper()}")
        print(f"   Balanced Accuracy: {best_method[1]['balanced_accuracy']*100:.2f}%")
        print(f"   Improvement over best individual: {best_method[1]['improvement']:+.2f}%")
        print(f"{'='*70}")
        
        return results


def find_recent_models(model_dir: Path, n_models: int = 3) -> List[Path]:
    """
    Find the N most recent model files
    """
    model_files = list(model_dir.glob("unified_*.keras"))
    
    if len(model_files) == 0:
        # Try other patterns
        model_files = list(model_dir.glob("transformer_*.keras"))
        model_files.extend(list(model_dir.glob("forex_sota_*.keras")))
    
    # Sort by modification time (newest first)
    model_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    return model_files[:n_models]


def main():
    parser = argparse.ArgumentParser(description='Forex Model Ensemble')
    parser.add_argument('--models', nargs='+', type=str,
                       help='Paths to model files (e.g., model1.keras model2.keras)')
    parser.add_argument('--auto', action='store_true',
                       help='Automatically find recent models')
    parser.add_argument('--n-models', type=int, default=3,
                       help='Number of recent models to use with --auto (default: 3)')
    parser.add_argument('--method', type=str, default='all',
                       choices=['soft', 'soft_weighted', 'hard', 'all'],
                       help='Ensemble method to use')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("🎯 FOREX MODEL ENSEMBLE")
    print("="*70)
    
    # Get model paths
    if args.auto:
        print(f"\n🔍 Auto-discovering recent models...")
        model_dir = config.FOREX_MODELS_DIR
        model_paths = find_recent_models(model_dir, args.n_models)
        
        if len(model_paths) == 0:
            print(f"❌ No models found in {model_dir}")
            sys.exit(1)
        
        print(f"   Found {len(model_paths)} models:")
        for path in model_paths:
            print(f"   • {path.name}")
    
    elif args.models:
        model_paths = [Path(m) for m in args.models]
    
    else:
        print("❌ Please specify --models or use --auto")
        print("\nExamples:")
        print("  python scripts/ensemble_forex.py --auto")
        print("  python scripts/ensemble_forex.py --models model1.keras model2.keras model3.keras")
        sys.exit(1)
    
    # Extract model names from paths
    model_names = [path.stem.replace('unified_', '').replace('transformer_', '') 
                   for path in model_paths]
    
    # Load data
    print(f"\n📂 Loading test data...")
    data_path = config.FOREX_PROCESSED_DIR / "forex_v5_leak_free.npz"
    
    if not data_path.exists():
        data_path = config.FOREX_PROCESSED_DIR / "forex_multi_timeframe_leak_free.npz"
    
    if not data_path.exists():
        print(f"❌ Data not found at: {data_path}")
        sys.exit(1)
    
    data = np.load(data_path)
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    
    print(f"   ✓ Val:  {X_val.shape}")
    print(f"   ✓ Test: {X_test.shape}")
    
    # Create ensemble
    ensemble = ForexEnsemble(model_paths, model_names)
    ensemble.load_models()
    
    if len(ensemble.models) < 2:
        print(f"\n⚠️  Warning: Only {len(ensemble.models)} model loaded.")
        print(f"   Ensemble works best with 3+ models.")
    
    # Evaluate
    if args.method == 'all':
        results = ensemble.compare_all_methods(X_val, y_val, X_test, y_test)
    else:
        ensemble.calculate_model_weights(X_val, y_val)
        results = ensemble.evaluate(X_test, y_test, method=args.method)
    
    print("\n✅ Ensemble evaluation complete!")


if __name__ == "__main__":
    main()