"""
Walk-Forward Validation for Forex Trading Models
Prevents data leakage and simulates realistic trading conditions

This is the GOLD STANDARD for evaluating trading models
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime

from config import config_forex
from scripts.train_forex_FIXED import ForexTrainerUnified


class WalkForwardValidator:
    """
    Walk-forward validation: Train on past, test on future
    Simulates real trading where you only know the past
    """
    
    def __init__(self, train_size=0.7, n_splits=5):
        """
        Args:
            train_size: Fraction of data for initial training
            n_splits: Number of forward-rolling windows
        """
        self.train_size = train_size
        self.n_splits = n_splits
        
    def split_data(self, X, y):
        """Create time-series train/test splits"""
        n_samples = len(X)
        train_end = int(n_samples * self.train_size)
        step_size = (n_samples - train_end) // self.n_splits
        
        splits = []
        
        for i in range(self.n_splits):
            test_start = train_end + (i * step_size)
            test_end = test_start + step_size
            
            if test_end > n_samples:
                test_end = n_samples
            
            # Expanding window: always train from start
            train_indices = list(range(test_start))
            test_indices = list(range(test_start, test_end))
            
            splits.append({
                'train_idx': train_indices,
                'test_idx': test_indices,
                'fold': i + 1
            })
        
        return splits
    
    def validate(self, X, y):
        """Run walk-forward validation"""
        print("\n" + "="*70)
        print("🔄 WALK-FORWARD VALIDATION")
        print("="*70)
        print(f"Total samples: {len(X):,}")
        print(f"Initial train size: {self.train_size*100:.0f}%")
        print(f"Number of folds: {self.n_splits}")
        print("="*70)
        
        splits = self.split_data(X, y)
        
        fold_results = []
        
        for split in splits:
            fold = split['fold']
            train_idx = split['train_idx']
            test_idx = split['test_idx']
            
            X_train = X[train_idx]
            y_train = y[train_idx]
            X_test = X[test_idx]
            y_test = y[test_idx]
            
            print(f"\n📊 Fold {fold}/{self.n_splits}")
            print(f"  Train: {len(X_train):,} samples")
            print(f"  Test:  {len(X_test):,} samples")
            
            # Train model
            print(f"  Training...", end=" ")
            trainer = ForexTrainerUnified(
                architecture='transformer',
                use_focal_loss=True,
                use_balanced_batches=True,
                use_class_weights=False,
                use_curriculum=False,
                use_ensemble=False,
                use_hybrid_loss=False,
                use_explainability=False
            )
            
            # Build and compile
            input_shape = (X_train.shape[1], X_train.shape[2])
            trainer.model = trainer.build_transformer(input_shape)
            trainer.compile_model(trainer.model)
            trainer.num_classes = len(np.unique(y_train))
            
            # Quick training (fewer epochs for validation)
            val_split_idx = int(len(X_train) * 0.9)
            X_tr = X_train[:val_split_idx]
            y_tr = y_train[:val_split_idx]
            X_val = X_train[val_split_idx:]
            y_val = y_train[val_split_idx:]
            
            trainer.model.fit(
                X_tr, y_tr,
                validation_data=(X_val, y_val),
                epochs=50,  # Fewer epochs for speed
                batch_size=config_forex.BATCH_SIZE,
                callbacks=trainer.get_callbacks(X_val, y_val),
                verbose=0
            )
            
            print("✓")
            
            # Evaluate on test set
            y_pred = trainer.model.predict(X_test, verbose=0)
            y_pred_class = np.argmax(y_pred, axis=1)
            
            accuracy = accuracy_score(y_test, y_pred_class)
            
            print(f"  Test Accuracy: {accuracy*100:.2f}%")
            
            fold_results.append({
                'fold': fold,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'accuracy': accuracy,
                'y_true': y_test,
                'y_pred': y_pred_class
            })
        
        # Summary
        accuracies = [r['accuracy'] for r in fold_results]
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        
        print("\n" + "="*70)
        print("📈 WALK-FORWARD VALIDATION RESULTS")
        print("="*70)
        print(f"Mean Accuracy: {mean_acc*100:.2f}% (± {std_acc*100:.2f}%)")
        print(f"Best Fold: {max(accuracies)*100:.2f}%")
        print(f"Worst Fold: {min(accuracies)*100:.2f}%")
        
        print("\nPer-Fold Results:")
        for r in fold_results:
            print(f"  Fold {r['fold']}: {r['accuracy']*100:.2f}%")
        
        # Aggregate classification report
        all_y_true = np.concatenate([r['y_true'] for r in fold_results])
        all_y_pred = np.concatenate([r['y_pred'] for r in fold_results])
        
        print("\n📋 Overall Classification Report:")
        print(classification_report(
            all_y_true, all_y_pred,
            target_names=['Strong Down', 'Neutral', 'Strong Up'] if config_forex.NUM_CLASSES == 3 else ['Down', 'Up'],
            zero_division=0
        ))
        
        print("="*70)
        print(f"✅ Validation complete!")
        print(f"💡 This accuracy ({mean_acc*100:.1f}%) is more realistic than single train/test split")
        print("="*70)
        
        return fold_results


def main():
    """Run walk-forward validation"""
    
    # Load data
    print("📂 Loading data...")
    data_path = Path(config_forex.FOREX_PROCESSED_DIR) / "forex_multi_timeframe_enhanced.npz"
    
    if not data_path.exists():
        print("❌ No processed data found. Run preprocessing first.")
        sys.exit(1)
    
    data = np.load(data_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    
    print(f"  ✓ Loaded: X={X.shape}, y={y.shape}")
    
    # Run validation
    validator = WalkForwardValidator(train_size=0.7, n_splits=5)
    results = validator.validate(X, y)


if __name__ == "__main__":
    main()