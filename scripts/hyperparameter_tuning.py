"""
Hyperparameter Tuning for Forex Model
Uses Grid Search to find optimal parameters

This can take 4-12 hours but significantly improves accuracy
"""

import sys
import os
from pathlib import Path
import keras
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid
from datetime import datetime
import json

from config import config_forex
from scripts.train_forex_FIXED import ForexTrainerUnified


class HyperparameterTuner:
    """Grid search for optimal hyperparameters"""
    
    def __init__(self):
        self.results = []
        self.best_params = None
        self.best_accuracy = 0.0
        
    def define_search_space(self):
        """Define hyperparameters to search"""
        
        # CONSERVATIVE GRID (faster, ~2-4 hours)
        param_grid_small = {
            'learning_rate': [0.0001, 0.0005],
            'dropout_rate': [0.3, 0.4],
            'lstm_units_1': [128, 256],
            'batch_size': [32, 64],
            'focal_gamma': [2.0, 3.0],
            'focal_alpha': [0.25, 0.5]
        }
        
        # COMPREHENSIVE GRID (thorough, ~8-12 hours)
        param_grid_large = {
            'learning_rate': [0.00005, 0.0001, 0.0005, 0.001],
            'dropout_rate': [0.2, 0.3, 0.4, 0.5],
            'lstm_units_1': [64, 128, 256, 512],
            'batch_size': [16, 32, 64, 128],
            'focal_gamma': [1.5, 2.0, 2.5, 3.0],
            'focal_alpha': [0.15, 0.25, 0.35, 0.5]
        }
        
        # Choose based on available time
        return param_grid_small  # Change to param_grid_large for thorough search
    
    def train_with_params(self, X_train, y_train, X_val, y_val, params):
        """Train model with specific hyperparameters"""
        
        # Update config temporarily
        original_lr = config_forex.LEARNING_RATE
        original_dropout = config_forex.DROPOUT_RATE
        original_batch = config_forex.BATCH_SIZE
        original_units = config_forex.LSTM_UNITS
        
        try:
            config_forex.LEARNING_RATE = params['learning_rate']
            config_forex.DROPOUT_RATE = params['dropout_rate']
            config_forex.BATCH_SIZE = params['batch_size']
            config_forex.LSTM_UNITS = [params['lstm_units_1'], params['lstm_units_1'] // 2]
            
            # Initialize trainer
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
            
            # Build model
            input_shape = (X_train.shape[1], X_train.shape[2])
            trainer.model = trainer.build_transformer(input_shape)
            trainer.num_classes = len(np.unique(y_train))
            
            # Compile with custom focal loss params
            from scripts.train_forex_FIXED import FocalLoss
            loss = FocalLoss(alpha=params['focal_alpha'], gamma=params['focal_gamma'])
            
            trainer.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=params['learning_rate']),
                loss=loss,
                metrics=['accuracy']
            )
            
            # Train (reduced epochs for tuning speed)
            history = trainer.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=50,  # Reduced for speed
                batch_size=params['batch_size'],
                callbacks=trainer.get_callbacks(X_val, y_val),
                verbose=0
            )
            
            # Evaluate
            val_loss, val_accuracy = trainer.model.evaluate(X_val, y_val, verbose=0)
            
            return val_accuracy
            
        finally:
            # Restore original config
            config_forex.LEARNING_RATE = original_lr
            config_forex.DROPOUT_RATE = original_dropout
            config_forex.BATCH_SIZE = original_batch
            config_forex.LSTM_UNITS = original_units
    
    def tune(self, X, y, test_size=0.2):
        """Run hyperparameter tuning"""
        print("\n" + "="*70)
        print("🔧 HYPERPARAMETER TUNING")
        print("="*70)
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        val_split_idx = int(split_idx * 0.85)
        
        X_train = X[:val_split_idx]
        y_train = y[:val_split_idx]
        X_val = X[val_split_idx:split_idx]
        y_val = y[val_split_idx:split_idx]
        
        print(f"Train: {len(X_train):,} | Val: {len(X_val):,}")
        
        # Define search space
        param_grid = self.define_search_space()
        all_combinations = list(ParameterGrid(param_grid))
        
        print(f"\n🔍 Testing {len(all_combinations)} parameter combinations...")
        print("This will take a while. Grab a coffee! ☕")
        print("="*70)
        
        start_time = datetime.now()
        
        for i, params in enumerate(all_combinations, 1):
            print(f"\n[{i}/{len(all_combinations)}] Testing:")
            for key, val in params.items():
                print(f"  {key}: {val}")
            
            try:
                accuracy = self.train_with_params(X_train, y_train, X_val, y_val, params)
                
                print(f"  → Validation Accuracy: {accuracy*100:.2f}%")
                
                result = {
                    'combination': i,
                    'params': params,
                    'accuracy': accuracy,
                    'timestamp': datetime.now().isoformat()
                }
                
                self.results.append(result)
                
                # Track best
                if accuracy > self.best_accuracy:
                    self.best_accuracy = accuracy
                    self.best_params = params
                    print(f"  ✨ New best! {accuracy*100:.2f}%")
                
            except Exception as e:
                print(f"  ❌ Failed: {e}")
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        # Summary
        print("\n" + "="*70)
        print("📊 TUNING RESULTS")
        print("="*70)
        print(f"Duration: {duration}")
        print(f"Combinations tested: {len(self.results)}")
        print(f"\n🏆 BEST PARAMETERS:")
        print(f"  Accuracy: {self.best_accuracy*100:.2f}%")
        for key, val in self.best_params.items():
            print(f"  {key}: {val}")
        
        # Save results
        results_path = Path(config_forex.FOREX_MODELS_DIR) / f"tuning_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(results_path, 'w') as f:
            json.dump({
                'best_params': self.best_params,
                'best_accuracy': self.best_accuracy,
                'all_results': self.results
            }, f, indent=2)
        
        print(f"\n💾 Results saved to: {results_path}")
        print("="*70)
        print(f"\n✅ Next: Update config_forex.py with best parameters and retrain")
        
        return self.best_params


def main():
    """Run hyperparameter tuning"""
    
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
    
    # Run tuning
    tuner = HyperparameterTuner()
    best_params = tuner.tune(X, y)
    
    # Print instructions
    print("\n" + "="*70)
    print("📝 TO APPLY BEST PARAMETERS:")
    print("="*70)
    print("1. Open config/config_forex.py")
    print("2. Update these values:")
    for key, val in best_params.items():
        if key == 'learning_rate':
            print(f"   LEARNING_RATE = {val}")
        elif key == 'dropout_rate':
            print(f"   DROPOUT_RATE = {val}")
        elif key == 'batch_size':
            print(f"   BATCH_SIZE = {val}")
        elif key == 'lstm_units_1':
            print(f"   LSTM_UNITS = [{val}, {val//2}]")
    print("3. In scripts/train_forex.py, update FocalLoss:")
    print(f"   FocalLoss(alpha={best_params['focal_alpha']}, gamma={best_params['focal_gamma']})")
    print("4. Retrain: python scripts/train_forex.py")
    print("="*70)


if __name__ == "__main__":
    main()