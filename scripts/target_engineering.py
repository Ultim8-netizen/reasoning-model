"""
Target Engineering Module
Creates economically meaningful prediction targets
ENHANCED: Percentile-based adaptive thresholds for better class balance
UPDATED: Added support for generic 'classification' target type
"""

import numpy as np
import pandas as pd

class TargetEngineer:
    """
    Creates multiple target formulations optimized for trading
    ENHANCED: Auto-adaptive thresholds based on data distribution
    UPDATED: Support for generic 'classification' type with NUM_CLASSES
    """
    
    def __init__(self, target_type='tristate', prediction_horizon=1, config=None):
        """
        Args:
            target_type: 'regression', 'binary', 'tristate', 'profit_target', 'classification'
            prediction_horizon: Periods ahead to predict
            config: Config object with thresholds
        """
        self.target_type = target_type
        self.prediction_horizon = prediction_horizon
        self.config = config
        self.adaptive_thresholds = None
        
        # Handle generic 'classification' type
        if target_type == 'classification' and config:
            self.num_classes = getattr(config, 'NUM_CLASSES', 2)
            self.classification_thresholds = getattr(config, 'CLASSIFICATION_THRESHOLDS', [0.0])
        
    def create_target(self, df):
        """
        Create target based on configured type
        
        Returns:
            target: pd.Series or np.array
            num_classes: int (1 for regression, 2 for binary, 3 for tristate)
        """
        if self.target_type == 'regression':
            return self._create_regression_target(df), 1
        elif self.target_type == 'binary':
            return self._create_binary_target(df), 2
        elif self.target_type == 'tristate':
            return self._create_tristate_target(df), 3
        elif self.target_type == 'profit_target':
            return self._create_profit_target(df), 2
        elif self.target_type == 'classification':
            return self._create_classification_target(df)
        else:
            raise ValueError(f"Unknown target type: {self.target_type}")
    
    def _create_classification_target(self, df):
        """
        Generic classification target based on NUM_CLASSES and CLASSIFICATION_THRESHOLDS
        Handles binary (2 classes) or multi-class (3+ classes) based on config
        """
        future_return = df['returns'].shift(-self.prediction_horizon)
        
        if self.num_classes == 2:
            # Binary classification
            threshold = self.classification_thresholds[0] if self.classification_thresholds else 0.0
            target = (future_return > threshold).astype(int)
            print(f"\n📊 Binary Classification Target:")
            print(f"  Threshold: {threshold:.4f} ({threshold*100:.2f}%)")
            return target, 2
            
        elif self.num_classes == 3:
            # Tristate classification
            if len(self.classification_thresholds) >= 2:
                down_threshold = self.classification_thresholds[0]
                up_threshold = self.classification_thresholds[1]
            else:
                # Fallback to percentile-based
                down_threshold = np.percentile(future_return.dropna(), 33)
                up_threshold = np.percentile(future_return.dropna(), 67)
            
            target = np.ones(len(df)) * 1  # Default: neutral
            target[future_return > up_threshold] = 2  # Strong up
            target[future_return < down_threshold] = 0  # Strong down
            
            print(f"\n📊 Tristate Classification Target:")
            print(f"  Down threshold: {down_threshold:.4f} ({down_threshold*100:.2f}%)")
            print(f"  Up threshold: {up_threshold:.4f} ({up_threshold*100:.2f}%)")
            
            return pd.Series(target, index=df.index, dtype=int), 3
            
        else:
            # Multi-class (4+ classes) - use percentile-based buckets
            percentiles = np.linspace(0, 100, self.num_classes + 1)[1:-1]
            thresholds = [np.percentile(future_return.dropna(), p) for p in percentiles]
            
            target = np.zeros(len(df), dtype=int)
            for i, thresh in enumerate(thresholds):
                target[future_return > thresh] = i + 1
            
            print(f"\n📊 Multi-Class Classification Target ({self.num_classes} classes):")
            for i, thresh in enumerate(thresholds):
                print(f"  Threshold {i}: {thresh:.4f} ({thresh*100:.2f}%)")
            
            return pd.Series(target, index=df.index, dtype=int), self.num_classes
    
    def _create_regression_target(self, df):
        """Simple return prediction"""
        future_return = df['returns'].shift(-self.prediction_horizon)
        return future_return
    
    def _create_binary_target(self, df):
        """Binary classification: Up (1) or Down (0)"""
        future_return = df['returns'].shift(-self.prediction_horizon)
        threshold = getattr(self.config, 'BINARY_THRESHOLD', 0.0)
        
        target = (future_return > threshold).astype(int)
        return target
    
    def _create_tristate_target(self, df):
        """
        3-class classification: Strong Down (0) / Neutral (1) / Strong Up (2)
        ENHANCED: Support percentile-based thresholds for better balance
        """
        future_return = df['returns'].shift(-self.prediction_horizon)
        
        # Check if percentile-based thresholds are enabled
        use_percentile = getattr(self.config, 'USE_PERCENTILE_THRESHOLDS', False)
        
        if use_percentile:
            # ADAPTIVE: Calculate thresholds from data distribution
            percentile_up = getattr(self.config, 'PERCENTILE_UP', 67)
            percentile_down = getattr(self.config, 'PERCENTILE_DOWN', 33)
            
            up_threshold = np.percentile(future_return.dropna(), percentile_up)
            down_threshold = np.percentile(future_return.dropna(), percentile_down)
            
            # Store for logging
            self.adaptive_thresholds = {
                'up': up_threshold,
                'down': down_threshold
            }
            
            print(f"\n📊 Adaptive thresholds calculated:")
            print(f"  Down threshold (P{percentile_down}): {down_threshold:.4f} ({down_threshold*100:.2f}%)")
            print(f"  Up threshold (P{percentile_up}): {up_threshold:.4f} ({up_threshold*100:.2f}%)")
        else:
            # Fixed thresholds from config
            up_threshold = getattr(self.config, 'TRISTATE_UP_THRESHOLD', 0.0015)
            down_threshold = getattr(self.config, 'TRISTATE_DOWN_THRESHOLD', -0.0015)
        
        # Create tri-state target
        target = np.ones(len(df)) * 1  # Default: neutral
        target[future_return > up_threshold] = 2  # Strong up
        target[future_return < down_threshold] = 0  # Strong down
        
        return pd.Series(target, index=df.index, dtype=int)
    
    def _create_profit_target(self, df):
        """
        Trading-oriented: Will price hit take-profit before stop-loss?
        """
        take_profit = getattr(self.config, 'TAKE_PROFIT_PCT', 0.02)
        stop_loss = getattr(self.config, 'STOP_LOSS_PCT', -0.01)
        
        targets = []
        
        for i in range(len(df)):
            if i + self.prediction_horizon >= len(df):
                targets.append(np.nan)
                continue
            
            # Get future prices
            future_prices = df['close'].iloc[i+1:i+self.prediction_horizon+1]
            current_price = df['close'].iloc[i]
            
            # Calculate returns from current price
            future_returns = (future_prices - current_price) / current_price
            
            # Check which threshold hit first
            hit_tp = (future_returns >= take_profit).any()
            hit_sl = (future_returns <= stop_loss).any()
            
            if hit_tp and not hit_sl:
                targets.append(1)  # Profit
            elif hit_sl and not hit_tp:
                targets.append(0)  # Loss
            elif hit_tp and hit_sl:
                # Both hit - check which came first
                tp_idx = future_returns[future_returns >= take_profit].index[0]
                sl_idx = future_returns[future_returns <= stop_loss].index[0]
                targets.append(1 if tp_idx < sl_idx else 0)
            else:
                # Neither hit - use final return
                final_return = future_returns.iloc[-1] if len(future_returns) > 0 else 0
                targets.append(1 if final_return > 0 else 0)
        
        return pd.Series(targets, index=df.index)
    
    def analyze_target_quality(self, target, verbose=True):
        """
        Evaluate target quality and class balance
        
        Returns:
            dict with statistics
        """
        # Remove NaN
        target_clean = target.dropna()
        
        # Class distribution
        if self.target_type == 'regression':
            stats = {
                'count': len(target_clean),
                'mean': target_clean.mean(),
                'std': target_clean.std(),
                'min': target_clean.min(),
                'max': target_clean.max()
            }
        else:
            value_counts = target_clean.value_counts(normalize=True).sort_index()
            stats = {
                'count': len(target_clean),
                'class_distribution': value_counts.to_dict(),
                'max_imbalance': value_counts.max(),
                'min_imbalance': value_counts.min(),
                'imbalance_ratio': value_counts.max() / value_counts.min() if value_counts.min() > 0 else np.inf
            }
        
        if verbose:
            print("\n📊 Target Analysis:")
            print(f"  Target type: {self.target_type}")
            print(f"  Total samples: {stats['count']:,}")
            
            if self.target_type == 'regression':
                print(f"  Mean: {stats['mean']:.6f}")
                print(f"  Std: {stats['std']:.6f}")
                print(f"  Range: [{stats['min']:.4f}, {stats['max']:.4f}]")
            else:
                print(f"  Class distribution:")
                for cls, pct in stats['class_distribution'].items():
                    class_name = self._get_class_name(int(cls))
                    count = int(pct * stats['count'])
                    print(f"    {class_name}: {pct*100:.1f}% ({count:,} samples)")
                
                print(f"  Imbalance ratio: {stats['imbalance_ratio']:.1f}:1")
                
                # Enhanced warnings
                if stats['imbalance_ratio'] > 10:
                    print("  ⚠️  SEVERE IMBALANCE! (>10:1)")
                    print("     → Using focal loss + balanced batches (already enabled)")
                    print("     → Consider relaxing thresholds further")
                elif stats['imbalance_ratio'] > 3:
                    print("  ⚡ Moderate imbalance detected")
                    print("     → Class weights and focal loss will help")
                else:
                    print("  ✓ Class balance acceptable")
        
        return stats
    
    def _get_class_name(self, class_idx):
        """Get human-readable class name"""
        if self.target_type == 'binary' or (self.target_type == 'classification' and getattr(self, 'num_classes', 2) == 2):
            return "Up" if class_idx == 1 else "Down"
        elif self.target_type == 'tristate' or (self.target_type == 'classification' and getattr(self, 'num_classes', 2) == 3):
            return {0: "Strong Down", 1: "Neutral", 2: "Strong Up"}[class_idx]
        elif self.target_type == 'profit_target':
            return "Profit" if class_idx == 1 else "Loss"
        return f"Class {class_idx}"
    
    def get_class_weights(self, target):
        """
        Calculate class weights for imbalanced data
        
        Returns:
            dict: {class_idx: weight}
        """
        if self.target_type == 'regression':
            return None
        
        target_clean = target.dropna()
        
        # Calculate balanced weights
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(target_clean)
        weights = compute_class_weight(
            'balanced',
            classes=classes,
            y=target_clean
        )
        
        class_weights = {int(c): w for c, w in zip(classes, weights)}
        
        print("\n⚖️  Class weights (for balanced training):")
        for cls, weight in class_weights.items():
            class_name = self._get_class_name(cls)
            print(f"    {class_name}: {weight:.3f}")
        
        return class_weights
    
    def create_multi_horizon_targets(self, df, horizons=[1, 3, 5]):
        """
        Create targets for multiple horizons
        Useful for multi-task learning
        """
        targets = {}
        
        for h in horizons:
            self.prediction_horizon = h
            target, num_classes = self.create_target(df)
            targets[f'target_h{h}'] = target
        
        return pd.DataFrame(targets, index=df.index)