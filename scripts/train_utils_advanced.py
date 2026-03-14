"""
Advanced Training Utilities
Curriculum learning, hybrid losses, drift monitoring, explainability
"""

import numpy as np
import keras
from keras import backend as K
from keras.callbacks import Callback
from keras.losses import Loss
from typing import Dict, List, Tuple, Optional
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class HybridLoss(Loss):
    """
    Hybrid objective: combines directional accuracy + magnitude prediction
    Loss = α × MAE(price) + β × BCE(direction)
    """
    
    def __init__(self, alpha=0.6, beta=0.4, name='hybrid_loss'):
        super().__init__(name=name)
        self.alpha = alpha  # Weight for magnitude
        self.beta = beta    # Weight for direction
        
    def call(self, y_true, y_pred):
        # Magnitude loss (MAE)
        magnitude_loss = K.mean(K.abs(y_true - y_pred))
        
        # Directional loss (BCE on sign)
        y_true_sign = K.cast(K.greater(y_true, 0), 'float32')
        y_pred_sign = K.cast(K.greater(y_pred, 0), 'float32')
        direction_loss = K.binary_crossentropy(y_true_sign, y_pred_sign)
        
        return self.alpha * magnitude_loss + self.beta * direction_loss


class ConfidenceCalibrationLoss(Loss):
    """
    Adds confidence regularization to encourage calibrated predictions
    Loss = main_loss + λ × confidence_penalty
    """
    
    def __init__(self, base_loss='mse', lambda_conf=0.1, name='calibrated_loss'):
        super().__init__(name=name)
        self.base_loss = base_loss
        self.lambda_conf = lambda_conf
        
    def call(self, y_true, y_pred):
        # Base loss
        if self.base_loss == 'mse':
            base = K.mean(K.square(y_true - y_pred))
        else:  # sparse_categorical_crossentropy
            base = K.sparse_categorical_crossentropy(y_true, y_pred)
        
        # Confidence penalty (entropy regularization)
        # Lower entropy = higher confidence (should match accuracy)
        probs = K.softmax(y_pred)
        entropy = -K.sum(probs * K.log(probs + 1e-10), axis=-1)
        confidence_penalty = K.mean(entropy)
        
        return base + self.lambda_conf * confidence_penalty


class CurriculumScheduler(Callback):
    """
    Implements curriculum learning: easy samples → hard samples
    Gradually increases difficulty based on volatility
    """
    
    def __init__(self, X_train, y_train, volatility_scores, 
                 start_percentile=30, end_percentile=100, epochs=100):
        super().__init__()
        self.X_full = X_train
        self.y_full = y_train
        self.volatility = volatility_scores
        self.start_pct = start_percentile
        self.end_pct = end_percentile
        self.total_epochs = epochs
        
    def on_epoch_begin(self, epoch, logs=None):
        # Calculate current difficulty threshold
        progress = min(1.0, epoch / self.total_epochs)
        current_pct = self.start_pct + (self.end_pct - self.start_pct) * progress
        
        # Select samples below threshold
        threshold = np.percentile(self.volatility, current_pct)
        mask = self.volatility <= threshold
        
        # Update training data
        X_curr = self.X_full[mask]
        y_curr = self.y_full[mask]
        
        print(f"\n   Curriculum: {current_pct:.1f}% difficulty, {len(X_curr):,} samples")
        
        # Note: In practice, you'd need to modify fit() to accept dynamic data
        # This is a template showing the concept


class DriftMonitor(Callback):
    """
    Monitors data drift using Kolmogorov-Smirnov test
    Alerts when feature distributions deviate from baseline
    """
    
    def __init__(self, X_baseline, drift_threshold=0.05, check_every=5):
        super().__init__()
        self.X_baseline = X_baseline
        self.threshold = drift_threshold
        self.check_every = check_every
        self.drift_detected = False
        
    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.check_every != 0:
            return
        
        # Get current batch (in real deployment, this would be recent data)
        # For training, we skip this check
        # In production: compare new data to baseline
        pass
    
    def check_drift(self, X_new):
        """Check for distribution drift using KS test"""
        n_features = X_new.shape[-1]
        p_values = []
        
        for i in range(n_features):
            baseline_feat = self.X_baseline[:, -1, i]  # Last timestep
            new_feat = X_new[:, -1, i]
            
            # Kolmogorov-Smirnov test
            statistic, p_value = stats.ks_2samp(baseline_feat, new_feat)
            p_values.append(p_value)
        
        # Count features with significant drift
        drifted = sum(p < self.threshold for p in p_values)
        drift_pct = drifted / n_features
        
        if drift_pct > 0.2:  # More than 20% features drifted
            print(f"\n⚠️  DRIFT DETECTED: {drift_pct*100:.1f}% features changed")
            self.drift_detected = True
        
        return drift_pct, p_values


class EnsembleStacker:
    """
    Stacks predictions from multiple models using meta-learner
    Combines LSTM + CNN + Transformer outputs
    """
    
    def __init__(self, models: List):
        self.models = models
        self.meta_learner = None
        self.is_classification = False
        self.n_classes = None
        
    def build_meta_learner(self, n_models: int, n_classes: int, output_dim: int = 1):
        """Simple dense meta-learner"""
        from keras.models import Sequential
        from keras.layers import Dense, Dropout
        
        # For classification, input is n_models * n_classes
        # For regression, input is n_models
        if self.is_classification:
            input_dim = n_models * n_classes
        else:
            input_dim = n_models
        
        meta = Sequential([
            Dense(32, activation='relu', input_shape=(input_dim,)),
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(output_dim, activation='softmax' if output_dim > 1 else 'linear')
        ])
        
        if output_dim > 1:
            meta.compile(
                optimizer='adam', 
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
        else:
            meta.compile(optimizer='adam', loss='mse')
        
        return meta
    
    def train_ensemble(self, X_train, y_train, X_val, y_val):
        """Train meta-learner on base model predictions"""
        print(f"\n🔧 Training ensemble meta-learner...")
        
        # Get predictions from all base models
        train_preds_list = []
        val_preds_list = []
        
        for i, model in enumerate(self.models):
            print(f"   Getting predictions from model {i+1}/{len(self.models)}...")
            train_pred = model.predict(X_train, verbose=0)
            val_pred = model.predict(X_val, verbose=0)
            
            # Check if classification (2D output) or regression (1D output)
            if len(train_pred.shape) > 1 and train_pred.shape[1] > 1:
                # Classification: keep all class probabilities
                self.is_classification = True
                self.n_classes = train_pred.shape[1]
                train_preds_list.append(train_pred)
                val_preds_list.append(val_pred)
            else:
                # Regression: flatten to 1D
                self.is_classification = False
                train_preds_list.append(train_pred.flatten())
                val_preds_list.append(val_pred.flatten())
        
        # Stack predictions appropriately
        if self.is_classification:
            # For classification: concatenate all probabilities
            # Shape: (n_samples, n_models * n_classes)
            train_preds = np.concatenate(train_preds_list, axis=1)
            val_preds = np.concatenate(val_preds_list, axis=1)
            output_dim = self.n_classes
            
            print(f"   Classification mode: {self.n_classes} classes")
            print(f"   Meta-learner input shape: {train_preds.shape}")
        else:
            # For regression: stack as columns
            # Shape: (n_samples, n_models)
            train_preds = np.column_stack(train_preds_list)
            val_preds = np.column_stack(val_preds_list)
            output_dim = 1
            
            print(f"   Regression mode")
            print(f"   Meta-learner input shape: {train_preds.shape}")
        
        # Verify shapes match
        assert train_preds.shape[0] == y_train.shape[0], \
            f"Shape mismatch: train_preds {train_preds.shape[0]} vs y_train {y_train.shape[0]}"
        assert val_preds.shape[0] == y_val.shape[0], \
            f"Shape mismatch: val_preds {val_preds.shape[0]} vs y_val {y_val.shape[0]}"
        
        print(f"   ✓ Shapes verified: X={train_preds.shape}, y={y_train.shape}")
        
        # Build and train meta-learner
        self.meta_learner = self.build_meta_learner(
            n_models=len(self.models),
            n_classes=self.n_classes if self.is_classification else 1,
            output_dim=output_dim
        )
        
        self.meta_learner.fit(
            train_preds, y_train,
            validation_data=(val_preds, y_val),
            epochs=50,
            batch_size=32,
            verbose=0
        )
        
        print(f"   ✓ Ensemble trained with {len(self.models)} base models")
    
    def predict(self, X):
        """Make ensemble prediction"""
        # Get base predictions
        preds_list = []
        
        for model in self.models:
            pred = model.predict(X, verbose=0)
            
            if self.is_classification:
                preds_list.append(pred)
            else:
                preds_list.append(pred.flatten())
        
        # Stack predictions
        if self.is_classification:
            base_preds = np.concatenate(preds_list, axis=1)
        else:
            base_preds = np.column_stack(preds_list)
        
        # Meta-learner combines them
        return self.meta_learner.predict(base_preds, verbose=0)


class ExplainabilityAnalyzer:
    """
    SHAP-based explainability for model predictions
    Tracks feature importance over time
    """
    
    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.shap_values = None
        
    def compute_shap_values(self, X_sample, method='gradient'):
        """
        Compute SHAP values for sample predictions
        
        Methods:
        - 'gradient': For neural networks (fast)
        - 'deep': More accurate but slower
        """
        try:
            import shap
        except ImportError:
            print("⚠️  SHAP not installed. Run: pip install shap")
            return None
        
        print("Computing SHAP values...")
        
        if method == 'gradient':
            # Gradient-based explainer (fast)
            explainer = shap.GradientExplainer(self.model, X_sample[:100])
        else:
            # DeepExplainer (more accurate)
            explainer = shap.DeepExplainer(self.model, X_sample[:100])
        
        # Compute SHAP values
        self.shap_values = explainer.shap_values(X_sample[:500])
        
        return self.shap_values
    
    def get_feature_importance(self):
        """Get global feature importance from SHAP values"""
        if self.shap_values is None:
            print("⚠️  Run compute_shap_values() first")
            return None
        
        # Average absolute SHAP values across samples and timesteps
        importance = np.mean(np.abs(self.shap_values), axis=(0, 1))
        
        # Sort by importance
        indices = np.argsort(importance)[::-1]
        
        print("\n🔍 Top 10 Most Important Features:")
        for i, idx in enumerate(indices[:10]):
            print(f"   {i+1}. {self.feature_names[idx]}: {importance[idx]:.4f}")
        
        return dict(zip(self.feature_names, importance))
    
    def plot_waterfall(self, sample_idx=0):
        """Plot SHAP waterfall for single prediction"""
        try:
            import shap
        except ImportError:
            return
        
        if self.shap_values is None:
            print("⚠️  Run compute_shap_values() first")
            return
        
        shap.waterfall_plot(
            shap.Explanation(
                values=self.shap_values[sample_idx][-1],  # Last timestep
                base_values=0,
                data=self.feature_names
            )
        )


class CurriculumDataGenerator:
    """
    Data generator for curriculum learning
    Yields progressively harder samples during training
    """
    
    def __init__(self, X, y, volatility_scores, batch_size=32):
        self.X = X
        self.y = y
        self.volatility = volatility_scores
        self.batch_size = batch_size
        self.current_difficulty = 0.3  # Start at 30th percentile
        
    def set_difficulty(self, difficulty: float):
        """Set current difficulty level (0.0 to 1.0)"""
        self.current_difficulty = difficulty
    
    def generate(self):
        """Generate batches at current difficulty"""
        # Select samples below difficulty threshold
        threshold = np.percentile(self.volatility, self.current_difficulty * 100)
        valid_indices = np.where(self.volatility <= threshold)[0]
        
        while True:
            # Shuffle valid indices
            np.random.shuffle(valid_indices)
            
            # Yield batches
            for i in range(0, len(valid_indices), self.batch_size):
                batch_indices = valid_indices[i:i + self.batch_size]
                yield self.X[batch_indices], self.y[batch_indices]


def compute_volatility_scores(X: np.ndarray) -> np.ndarray:
    """
    Compute volatility score for each sequence
    Used for curriculum learning
    """
    # Use price features (assuming they're in the data)
    # Calculate std of returns in each sequence
    volatility = np.std(X[:, :, 0], axis=1)  # First feature assumed to be price/return
    return volatility


def train_with_curriculum(model, X_train, y_train, X_val, y_val, 
                          epochs=100, batch_size=32):
    """
    Train model with curriculum learning
    """
    # Compute difficulty scores
    volatility = compute_volatility_scores(X_train)
    
    # Create generator
    generator = CurriculumDataGenerator(X_train, y_train, volatility, batch_size)
    
    # Training loop with increasing difficulty
    for epoch in range(epochs):
        # Update difficulty (30% → 100% over training)
        difficulty = 0.3 + 0.7 * (epoch / epochs)
        generator.set_difficulty(difficulty)
        
        # Train for one epoch
        history = model.fit(
            generator.generate(),
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=(X_val, y_val),
            epochs=1,
            verbose=1
        )
        
        print(f"Epoch {epoch+1}/{epochs} - Difficulty: {difficulty*100:.1f}%")
    
    return model


def build_ensemble_models(input_shape, num_classes=1):
    """
    Build diverse model architectures for ensemble
    Returns: [LSTM, CNN, Transformer]
    """
    from keras.models import Sequential
    from keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
    
    models = []
    
    # Model 1: LSTM
    lstm_model = Sequential([
        LSTM(128, input_shape=input_shape, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(num_classes, activation='softmax' if num_classes > 1 else 'linear')
    ])
    lstm_model.compile(optimizer='adam', loss='mse' if num_classes == 1 else 'sparse_categorical_crossentropy')
    models.append(lstm_model)
    
    # Model 2: CNN
    cnn_model = Sequential([
        Conv1D(64, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Conv1D(32, kernel_size=3, activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax' if num_classes > 1 else 'linear')
    ])
    cnn_model.compile(optimizer='adam', loss='mse' if num_classes == 1 else 'sparse_categorical_crossentropy')
    models.append(cnn_model)
    
    # Model 3: Simplified Transformer (from earlier implementation)
    # Would use TemporalAttentionLayer here
    
    return models


def monitor_drift_realtime(X_baseline, X_new, feature_names):
    """
    Real-time drift monitoring for production
    Returns drift report
    """
    monitor = DriftMonitor(X_baseline, drift_threshold=0.05)
    drift_pct, p_values = monitor.check_drift(X_new)
    
    report = {
        'drift_percentage': drift_pct,
        'drifted_features': []
    }
    
    for i, p_val in enumerate(p_values):
        if p_val < 0.05:
            report['drifted_features'].append({
                'feature': feature_names[i],
                'p_value': p_val
            })
    
    return report


# Example usage functions

def example_hybrid_loss_training():
    """Example: Training with hybrid loss"""
    from keras.models import Sequential
    from keras.layers import LSTM, Dense
    
    # Build model
    model = Sequential([
        LSTM(64, input_shape=(60, 50)),
        Dense(1)
    ])
    
    # Use hybrid loss
    hybrid_loss = HybridLoss(alpha=0.6, beta=0.4)
    model.compile(optimizer='adam', loss=hybrid_loss)
    
    return model


def example_confidence_calibration():
    """Example: Training with confidence calibration"""
    from keras.models import Sequential
    from keras.layers import LSTM, Dense
    
    model = Sequential([
        LSTM(64, input_shape=(60, 50)),
        Dense(3, activation='softmax')  # 3-class
    ])
    
    # Use calibrated loss
    calibrated_loss = ConfidenceCalibrationLoss(
        base_loss='sparse_categorical_crossentropy',
        lambda_conf=0.1
    )
    
    model.compile(optimizer='adam', loss=calibrated_loss)
    
    return model


def example_ensemble_training(X_train, y_train, X_val, y_val):
    """Example: Train ensemble with stacking"""
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    # Build base models
    models = build_ensemble_models(input_shape, num_classes=1)
    
    # Train each base model
    for i, model in enumerate(models):
        print(f"\nTraining base model {i+1}/{len(models)}...")
        model.fit(X_train, y_train, validation_data=(X_val, y_val), 
                 epochs=30, batch_size=32, verbose=0)
    
    # Stack with meta-learner
    stacker = EnsembleStacker(models)
    stacker.train_ensemble(X_train, y_train, X_val, y_val)
    
    return stacker


if __name__ == "__main__":
    print("Advanced Training Utilities")
    print("=" * 50)
    print("Features:")
    print("  1. Hybrid Loss (direction + magnitude)")
    print("  2. Confidence Calibration")
    print("  3. Curriculum Learning")
    print("  4. Ensemble Stacking")
    print("  5. SHAP Explainability")
    print("  6. Drift Monitoring")