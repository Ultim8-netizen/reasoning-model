"""
Unified State-of-the-Art Forex Training v7.0 - COMPLETE & VERIFIED
All architectures + comprehensive monitoring + proper execution
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import json

import tensorflow as tf
import keras
from keras import ops
from keras.models import Model
from keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization, Input,
    Bidirectional, Concatenate, GlobalAveragePooling1D,
    Attention, LayerNormalization, MultiHeadAttention, Layer
)
from keras.callbacks import EarlyStopping, ModelCheckpoint, Callback
from keras.optimizers import Adam, AdamW
from keras.regularizers import l1_l2, l2
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

try:
    from config import config_forex as config
    print("✓ Config loaded")
except:
    print("⚠️  Config fallback")
    class config:
        FOREX_PROCESSED_DIR = Path("data/processed/forex")
        FOREX_MODELS_DIR = Path("models/forex")
        BATCH_SIZE = 32
        EPOCHS = 200
        LEARNING_RATE = 0.001


# ============================================================================
# SMART BATCH GENERATOR
# ============================================================================

class SmartBalancedGenerator(keras.utils.Sequence):
    def __init__(self, X, y, batch_size=32, target_balance=0.45, augment=False, shuffle=True):
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.target_balance = target_balance
        self.augment = augment
        self.shuffle = shuffle
        
        unique, counts = np.unique(y, return_counts=True)
        self.class_counts = dict(zip(unique, counts))
        
        self.minority_class = 0 if self.class_counts[0] < self.class_counts[1] else 1
        self.majority_class = 1 - self.minority_class
        
        self.minority_indices = np.where(y == self.minority_class)[0]
        self.majority_indices = np.where(y == self.majority_class)[0]
        
        self.minority_per_batch = int(batch_size * target_balance)
        self.majority_per_batch = batch_size - self.minority_per_batch
        
        self.n_batches = min(
            len(self.minority_indices) // self.minority_per_batch,
            len(self.majority_indices) // self.majority_per_batch
        )
        
        print(f"   Generator: {self.n_batches} batches")
        print(f"   Balance: {target_balance:.1%} minority / {1-target_balance:.1%} majority")
        
        self.on_epoch_end()
    
    def __len__(self):
        return self.n_batches
    
    def __getitem__(self, index):
        start_min = index * self.minority_per_batch
        end_min = start_min + self.minority_per_batch
        start_maj = index * self.majority_per_batch
        end_maj = start_maj + self.majority_per_batch
        
        minority_batch = self.shuffled_minority[start_min:end_min]
        majority_batch = self.shuffled_majority[start_maj:end_maj]
        
        batch_indices = np.concatenate([minority_batch, majority_batch])
        
        if self.shuffle:
            np.random.shuffle(batch_indices)
        
        X_batch = self.X[batch_indices]
        y_batch = self.y[batch_indices]
        
        if self.augment:
            noise = np.random.normal(0, 0.002, X_batch.shape)
            X_batch = X_batch + noise
        
        return X_batch, y_batch
    
    def on_epoch_end(self):
        self.shuffled_minority = np.random.choice(
            self.minority_indices, 
            size=self.n_batches * self.minority_per_batch,
            replace=True
        )
        self.shuffled_majority = np.random.choice(
            self.majority_indices,
            size=self.n_batches * self.majority_per_batch,
            replace=False
        )


# ============================================================================
# MONITORING CALLBACK
# ============================================================================

class UnifiedMonitoringCallback(Callback):
    def __init__(self, validation_data, class_names=['Down', 'Up'], 
                 collapse_threshold=0.25, log_path=None):
        super().__init__()
        self.validation_data = validation_data
        self.class_names = class_names
        self.collapse_threshold = collapse_threshold
        self.log_path = log_path
        
        self.best_balanced_acc = 0.0
        self.collapse_count = 0
        self.epochs_since_improvement = 0
        
        self.history_log = {
            'epoch': [], 'balanced_accuracy': [], 'min_recall': [],
            'max_recall': [], 'recall_gap': [], 'confidence_mean': [],
            'confidence_std': [], 'prediction_entropy': [], 'roc_auc': []
        }
    
    def on_epoch_end(self, epoch, logs=None):
        X_val, y_val = self.validation_data
        
        y_pred_prob = self.model.predict(X_val, verbose=0)
        y_pred_classes = np.argmax(y_pred_prob, axis=1)
        
        recalls = []
        precisions = []
        f1_scores = []
        
        for cls in range(len(self.class_names)):
            mask = (y_val == cls)
            pred_mask = (y_pred_classes == cls)
            
            if mask.sum() > 0:
                tp = ((y_val == cls) & (y_pred_classes == cls)).sum()
                recall = tp / mask.sum()
                precision = tp / pred_mask.sum() if pred_mask.sum() > 0 else 0.0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                
                recalls.append(recall)
                precisions.append(precision)
                f1_scores.append(f1)
        
        balanced_acc = np.mean(recalls)
        min_recall = min(recalls)
        max_recall = max(recalls)
        recall_gap = max_recall - min_recall
        
        confidence_max = np.max(y_pred_prob, axis=1)
        confidence_mean = np.mean(confidence_max)
        confidence_std = np.std(confidence_max)
        
        entropy = -np.mean(np.sum(y_pred_prob * np.log(y_pred_prob + 1e-10), axis=1))
        
        try:
            roc_auc = roc_auc_score(y_val, y_pred_prob[:, 1])
        except:
            roc_auc = 0.5
        
        if (epoch + 1) % 5 == 0 or balanced_acc > self.best_balanced_acc:
            print(f"\n{'='*70}")
            print(f"📊 Epoch {epoch + 1} Validation Metrics")
            print(f"{'='*70}")
            
            for i, cls_name in enumerate(self.class_names):
                print(f"  {cls_name:8s}: Recall={recalls[i]*100:5.2f}% | "
                      f"Precision={precisions[i]*100:5.2f}% | F1={f1_scores[i]*100:5.2f}%")
            
            print(f"\n  Balanced Acc:   {balanced_acc*100:5.2f}%")
            print(f"  ROC AUC:        {roc_auc:.4f}")
            print(f"  Recall Gap:     {recall_gap*100:5.2f}%")
        
        if min_recall < self.collapse_threshold:
            self.collapse_count += 1
            print(f"\n  ⚠️  COLLAPSE WARNING #{self.collapse_count}")
            
            if self.collapse_count >= 5:
                print(f"     ❌ STOPPING: Persistent collapse")
                self.model.stop_training = True
        else:
            self.collapse_count = 0
        
        if balanced_acc > self.best_balanced_acc:
            improvement = balanced_acc - self.best_balanced_acc
            self.best_balanced_acc = balanced_acc
            self.epochs_since_improvement = 0
            if (epoch + 1) % 5 == 0 or improvement > 0.01:
                print(f"\n  ✅ NEW BEST! (+{improvement*100:.2f}%)")
        else:
            self.epochs_since_improvement += 1
        
        if logs is not None:
            logs['balanced_accuracy'] = balanced_acc
            logs['min_recall'] = min_recall
            logs['max_recall'] = max_recall
            logs['recall_gap'] = recall_gap
            logs['avg_confidence'] = confidence_mean
            logs['roc_auc'] = roc_auc
        
        self.history_log['epoch'].append(epoch + 1)
        self.history_log['balanced_accuracy'].append(float(balanced_acc))
        self.history_log['min_recall'].append(float(min_recall))
        self.history_log['max_recall'].append(float(max_recall))
        self.history_log['recall_gap'].append(float(recall_gap))
        self.history_log['confidence_mean'].append(float(confidence_mean))
        self.history_log['confidence_std'].append(float(confidence_std))
        self.history_log['prediction_entropy'].append(float(entropy))
        self.history_log['roc_auc'].append(float(roc_auc))
        
        if (epoch + 1) % 5 == 0 or balanced_acc > self.best_balanced_acc:
            print(f"{'='*70}\n")
    
    def on_train_end(self, logs=None):
        if self.log_path:
            try:
                with open(self.log_path, 'w') as f:
                    json.dump(self.history_log, f, indent=2)
                print(f"📝 Training log saved: {self.log_path}")
            except Exception as e:
                print(f"⚠️  Could not save log: {e}")


# ============================================================================
# FOCAL LOSS
# ============================================================================

class FocalLoss(keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25, name='focal_loss', **kwargs):
        super().__init__(name=name, **kwargs)
        self.gamma = gamma
        self.alpha = alpha
    
    def call(self, y_true, y_pred):
        num_classes = ops.shape(y_pred)[-1]
        
        if len(y_true.shape) == 1 or (len(y_true.shape) == 2 and y_true.shape[-1] == 1):
            y_true_flat = ops.reshape(y_true, [-1])
            y_true_int = ops.cast(y_true_flat, 'int32')
            y_true_onehot = ops.one_hot(y_true_int, num_classes)
        else:
            y_true_onehot = ops.cast(y_true, 'float32')
        
        epsilon = keras.backend.epsilon()
        y_pred = ops.clip(y_pred, epsilon, 1.0 - epsilon)
        
        cross_entropy = -y_true_onehot * ops.log(y_pred)
        weight = ops.power(1 - y_pred, self.gamma)
        focal_loss = self.alpha * weight * cross_entropy
        
        return ops.sum(focal_loss, axis=-1)
    
    def get_config(self):
        config_dict = super().get_config()
        config_dict.update({'gamma': self.gamma, 'alpha': self.alpha})
        return config_dict


# ============================================================================
# LEARNING RATE SCHEDULE
# ============================================================================

class WarmupCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_lr, warmup_steps, total_steps, min_lr=1e-7):
        super().__init__()
        self.initial_lr = initial_lr
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
    
    def __call__(self, step):
        step = ops.cast(step, 'float32')
        warmup_steps = ops.cast(self.warmup_steps, 'float32')
        total_steps = ops.cast(self.total_steps, 'float32')
        
        warmup_lr = self.initial_lr * (step / warmup_steps)
        
        decay_steps = total_steps - warmup_steps
        decay_progress = (step - warmup_steps) / decay_steps
        cosine_decay = 0.5 * (1 + ops.cos(np.pi * decay_progress))
        decay_lr = self.min_lr + (self.initial_lr - self.min_lr) * cosine_decay
        
        lr = ops.where(step < warmup_steps, warmup_lr, decay_lr)
        return lr
    
    def get_config(self):
        return {
            'initial_lr': self.initial_lr,
            'warmup_steps': self.warmup_steps,
            'total_steps': self.total_steps,
            'min_lr': self.min_lr
        }


# ============================================================================
# TRANSFORMER COMPONENTS
# ============================================================================

class PositionalEncoding(Layer):
    def __init__(self, max_len=5000, d_model=128, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model
        
    def build(self, input_shape):
        position = np.arange(self.max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model))
        
        pe = np.zeros((self.max_len, self.d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        
        self.pe = self.add_weight(
            name='positional_encoding',
            shape=(self.max_len, self.d_model),
            initializer=keras.initializers.Constant(pe),
            trainable=False
        )
        
    def call(self, x):
        seq_len = ops.shape(x)[1]
        return x + self.pe[:seq_len, :]
    
    def get_config(self):
        return {'max_len': self.max_len, 'd_model': self.d_model}


class FeedForward(Layer):
    def __init__(self, d_model, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.d_ff = d_ff
        self.dropout_rate = dropout
        
    def build(self, input_shape):
        self.dense1 = Dense(self.d_ff, activation='gelu')
        self.dense2 = Dense(self.d_model)
        self.dropout = Dropout(self.dropout_rate)
        
    def call(self, x, training=False):
        x = self.dense1(x)
        x = self.dropout(x, training=training)
        x = self.dense2(x)
        return x
    
    def get_config(self):
        return {'d_model': self.d_model, 'd_ff': self.d_ff, 'dropout': self.dropout_rate}


class TransformerBlock(Layer):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.dropout_rate = dropout
        
    def build(self, input_shape):
        self.attention = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            dropout=self.dropout_rate
        )
        self.ffn = FeedForward(self.d_model, self.d_ff, self.dropout_rate)
        
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = Dropout(self.dropout_rate)
        self.dropout2 = Dropout(self.dropout_rate)
        
    def call(self, x, training=False, mask=None):
        attn_output = self.attention(x, x, attention_mask=mask, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        
        ffn_output = self.ffn(out1, training=training)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self):
        return {
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'd_ff': self.d_ff,
            'dropout': self.dropout_rate
        }


# ============================================================================
# ALL 5 ARCHITECTURES
# ============================================================================

class HierarchicalLSTM:
    @staticmethod
    def build(input_shape, num_classes=2, dropout=0.3):
        inputs = Input(shape=input_shape, name='input')
        
        short_term = inputs[:, -20:, :]
        lstm_short = LSTM(64, return_sequences=False, 
                         kernel_regularizer=l1_l2(l1=0.0, l2=0.005))(short_term)
        lstm_short = BatchNormalization()(lstm_short)
        lstm_short = Dropout(dropout)(lstm_short)
        
        medium_term = inputs[:, -40:, :]
        lstm_medium = LSTM(48, return_sequences=False,
                          kernel_regularizer=l1_l2(l1=0.0, l2=0.005))(medium_term)
        lstm_medium = BatchNormalization()(lstm_medium)
        lstm_medium = Dropout(dropout)(lstm_medium)
        
        lstm_long = LSTM(32, return_sequences=False,
                        kernel_regularizer=l1_l2(l1=0.0, l2=0.005))(inputs)
        lstm_long = BatchNormalization()(lstm_long)
        lstm_long = Dropout(dropout)(lstm_long)
        
        fusion = Concatenate()([lstm_short, lstm_medium, lstm_long])
        
        dense = Dense(64, activation='relu', kernel_regularizer=l1_l2(l1=0.0, l2=0.005))(fusion)
        dense = BatchNormalization()(dense)
        dense = Dropout(dropout)(dense)
        
        dense = Dense(32, activation='relu', kernel_regularizer=l1_l2(l1=0.0, l2=0.005))(dense)
        dense = Dropout(dropout * 0.5)(dense)
        
        outputs = Dense(num_classes, activation='softmax', bias_initializer='zeros')(dense)
        
        return Model(inputs=inputs, outputs=outputs, name='HierarchicalLSTM')


class BidirectionalAttentionLSTM:
    @staticmethod
    def build(input_shape, num_classes=2, dropout=0.3):
        inputs = Input(shape=input_shape, name='input')
        
        lstm1 = Bidirectional(LSTM(64, return_sequences=True, 
                                   kernel_regularizer=l1_l2(l1=0.0, l2=0.005)))(inputs)
        lstm1 = LayerNormalization()(lstm1)
        lstm1 = Dropout(dropout)(lstm1)
        
        lstm2 = Bidirectional(LSTM(48, return_sequences=True, 
                                   kernel_regularizer=l1_l2(l1=0.0, l2=0.005)))(lstm1)
        lstm2 = LayerNormalization()(lstm2)
        lstm2 = Dropout(dropout)(lstm2)
        
        attention = Attention()([lstm2, lstm2])
        pooled = GlobalAveragePooling1D()(attention)
        
        dense = Dense(48, activation='relu', kernel_regularizer=l1_l2(l1=0.0, l2=0.005))(pooled)
        dense = BatchNormalization()(dense)
        dense = Dropout(dropout)(dense)
        
        outputs = Dense(num_classes, activation='softmax', bias_initializer='zeros')(dense)
        
        return Model(inputs=inputs, outputs=outputs, name='BidirectionalAttentionLSTM')


class TemporalTransformer:
    @staticmethod
    def build(input_shape, num_classes=2, d_model=128, num_heads=8, 
              num_layers=4, d_ff=512, dropout=0.1):
        inputs = Input(shape=input_shape, name='input')
        
        x = Dense(d_model)(inputs)
        x = PositionalEncoding(max_len=input_shape[0], d_model=d_model)(x)
        x = Dropout(dropout)(x)
        
        for i in range(num_layers):
            x = TransformerBlock(d_model, num_heads, d_ff, dropout, 
                                name=f'transformer_block_{i}')(x)
        
        x = GlobalAveragePooling1D()(x)
        x = Dense(128, activation='gelu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(dropout)(x)
        x = Dense(64, activation='gelu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(dropout * 0.5)(x)
        
        outputs = Dense(num_classes, activation='softmax')(x)
        
        return Model(inputs=inputs, outputs=outputs, name='TemporalTransformer')


class HybridTransformerLSTM:
    @staticmethod
    def build(input_shape, num_classes=2, dropout=0.2):
        inputs = Input(shape=input_shape, name='input')
        
        lstm_out = Bidirectional(LSTM(64, return_sequences=True, 
                                     kernel_regularizer=l2(0.005)))(inputs)
        lstm_out = LayerNormalization()(lstm_out)
        lstm_out = Dropout(dropout)(lstm_out)
        
        trans_in = Dense(128)(inputs)
        trans_in = PositionalEncoding(max_len=input_shape[0], d_model=128)(trans_in)
        trans_out = TransformerBlock(128, 8, 512, dropout)(trans_in)
        
        lstm_pooled = GlobalAveragePooling1D()(lstm_out)
        trans_pooled = GlobalAveragePooling1D()(trans_out)
        
        combined = Concatenate()([lstm_pooled, trans_pooled])
        
        x = Dense(128, activation='gelu', kernel_regularizer=l2(0.01))(combined)
        x = Dropout(dropout)(x)
        x = Dense(64, activation='gelu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(dropout * 0.5)(x)
        
        outputs = Dense(num_classes, activation='softmax')(x)
        
        return Model(inputs=inputs, outputs=outputs, name='HybridTransformerLSTM')


class MultiScaleTransformer:
    @staticmethod
    def build(input_shape, num_classes=2, dropout=0.2):
        inputs = Input(shape=input_shape, name='input')
        seq_len = input_shape[0]
        
        short_term = inputs[:, -20:, :]
        short_proj = Dense(96)(short_term)
        short_pos = PositionalEncoding(max_len=20, d_model=96)(short_proj)
        short_trans = TransformerBlock(96, 6, 384, dropout)(short_pos)
        short_pooled = GlobalAveragePooling1D()(short_trans)
        
        medium_term = inputs[:, -40:, :]
        medium_proj = Dense(96)(medium_term)
        medium_pos = PositionalEncoding(max_len=40, d_model=96)(medium_proj)
        medium_trans = TransformerBlock(96, 6, 384, dropout)(medium_pos)
        medium_pooled = GlobalAveragePooling1D()(medium_trans)
        
        long_proj = Dense(96)(inputs)
        long_pos = PositionalEncoding(max_len=seq_len, d_model=96)(long_proj)
        long_trans = TransformerBlock(96, 6, 384, dropout)(long_pos)
        long_pooled = GlobalAveragePooling1D()(long_trans)
        
        combined = Concatenate()([short_pooled, medium_pooled, long_pooled])
        
        x = Dense(128, activation='gelu', kernel_regularizer=l2(0.01))(combined)
        x = LayerNormalization()(x)
        x = Dropout(dropout)(x)
        x = Dense(64, activation='gelu', kernel_regularizer=l2(0.01))(x)
        x = Dropout(dropout * 0.5)(x)
        
        outputs = Dense(num_classes, activation='softmax')(x)
        
        return Model(inputs=inputs, outputs=outputs, name='MultiScaleTransformer')


# ============================================================================
# UNIFIED TRAINER
# ============================================================================

class UnifiedForexTrainer:
    def __init__(self, architecture='hierarchical_lstm', use_focal_loss=False, 
                 use_adamw=False, use_generator=True):
        self.architecture = architecture
        self.use_focal_loss = use_focal_loss
        self.use_adamw = use_adamw
        self.use_generator = use_generator
        self.model = None
        self.history = None
        self.num_classes = 2
        
    def load_data(self):
        possible_paths = [
            config.FOREX_PROCESSED_DIR / "forex_v5_leak_free.npz",
            config.FOREX_PROCESSED_DIR / "forex_multi_timeframe_leak_free.npz",
            config.FOREX_PROCESSED_DIR / "forex_processed.npz",
        ]
        
        data_path = None
        for path in possible_paths:
            if path.exists():
                data_path = path
                break
        
        if data_path is None:
            print(f"❌ Data not found in: {config.FOREX_PROCESSED_DIR}")
            return None
        
        print(f"📂 Loading data from: {data_path.name}")
        data = np.load(data_path, allow_pickle=True)
        
        X_train, y_train = data["X_train"], data["y_train"]
        X_val, y_val = data["X_val"], data["y_val"]
        X_test, y_test = data["X_test"], data["y_test"]
        
        print(f"   ✓ Train: {X_train.shape}")
        print(f"   ✓ Val:   {X_val.shape}")
        print(f"   ✓ Test:  {X_test.shape}")
        
        print(f"\n📊 Class Distribution:")
        for split_name, y_data in [("Train", y_train), ("Val", y_val)]:
            unique, counts = np.unique(y_data, return_counts=True)
            for cls, count in zip(unique, counts):
                pct = count / len(y_data) * 100
                print(f"   {split_name:5s} class {cls}: {count:5d} ({pct:5.2f}%)")
        
        self.class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        self.class_weights_dict = dict(enumerate(self.class_weights))
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def build_model(self, input_shape):
        print(f"\n🏗️  Building {self.architecture}...")
        
        arch_map = {
            'hierarchical_lstm': lambda: HierarchicalLSTM.build(input_shape, self.num_classes, dropout=0.3),
            'bidirectional_attention': lambda: BidirectionalAttentionLSTM.build(input_shape, self.num_classes, dropout=0.3),
            'temporal_transformer': lambda: TemporalTransformer.build(input_shape, self.num_classes, 128, 8, 4, 512, 0.1),
            'hybrid_transformer_lstm': lambda: HybridTransformerLSTM.build(input_shape, self.num_classes, dropout=0.2),
            'multiscale_transformer': lambda: MultiScaleTransformer.build(input_shape, self.num_classes, dropout=0.2)
        }
        
        if self.architecture not in arch_map:
            raise ValueError(f"Unknown architecture: {self.architecture}")
        
        return arch_map[self.architecture]()
    
    def compile_model(self, model, steps_per_epoch, epochs):
        print("\n🔧 Compiling model...")
        
        is_transformer = 'transformer' in self.architecture.lower()
        
        if is_transformer:
            learning_rate = 0.0001
            print(f"   LR: {learning_rate} (transformer)")
        else:
            total_steps = steps_per_epoch * epochs
            warmup_steps = steps_per_epoch * 5
            learning_rate = WarmupCosineDecay(config.LEARNING_RATE, warmup_steps, total_steps)
            print(f"   LR: Warmup + Cosine Decay")
        
        if self.use_adamw:
            optimizer = AdamW(learning_rate=learning_rate, weight_decay=0.01, clipnorm=1.0)
            print(f"   Optimizer: AdamW")
        else:
            optimizer = Adam(learning_rate=learning_rate, clipnorm=1.0)
            print(f"   Optimizer: Adam")
        
        if self.use_focal_loss:
            loss = FocalLoss(gamma=2.0, alpha=0.25)
            print(f"   Loss: Focal Loss")
        else:
            loss = 'sparse_categorical_crossentropy'
            print(f"   Loss: Sparse Categorical Crossentropy")
        
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        return model
    
    def train(self, X_train, y_train, X_val, y_val, X_test, y_test):
        print("\n" + "="*70)
        print("🚀 UNIFIED TRAINING - v7.0")
        print("="*70)
        print(f"   Architecture: {self.architecture}")
        print(f"   Focal Loss: {self.use_focal_loss}")
        print(f"   AdamW: {self.use_adamw}")
        print(f"   Generator: {self.use_generator}")
        print(f"   Baseline to beat: 61.44%")
        print("="*70)
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        
        self.model = self.build_model(input_shape)
        print(f"   Total params: {self.model.count_params():,}")
        
        if self.use_generator:
            print(f"\n🎯 Creating generators...")
            train_gen = SmartBalancedGenerator(X_train, y_train, batch_size=config.BATCH_SIZE,
                                              target_balance=0.47, augment=True)
            steps_per_epoch = len(train_gen)
            train_data = train_gen
            val_data = (X_val, y_val)
        else:
            steps_per_epoch = len(X_train) // config.BATCH_SIZE
            train_data = (X_train, y_train)
            val_data = (X_val, y_val)
        
        self.model = self.compile_model(self.model, steps_per_epoch, config.EPOCHS)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = config.FOREX_MODELS_DIR
        model_dir.mkdir(exist_ok=True, parents=True)
        
        model_path = model_dir / f"unified_{self.architecture}_{timestamp}.keras"
        log_path = model_dir / f"unified_log_{timestamp}.json"
        
        callbacks = [
            UnifiedMonitoringCallback(validation_data=(X_val, y_val), 
                                     collapse_threshold=0.25, log_path=log_path),
            ModelCheckpoint(str(model_path), monitor='balanced_accuracy', 
                          save_best_only=True, mode='max', verbose=1),
            EarlyStopping(monitor='balanced_accuracy', patience=30, 
                        mode='max', restore_best_weights=True, verbose=1)
        ]
        
        print(f"\n🏋️  Training for up to {config.EPOCHS} epochs...")
        print(f"   Class weights: {self.class_weights_dict}")
        
        if self.use_generator:
            self.history = self.model.fit(train_data, validation_data=val_data,
                                         epochs=config.EPOCHS, callbacks=callbacks,
                                         class_weight=self.class_weights_dict, verbose=1)
        else:
            self.history = self.model.fit(X_train, y_train, validation_data=val_data,
                                         epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
                                         callbacks=callbacks, class_weight=self.class_weights_dict, 
                                         verbose=1)
        
        print("\n" + "="*70)
        print("🎯 FINAL TEST EVALUATION")
        print("="*70)
        
        self.evaluate(X_test, y_test, detailed=True)
        self.plot_results()
        
        print(f"\n✅ Training complete!")
        print(f"   Model saved: {model_path.name}")
        return True
    
    def evaluate(self, X_test, y_test, detailed=False):
        y_pred_prob = self.model.predict(X_test, verbose=0)
        y_pred_class = np.argmax(y_pred_prob, axis=1)
        
        if detailed:
            print("\n🔄 Running test-time augmentation (5 passes)...")
            tta_predictions = []
            for i in range(5):
                X_augmented = X_test + np.random.normal(0, 0.001, X_test.shape)
                pred = self.model.predict(X_augmented, verbose=0)
                tta_predictions.append(pred)
            
            y_pred_prob_tta = np.mean(tta_predictions, axis=0)
            y_pred_class_tta = np.argmax(y_pred_prob_tta, axis=1)
        
        accuracy = accuracy_score(y_test, y_pred_class)
        balanced_acc = balanced_accuracy_score(y_test, y_pred_class)
        
        try:
            roc_auc = roc_auc_score(y_test, y_pred_prob[:, 1])
        except:
            roc_auc = None
        
        print(f"\n📈 Overall Metrics (Standard):")
        print(f"   Accuracy:      {accuracy*100:.2f}%")
        print(f"   Balanced Acc:  {balanced_acc*100:.2f}%")
        if roc_auc:
            print(f"   ROC AUC:       {roc_auc:.4f}")
        
        if detailed:
            acc_tta = accuracy_score(y_test, y_pred_class_tta)
            bal_acc_tta = balanced_accuracy_score(y_test, y_pred_class_tta)
            print(f"\n📈 Overall Metrics (TTA):")
            print(f"   Accuracy:      {acc_tta*100:.2f}% ({(acc_tta-accuracy)*100:+.2f}%)")
            print(f"   Balanced Acc:  {bal_acc_tta*100:.2f}% ({(bal_acc_tta-balanced_acc)*100:+.2f}%)")
        
        cm = confusion_matrix(y_test, y_pred_class)
        
        print(f"\n📋 Per-Class Performance:")
        for cls, cls_name in enumerate(['Down', 'Up']):
            tp = cm[cls, cls]
            fn = cm[cls, 1-cls]
            fp = cm[1-cls, cls]
            
            total_actual = tp + fn
            total_predicted = tp + fp
            
            recall = tp / total_actual if total_actual > 0 else 0
            precision = tp / total_predicted if total_predicted > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            print(f"\n  {cls_name} Class:")
            print(f"     Recall:    {recall*100:5.2f}% ({tp}/{total_actual})")
            print(f"     Precision: {precision*100:5.2f}%")
            print(f"     F1-Score:  {f1*100:5.2f}%")
        
        print(f"\n📊 Confusion Matrix:")
        print(f"                    Predicted")
        print(f"                Down      Up")
        print(f"   Actual Down   {cm[0,0]:4d}    {cm[0,1]:4d}")
        print(f"          Up     {cm[1,0]:4d}    {cm[1,1]:4d}")
        
        baseline = 0.6144
        improvement = (balanced_acc - baseline) * 100
        
        print(f"\n{'='*70}")
        print("🎯 PERFORMANCE ASSESSMENT")
        print("="*70)
        
        min_recall = min([cm[0,0]/(cm[0,0]+cm[0,1]), cm[1,1]/(cm[1,0]+cm[1,1])])
        
        if min_recall < 0.30:
            print("❌ MODEL COLLAPSED")
        elif balanced_acc > baseline + 0.02:
            print(f"🎉 IMPROVEMENT OVER BASELINE!")
            print(f"   Baseline: {baseline*100:.2f}%")
            print(f"   Current:  {balanced_acc*100:.2f}%")
            print(f"   Gain:     +{improvement:.2f}%")
        elif balanced_acc >= baseline - 0.01:
            print(f"✅ ON PAR WITH BASELINE")
            print(f"   Baseline: {baseline*100:.2f}%")
            print(f"   Current:  {balanced_acc*100:.2f}%")
        else:
            print(f"📊 BELOW BASELINE")
            print(f"   Baseline: {baseline*100:.2f}%")
            print(f"   Current:  {balanced_acc*100:.2f}%")
            print(f"   Gap:      {improvement:.2f}%")
        
        print("="*70)
        return balanced_acc
    
    def plot_results(self):
        if not self.history or not self.history.history:
            print("⚠️  No training history for plotting")
            return
        
        required = ['loss', 'accuracy', 'balanced_accuracy', 'min_recall']
        if not all(m in self.history.history for m in required):
            print(f"⚠️  Missing metrics for plotting")
            return
        
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        epochs = range(1, len(self.history.history['loss']) + 1)
        
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(epochs, self.history.history['loss'], 'b-', label='Train', linewidth=2)
        if 'val_loss' in self.history.history:
            ax1.plot(epochs, self.history.history['val_loss'], 'r-', label='Val', linewidth=2)
        ax1.set_title('Loss', fontweight='bold', fontsize=12)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(epochs, self.history.history['accuracy'], 'b-', label='Train', linewidth=2)
        if 'val_accuracy' in self.history.history:
            ax2.plot(epochs, self.history.history['val_accuracy'], 'r-', label='Val', linewidth=2)
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
        ax2.set_title('Accuracy', fontweight='bold', fontsize=12)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(epochs, self.history.history['balanced_accuracy'], 'g-', linewidth=3)
        ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
        ax3.axhline(y=0.6144, color='purple', linestyle='--', alpha=0.7, label='Baseline')
        ax3.axhline(y=0.63, color='orange', linestyle='--', alpha=0.5, label='Target')
        ax3.set_title('⭐ Balanced Accuracy', fontweight='bold', fontsize=12)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Balanced Accuracy')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(epochs, self.history.history['min_recall'], 'r-', linewidth=2)
        ax4.axhline(y=0.25, color='red', linestyle='--', alpha=0.7, label='Collapse')
        ax4.fill_between(epochs, 0, 0.25, alpha=0.2, color='red')
        ax4.set_title('Min Recall', fontweight='bold', fontsize=12)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Min Recall')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        ax5 = fig.add_subplot(gs[1, 1])
        if 'recall_gap' in self.history.history:
            ax5.plot(epochs, self.history.history['recall_gap'], 'purple', linewidth=2)
        ax5.set_title('Recall Gap', fontweight='bold', fontsize=12)
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Gap')
        ax5.grid(True, alpha=0.3)
        
        ax6 = fig.add_subplot(gs[1, 2])
        if 'roc_auc' in self.history.history:
            ax6.plot(epochs, self.history.history['roc_auc'], 'brown', linewidth=2)
            ax6.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax6.set_title('ROC AUC', fontweight='bold', fontsize=12)
        ax6.set_xlabel('Epoch')
        ax6.set_ylabel('ROC AUC')
        ax6.grid(True, alpha=0.3)
        
        ax7 = fig.add_subplot(gs[2, 0])
        if 'max_recall' in self.history.history:
            ax7.plot(epochs, self.history.history['max_recall'], 'g-', linewidth=2)
        ax7.set_title('Max Recall', fontweight='bold', fontsize=12)
        ax7.set_xlabel('Epoch')
        ax7.set_ylabel('Max Recall')
        ax7.grid(True, alpha=0.3)
        
        ax8 = fig.add_subplot(gs[2, 1])
        if 'avg_confidence' in self.history.history:
            ax8.plot(epochs, self.history.history['avg_confidence'], 'brown', linewidth=2)
        ax8.set_title('Avg Confidence', fontweight='bold', fontsize=12)
        ax8.set_xlabel('Epoch')
        ax8.set_ylabel('Confidence')
        ax8.grid(True, alpha=0.3)
        
        ax9 = fig.add_subplot(gs[2, 2])
        ax9.axis('off')
        
        final_bal_acc = self.history.history['balanced_accuracy'][-1]
        final_min_recall = self.history.history['min_recall'][-1]
        baseline = 0.6144
        improvement = (final_bal_acc - baseline) * 100
        
        summary = f"""
TRAINING SUMMARY

Architecture: {self.architecture}
Total Epochs: {len(epochs)}

Final Metrics:
• Balanced Acc: {final_bal_acc*100:.2f}%
• Min Recall: {final_min_recall*100:.2f}%

vs Baseline (61.44%):
• {improvement:+.2f}%

Status:
"""
        
        if final_min_recall < 0.30:
            summary += "❌ COLLAPSED"
        elif final_bal_acc > baseline + 0.02:
            summary += "🎉 IMPROVED!"
        elif final_bal_acc >= baseline - 0.01:
            summary += "✅ ON PAR"
        else:
            summary += "📊 BELOW BASELINE"
        
        ax9.text(0.1, 0.5, summary, fontsize=10, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        fig.suptitle(f'Unified SOTA Forex Training v7.0 - {self.architecture}', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = config.FOREX_MODELS_DIR / f"unified_results_{self.architecture}_{timestamp}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n📊 Plot saved: {plot_path.name}")
    
    def run(self):
        data = self.load_data()
        if data is None:
            return False
        
        X_train, y_train, X_val, y_val, X_test, y_test = data
        return self.train(X_train, y_train, X_val, y_val, X_test, y_test)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*70)
    print("🏆 UNIFIED FOREX PREDICTOR - v7.0")
    print("="*70)
    print("\nAvailable Architectures:")
    print("  1. hierarchical_lstm        - Multi-scale LSTM (BASELINE: 61.44%)")
    print("  2. bidirectional_attention  - BiLSTM with attention")
    print("  3. temporal_transformer     - Pure transformer")
    print("  4. hybrid_transformer_lstm  - LSTM + Transformer hybrid")
    print("  5. multiscale_transformer   - Multi-scale transformer")
    print("\nFeatures:")
    print("  • Smart balanced generator with augmentation")
    print("  • Warmup + Cosine decay learning rate")
    print("  • Focal loss option (--focal)")
    print("  • AdamW optimizer option (--adamw)")
    print("  • Test-time augmentation")
    print("  • Comprehensive monitoring & visualization")
    print("="*70)
    
    import argparse
    parser = argparse.ArgumentParser(description='Unified forex training')
    parser.add_argument('--arch', type=str, default='hierarchical_lstm',
                       choices=['hierarchical_lstm', 'bidirectional_attention',
                               'temporal_transformer', 'hybrid_transformer_lstm',
                               'multiscale_transformer'],
                       help='Model architecture')
    parser.add_argument('--focal', action='store_true', help='Use focal loss')
    parser.add_argument('--adamw', action='store_true', help='Use AdamW optimizer')
    parser.add_argument('--no-generator', action='store_true', help='Disable generator')
    
    args = parser.parse_args()
    
    print(f"\n🎯 Configuration:")
    print(f"   Architecture:  {args.arch}")
    print(f"   Focal Loss:    {args.focal}")
    print(f"   AdamW:         {args.adamw}")
    print(f"   Generator:     {not args.no_generator}")
    print("="*70)
    
    trainer = UnifiedForexTrainer(
        architecture=args.arch,
        use_focal_loss=args.focal,
        use_adamw=args.adamw,
        use_generator=not args.no_generator
    )
    
    try:
        success = trainer.run()
        if success:
            print("\n✅ Training completed successfully!")
            return 0
        else:
            print("\n❌ Training failed - check data files")
            return 1
    except KeyboardInterrupt:
        print("\n\n⏹️  Training interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Training failed with error:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())