"""
Script to investigate label creation and potential biases
Run this to understand your 50/50 split and RF prediction asymmetry
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os

def investigate_labels(data_dir="data/processed/forex"):
    """Investigate label distribution and underlying return characteristics"""
    
    print("="*70)
    print("🔍 LABEL BALANCE INVESTIGATION")
    print("="*70)
    
    # Get current working directory
    current_dir = os.getcwd()
    print(f"Current directory: {current_dir}")
    
    # Load preprocessed data
    data_path = Path(data_dir)
    print(f"Looking for data in: {data_path.absolute()}")
    
    # Check what files exist
    print(f"\nFiles in {data_path}:")
    if data_path.exists():
        for file in data_path.iterdir():
            print(f"  {file.name}")
    else:
        print(f"  Directory does not exist!")
        return
    
    # Try to load the .npz file
    npz_file = data_path / "forex_multi_timeframe_leak_free.npz"
    
    print(f"\n📊 Loading data from {npz_file}...")
    try:
        # Load the .npz file
        data = np.load(npz_file)
        
        print(f"✅ NPZ file loaded successfully")
        print(f"   Keys in file: {list(data.keys())}")
        
        # Extract labels - they might have different key names
        # Common possibilities: 'y_train', 'y_val', 'y_test', 'labels_train', etc.
        y_train = None
        y_val = None
        y_test = None
        
        # Try different possible key names
        train_keys = ['y_train', 'labels_train', 'train_labels', 'train_y']
        val_keys = ['y_val', 'labels_val', 'val_labels', 'val_y', 'y_valid', 'labels_valid']
        test_keys = ['y_test', 'labels_test', 'test_labels', 'test_y']
        
        for key in train_keys:
            if key in data:
                y_train = data[key]
                print(f"   Found training labels: '{key}'")
                break
        
        for key in val_keys:
            if key in data:
                y_val = data[key]
                print(f"   Found validation labels: '{key}'")
                break
        
        for key in test_keys:
            if key in data:
                y_test = data[key]
                print(f"   Found test labels: '{key}'")
                break
        
        # If standard names don't work, show all keys and their shapes
        if y_train is None or y_val is None or y_test is None:
            print("\n❌ Could not find labels with standard names")
            print("Available keys and shapes:")
            for key in data.keys():
                print(f"   {key}: {data[key].shape}")
            
            # Try to guess which ones are labels based on shape
            print("\nTrying to identify labels based on 1D shape and data type...")
            potential_labels = []
            for key in data.keys():
                arr = data[key]
                if len(arr.shape) == 1 and arr.dtype in [np.int32, np.int64, np.float32, np.float64]:
                    unique_vals = np.unique(arr)
                    if len(unique_vals) <= 10:  # Likely categorical
                        potential_labels.append((key, arr, unique_vals))
                        print(f"   {key}: shape={arr.shape}, unique_values={unique_vals}")
            
            if len(potential_labels) >= 3:
                print(f"\nUsing first 3 potential label arrays:")
                y_train = potential_labels[0][1]
                y_val = potential_labels[1][1] 
                y_test = potential_labels[2][1]
                print(f"   Train: {potential_labels[0][0]}")
                print(f"   Val: {potential_labels[1][0]}")
                print(f"   Test: {potential_labels[2][0]}")
            else:
                print("❌ Could not identify label arrays automatically")
                return
        
        print(f"\nLabel array shapes:")
        print(f"   Train: {y_train.shape}")
        print(f"   Val: {y_val.shape}")
        print(f"   Test: {y_test.shape}")
        
    except FileNotFoundError:
        print("❌ Could not find the .npz file")
        print("   Expected location:", npz_file.absolute())
        return
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    # Analyze label distribution
    print("\n" + "="*70)
    print("📈 LABEL DISTRIBUTION ANALYSIS")
    print("="*70)
    
    for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        unique, counts = np.unique(y, return_counts=True)
        print(f"\n{name} Set:")
        for label, count in zip(unique, counts):
            pct = count / len(y) * 100
            print(f"  Class {label}: {count:,} ({pct:.2f}%)")
        
        # Check if EXACTLY 50/50 (suspicious) or approximately
        if len(unique) == 2:
            ratio = counts[0] / counts[1]
            if 0.999 < ratio < 1.001:
                print(f"  ⚠️  EXACTLY 50/50 split (ratio: {ratio:.6f})")
                print(f"      This is suspicious unless using median threshold")
            elif 0.98 < ratio < 1.02:
                print(f"  ✅ Approximately balanced (ratio: {ratio:.4f})")
            else:
                print(f"  ℹ️  Imbalanced (ratio: {ratio:.4f})")
    
    # Check for artificial patterns
    print("\n" + "="*70)
    print("🔍 CHECKING FOR ARTIFICIAL BALANCING")
    print("="*70)
    
    # Check if train/val/test have IDENTICAL ratios (red flag)
    def get_ratio(y):
        unique, counts = np.unique(y, return_counts=True)
        return counts[0] / len(y)
    
    train_ratio = get_ratio(y_train)
    val_ratio = get_ratio(y_val)
    test_ratio = get_ratio(y_test)
    
    print(f"\nClass 0 percentages:")
    print(f"  Train: {train_ratio:.4f}")
    print(f"  Val:   {val_ratio:.4f}")
    print(f"  Test:  {test_ratio:.4f}")
    
    # If all three are within 0.5%, it's suspicious
    if (abs(train_ratio - val_ratio) < 0.005 and 
        abs(val_ratio - test_ratio) < 0.005):
        print("\n⚠️  WARNING: All splits have IDENTICAL ratios!")
        print("   This suggests artificial balancing AFTER splitting")
        print("   OR threshold chosen to force 50/50")
    else:
        print("\n✅ Ratios vary naturally across splits")
    
    # Look for sequential patterns (another red flag)
    print("\n" + "="*70)
    print("🔍 CHECKING FOR SEQUENTIAL PATTERNS")
    print("="*70)
    
    # Check for alternating patterns in first 100 samples
    def check_alternating(y, window=100):
        y_sample = y[:min(window, len(y))]
        if len(y_sample) < 2:
            return 0
        alternations = np.sum(np.abs(np.diff(y_sample)))
        max_alternations = len(y_sample) - 1
        alternation_rate = alternations / max_alternations
        return alternation_rate
    
    for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        alt_rate = check_alternating(y)
        print(f"\n{name} alternation rate (first 100): {alt_rate:.2f}")
        if alt_rate > 0.7:
            print(f"  ⚠️  HIGH alternation rate - suspicious!")
            print(f"      Random data should be ~0.50")
        elif 0.45 < alt_rate < 0.55:
            print(f"  ✅ Natural alternation rate")
        else:
            print(f"  ℹ️  Low alternation - check for sequential bias")
    
    # Visualize distribution
    print("\n" + "="*70)
    print("📊 GENERATING VISUALIZATIONS")
    print("="*70)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Label distributions
    for idx, (name, y) in enumerate([("Train", y_train), ("Val", y_val), ("Test", y_test)]):
        ax = axes[0, idx]
        unique, counts = np.unique(y, return_counts=True)
        colors = ['red', 'green'] if len(unique) == 2 else plt.cm.Set3(np.linspace(0, 1, len(unique)))
        ax.bar(unique, counts, color=colors)
        ax.set_title(f'{name} Label Distribution')
        ax.set_xlabel('Class')
        ax.set_ylabel('Count')
        ax.set_xticks(unique)
    
    # Sequential patterns (first 500 samples)
    for idx, (name, y) in enumerate([("Train", y_train), ("Val", y_val), ("Test", y_test)]):
        ax = axes[1, idx]
        y_sample = y[:min(500, len(y))]
        ax.plot(y_sample, 'o-', markersize=2, alpha=0.5)
        ax.set_title(f'{name} Sequential Pattern (first 500)')
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Class')
        
        # Set appropriate y-limits based on actual data
        y_min, y_max = np.min(y), np.max(y)
        ax.set_ylim(y_min - 0.1, y_max + 0.1)
        
        # Add reference line at middle value
        mid_val = (y_min + y_max) / 2
        ax.axhline(y=mid_val, color='r', linestyle='--', alpha=0.3, label=f'{mid_val:.1f} line')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('label_investigation.png', dpi=150, bbox_inches='tight')
    print("✅ Saved: label_investigation.png")
    
    # Additional analysis: check actual values in labels
    print("\n" + "="*70)
    print("🔍 DETAILED LABEL ANALYSIS")
    print("="*70)
    
    all_y = np.concatenate([y_train, y_val, y_test])
    print(f"\nOverall label statistics:")
    print(f"  Total samples: {len(all_y):,}")
    print(f"  Unique values: {np.unique(all_y)}")
    print(f"  Min: {np.min(all_y):.4f}")
    print(f"  Max: {np.max(all_y):.4f}")
    print(f"  Mean: {np.mean(all_y):.4f}")
    print(f"  Std: {np.std(all_y):.4f}")
    
    # Final recommendations
    print("\n" + "="*70)
    print("💡 RECOMMENDATIONS")
    print("="*70)
    
    print("\nTo understand the 50/50 split, check your preprocessing code:")
    print("1. How is the target calculated?")
    print("   - future_return = price[t+horizon] - price[t]")
    print("   - OR log returns?")
    print("\n2. What threshold is used?")
    print("   - threshold = 0.0 (median split)")
    print("   - OR percentage threshold?")
    print("\n3. Is there any resampling?")
    print("   - RandomUnderSampler / RandomOverSampler")
    print("   - SMOTE or similar")
    print("\nIf using threshold=0.0 with symmetric returns:")
    print("  ✅ 50/50 split is EXPECTED and CORRECT")
    print("\nIf using artificial balancing:")
    print("  ⚠️  Consider removing it - let natural distribution emerge")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    investigate_labels()