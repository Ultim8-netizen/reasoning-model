import numpy as np
import pandas as pd

# Load processed data
data = np.load('data/processed/forex/forex_multi_timeframe_enhanced.npz')
X = data['X']
y = data['y']

print(f"✓ Shape: X={X.shape}, y={y.shape}")
print(f"✓ Features per timestep: {X.shape[-1]}")
print(f"✓ Sequence length: {X.shape[1]}")

# Check for NaN/Inf
print(f"✓ NaN values: {np.isnan(X).sum()}")
print(f"✓ Inf values: {np.isinf(X).sum()}")

# Check feature variance
feature_std = X.reshape(-1, X.shape[-1]).std(axis=0)
low_variance = (feature_std < 0.01).sum()
print(f"⚠ Low-variance features: {low_variance}/{len(feature_std)}")

if low_variance > 10:
    print(f"❌ Too many low-variance features! Feature engineering may have failed.")
else:
    print(f"✅ Features look good!")