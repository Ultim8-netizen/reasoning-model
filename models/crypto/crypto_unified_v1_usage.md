# Crypto Unified Model v1.0 - Production Guide

## Quick Stats

- **Accuracy**: 60.55%
- **Min Recall**: 46.37%
- **Teachers Used**: 5/5
- **Model Size**: 1.3MB
- **Calibration**: ECE = 0.0410

## Load Model

```python
import keras
import numpy as np

# Load once, cache globally
model = keras.models.load_model('crypto_unified_v1.keras', compile=False)
```

## Generate Signal (every 4 hours)

```python
def generate_crypto_signal(features):
    """
    Args:
        features: (1, 1, 56) - preprocessed v8.0 features
    
    Returns:
        dict with signal and confidence
    """
    probs = model.predict(features, verbose=0)[0]
    
    signal_map = {0: "STRONG DOWN", 1: "NEUTRAL", 2: "STRONG UP"}
    pred_class = np.argmax(probs)
    confidence = probs[pred_class]
    
    return {
        "signal": signal_map[pred_class],
        "confidence": float(confidence),
        "probabilities": {
            "down": float(probs[0]),
            "neutral": float(probs[1]),
            "up": float(probs[2])
        },
        "should_trade": confidence >= 0.60,
        "timestamp": datetime.now().isoformat()
    }
```

## Trading Thresholds

- **≥ 70%**: Very high confidence (large position)
- **60-70%**: High confidence (normal position)
- **50-60%**: Medium confidence (small position)
- **< 50%**: Low confidence (skip trade)

## Deployment Options

### Vercel Serverless

```javascript
// api/crypto-signal.js
export default async function handler(req, res) {
  const { spawn } = require('child_process');
  const python = spawn('python', ['predict.py', req.query.pair]);
  
  let output = '';
  python.stdout.on('data', (data) => output += data);
  python.on('close', () => res.json(JSON.parse(output)));
}
```

### GitHub Actions

```yaml
name: Crypto Signals
on:
  schedule:
    - cron: '0 */4 * * *'
jobs:
  generate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v2
      - run: pip install tensorflow numpy
      - run: python generate_signals.py
```

## Model Details

- Built from 5 teacher models
- Trained on 6 crypto pairs (BTC, ETH, SOL, ETC, ADA, DOGE)
- 4H prediction horizon
- v8.0 balanced features (50/50 bull/bear)
- Regime-aware architecture
- Production-calibrated probabilities
