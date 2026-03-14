# Reasoning Model - Offline AI Training System

An offline AI training subsystem that generates predictive intelligence for trading analysis.

## 🎯 Purpose

This system trains LSTM neural networks on historical cryptocurrency and forex data to predict future price movements. The trained models are then uploaded to your main Trading Intelligence System.

## 📋 Trading Pairs

**Cryptocurrency (6 pairs):**
- BTC/USDT, ETH/USDT, ETC/USDT, SOL/USDT, DOGE/USDT, AUD/USDT

**Forex (9 pairs):**
- GBPJPY, EURUSD, USDJPY, GBPUSD, AUDUSD, USDCAD, USDCHF, EURAUD, NZDUSD

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Navigate to project directory
cd C:\Users\USER\Documents\ReasoningModel

# Activate virtual environment
reasoner\Scripts\activate

# Verify installation (libraries already installed)
pip list
```

### 2. Configure API Keys

Edit the `.env` file and add your API keys:

```env
COINGECKO_API_KEY=your_key_here
ALPHA_VANTAGE_API_KEY=your_key_here
POLYGON_API_KEY=your_key_here
EODHD_API_KEY=your_key_here
```

Get free API keys from:
- CoinGecko: https://www.coingecko.com/en/api
- Alpha Vantage: https://www.alphavantage.co/support/#api-key
- Polygon: https://polygon.io/
- EODHD: https://eodhistoricaldata.com/

### 3. Run the Pipeline

Execute these scripts in order:

```bash
# Step 1: Fetch historical data (20-30 minutes)
python scripts/fetch_data.py

# Step 2: Preprocess data (5 minutes)
python scripts/preprocess_data.py

# Step 3: Train model (30-60 minutes depending on hardware)
python scripts/train_model.py

# Step 4: Evaluate model (2 minutes)
python scripts/evaluate_model.py
```

## 📁 Project Structure

```
ReasoningModel/
├── data/                    # Historical data CSVs
│   ├── raw_data_BTCUSDT.csv
│   ├── raw_data_EURUSD.csv
│   └── processed_data.npz
├── models/                  # Trained LSTM models
│   ├── lstm_model_20250127_143022.h5
│   ├── training_history_20250127_143022.png
│   └── evaluation_20250127_150045.png
├── scripts/                 # Core scripts
│   ├── __init__.py
│   ├── config.py           # Configuration settings
│   ├── fetch_data.py       # Data collection
│   ├── preprocess_data.py  # Data cleaning & feature engineering
│   ├── train_model.py      # LSTM training
│   └── evaluate_model.py   # Model evaluation
├── .env                     # API keys (create this)
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## ⚙️ Configuration

Edit `scripts/config.py` to customize:

- **DAYS_OF_HISTORY**: How many days of data to fetch (default: 365)
- **SEQUENCE_LENGTH**: Input sequence length for LSTM (default: 60)
- **EPOCHS**: Training iterations (default: 50)
- **LSTM_UNITS**: Neural network size (default: [100, 50, 25])
- **LEARNING_RATE**: Training speed (default: 0.001)

## 📊 Understanding the Output

### After Training

The system creates:
1. **Model file** (.h5): The trained neural network
2. **Training plot** (.png): Shows loss and accuracy over epochs
3. **Evaluation plot** (.png): Compares predictions vs actual prices
4. **Scatter plot** (.png): Shows prediction accuracy

### Key Metrics

- **R² Score**: How well the model explains variance (>0.7 is excellent)
- **RMSE**: Average prediction error in normalized units
- **Directional Accuracy**: % of correct up/down predictions (>60% is good)
- **MAPE**: Mean absolute percentage error

## 🔄 Workflow

```
┌─────────────────┐
│  Fetch Data     │ ← Multi-API with fallback
└────────┬────────┘
         │
┌────────▼────────┐
│  Preprocess     │ ← Clean, normalize, add features
└────────┬────────┘
         │
┌────────▼────────┐
│  Train Model    │ ← LSTM neural network
└────────┬────────┘
         │
┌────────▼────────┐
│  Evaluate       │ ← Test performance
└────────┬────────┘
         │
┌────────▼────────┐
│  Upload to      │ ← Deploy to main system
│  Main System    │
└─────────────────┘
```

## 🛠️ Troubleshooting

### "No module named 'X'"
```bash
pip install -r requirements.txt
```

### "No data files found"
- Ensure you ran `fetch_data.py` first
- Check that API keys are correct in `.env`
- Verify internet connection

### "Model performance is poor"
- Increase `DAYS_OF_HISTORY` for more training data
- Adjust `EPOCHS` to train longer
- Modify `LSTM_UNITS` for a larger network
- Check data quality in `data/` folder

### API rate limiting
- Free tier APIs have limits (usually 5-100 requests/day)
- Wait 24 hours or upgrade to paid tier
- System automatically switches to backup APIs

## 📈 Improving Model Performance

1. **More Data**: Increase `DAYS_OF_HISTORY` to 730 (2 years)
2. **More Features**: Add technical indicators in `preprocess_data.py`
3. **Hyperparameter Tuning**: Experiment with:
   - LSTM units: Try [150, 100, 50]
   - Learning rate: Try 0.0001 or 0.01
   - Batch size: Try 16 or 64
4. **Longer Training**: Increase `EPOCHS` to 100

## 🔐 Security

- Never commit `.env` file to GitHub
- Keep API keys private
- The `.gitignore` file protects sensitive data

## 💾 Deploying Models

Once satisfied with evaluation results:

1. Locate your model file: `models/lstm_model_YYYYMMDD_HHMMSS.h5`
2. Upload to your main Trading Intelligence System
3. Update main system to load and use the model
4. Monitor live performance vs backtesting results

## 📝 Notes

- This system runs **offline** and **manually**
- Training requires GPU for optimal speed (CPU works but slower)
- Models should be retrained monthly with fresh data
- Each training run creates versioned model files
- Keep multiple model versions for comparison

## 🆘 Support

If you encounter issues:
1. Check all dependencies are installed
2. Verify API keys are valid
3. Ensure virtual environment is activated
4. Review error messages in terminal
5. Check data files were created properly

---

**Last Updated**: January 2025  
**Python Version**: 3.9+  
**TensorFlow Version**: 2.20.0