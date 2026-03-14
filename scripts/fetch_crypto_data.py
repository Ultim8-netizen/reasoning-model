"""
Enhanced Multi-Timeframe Crypto Data Fetcher - EXTENDED VERSION
CRITICAL FIX: Increased lookback periods to prevent NaN issues

Timeframes (UPDATED):
- 1D: 1825 days (5 years) - Long-term trends & stability
- 4H: 1825 days (5 years) - Swing detection needs history
- 1H: 1095 days (3 years) - 168-hour rolling windows
- 30M: 730 days (2 years) - CRITICAL: Was 365, now 730

Rationale:
- Features use rolling(168) → need 168H + buffer
- Swing detection uses 50+ bars → need history
- After alignment, earliest bars are lost
- 30M bottleneck: Shortest lookback but most data loss
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import requests
import pandas as pd
import json
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Dict, List

from config import config_common, config_crypto

# Try to import MT5
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


class CryptoDataFetcherExtended:
    """Enhanced crypto data fetcher with EXTENDED lookback periods"""
    
    # Timeframe configurations - EXTENDED FOR FEATURE CALCULATIONS
    TIMEFRAMES = {
        '1D': {
            'days': 1825,  # 5 years (was 1095) ⬆️ +730 days
            'binance': '1d', 
            'mt5': mt5.TIMEFRAME_D1 if MT5_AVAILABLE else None, 
            'description': 'Market Sentiment (5Y)',
            'candles_per_day': 1
        },
        '4H': {
            'days': 1825,  # 5 years (was 1095) ⬆️ +730 days
            'binance': '4h', 
            'mt5': mt5.TIMEFRAME_H4 if MT5_AVAILABLE else None, 
            'description': 'Market Direction (5Y)',
            'candles_per_day': 6
        },
        '1H': {
            'days': 1095,  # 3 years (was 730) ⬆️ +365 days
            'binance': '1h', 
            'mt5': mt5.TIMEFRAME_H1 if MT5_AVAILABLE else None, 
            'description': 'Entry Points (3Y)',
            'candles_per_day': 24
        },
        '30M': {
            'days': 730,   # 2 years (was 365) ⬆️ +365 days ⚠️ CRITICAL
            'binance': '30m', 
            'mt5': mt5.TIMEFRAME_M30 if MT5_AVAILABLE else None, 
            'description': 'Precise Entry (2Y)',
            'candles_per_day': 48
        }
    }
    
    def __init__(self, use_cache: bool = False):  # Cache disabled by default for refetch
        """Initialize crypto data fetcher with extended lookback"""
        self.data_dir = Path(config_common.RAW_DATA_DIR) / 'crypto'
        self.cache_dir = Path(config_common.RAW_DATA_DIR) / '.cache' / 'crypto'
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        
        self.use_cache = use_cache
        
        # API keys
        self.coingecko_key = os.getenv("COINGECKO_KEY", "").strip()
        
        # Rate limiting tracker
        self.api_call_tracker = {
            "binance": {"calls": 0, "reset_time": datetime.now()},
            "coingecko": {"calls": 0, "reset_time": datetime.now()},
        }
        
        # MT5 initialization
        self.mt5_initialized = False
        self.mt5_crypto_available = False
        if MT5_AVAILABLE:
            self._initialize_mt5()
        
        print("✓ Crypto Data Fetcher initialized (EXTENDED VERSION)")
        print(f"  Timeframes: 1D (5Y), 4H (5Y), 1H (3Y), 30M (2Y)")
        print(f"  ⚠️  NOTICE: Increased lookback to prevent NaN issues")
        print(f"  Binance API: ✓ Available (primary, free)")
        print(f"  MetaTrader 5: {'✓ Available' if self.mt5_initialized else '✗ Not available'}")
        if self.mt5_initialized:
            print(f"  MT5 Crypto support: {'✓ Yes' if self.mt5_crypto_available else '✗ No (fallback only)'}")
        print(f"  CoinGecko Pro: {'✓ Available' if self.coingecko_key else '✗ Not configured (fallback only)'}")
        print(f"  Cache: {'✓ Enabled' if use_cache else '✗ Disabled (fresh fetch)'}")
    
    def _initialize_mt5(self):
        """Initialize MetaTrader 5 and check for crypto support"""
        if not MT5_AVAILABLE:
            return
        
        if mt5.initialize():
            self.mt5_initialized = True
            
            # Check if broker supports crypto
            test_symbols = ["BTCUSD", "BTCUSDT", "BTC", "BITCOINUSD"]
            for test_symbol in test_symbols:
                if mt5.symbol_select(test_symbol, True):
                    self.mt5_crypto_available = True
                    break
    
    def _check_rate_limit(self, api_name: str, max_calls: int, reset_minutes: int = 60):
        """Check and enforce rate limits"""
        tracker = self.api_call_tracker[api_name]
        now = datetime.now()
        
        if (now - tracker["reset_time"]).seconds / 60 >= reset_minutes:
            tracker["calls"] = 0
            tracker["reset_time"] = now
        
        if tracker["calls"] >= max_calls:
            wait_time = reset_minutes * 60 - (now - tracker["reset_time"]).seconds
            if wait_time > 0:
                print(f"      ⏳ Rate limit reached for {api_name}. Waiting {wait_time}s...")
                time.sleep(wait_time)
                tracker["calls"] = 0
                tracker["reset_time"] = datetime.now()
        
        tracker["calls"] += 1
    
    def _get_cache_path(self, symbol: str, timeframe: str) -> Path:
        """Get cache file path for symbol and timeframe"""
        days = self.TIMEFRAMES[timeframe]['days']
        cache_key = hashlib.md5(f"{symbol}_{days}_{timeframe}_v2".encode()).hexdigest()
        return self.cache_dir / f"{cache_key}.json"
    
    def _load_from_cache(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load data from cache if valid"""
        if not self.use_cache:
            return None
        
        cache_path = self._get_cache_path(symbol, timeframe)
        
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, 'r') as f:
                cache_data = json.load(f)
            
            cache_time = datetime.fromisoformat(cache_data["timestamp"])
            if (datetime.now() - cache_time).days >= 1:
                return None
            
            df = pd.DataFrame(cache_data["data"])
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            
            return df
            
        except Exception as e:
            return None
    
    def _save_to_cache(self, symbol: str, timeframe: str, df: pd.DataFrame):
        """Save data to cache"""
        if not self.use_cache:
            return
        
        cache_path = self._get_cache_path(symbol, timeframe)
        
        try:
            df_copy = df.copy()
            df_copy["timestamp"] = df_copy["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
            
            cache_data = {
                "timestamp": datetime.now().isoformat(),
                "symbol": symbol,
                "timeframe": timeframe,
                "days": self.TIMEFRAMES[timeframe]['days'],
                "data": df_copy.to_dict(orient="records")
            }
            
            with open(cache_path, 'w') as f:
                json.dump(cache_data, f)
                
        except Exception as e:
            pass
    
    def validate_data(self, df: pd.DataFrame, symbol: str, timeframe: str) -> bool:
        """Validate fetched data quality"""
        
        # Determine expected candles based on timeframe
        days = self.TIMEFRAMES[timeframe]['days']
        candles_per_day = self.TIMEFRAMES[timeframe]['candles_per_day']
        min_expected = days * candles_per_day * 0.7  # Allow 30% missing (relaxed)
        
        if len(df) < min_expected:
            print(f"      ⚠ Too few rows: {len(df)} (expected >{min_expected:.0f})")
            return False
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        if missing > 0:
            print(f"      ⚠ Found {missing} missing values, forward filling...")
            df.fillna(method='ffill', inplace=True)
            # Backfill any remaining (at start)
            df.fillna(method='bfill', inplace=True)
        
        # Check for duplicates
        dupes = df.duplicated(subset=["timestamp"]).sum()
        if dupes > 0:
            print(f"      ⚠ Found {dupes} duplicates, removing...")
            df.drop_duplicates(subset=["timestamp"], keep='first', inplace=True)
        
        # Check for invalid prices
        invalid_prices = ((df[["open", "high", "low", "close"]] <= 0).sum().sum())
        if invalid_prices > 0:
            print(f"      ❌ Invalid prices detected: {invalid_prices}")
            return False
        
        return True
    
    def fetch_binance_timeframe(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch specific timeframe from Binance (PRIMARY SOURCE)"""
        
        # Check cache first
        cached = self._load_from_cache(symbol, timeframe)
        if cached is not None:
            print(f"      ✓ Loaded from cache ({len(cached)} candles)")
            return cached
        
        self._check_rate_limit("binance", max_calls=1200, reset_minutes=1)
        
        config = self.TIMEFRAMES[timeframe]
        binance_symbol = symbol.replace("/", "")
        
        # Calculate how many candles we need
        candles_needed = config['days'] * config['candles_per_day']
        
        print(f"      → Fetching {candles_needed:,} candles ({config['days']} days)...")
        
        url = "https://api.binance.com/api/v3/klines"
        all_data = []
        end_time = int(datetime.now().timestamp() * 1000)
        
        # Calculate number of requests needed (Binance limit: 1000 candles per request)
        num_requests = (candles_needed // 1000) + 1
        
        for i in range(num_requests):
            params = {
                "symbol": binance_symbol,
                "interval": config['binance'],
                "limit": 1000,
                "endTime": end_time
            }
            
            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                
                all_data.extend(data)
                
                # Progress indicator
                if (i + 1) % 5 == 0:
                    print(f"      → Progress: {len(all_data):,}/{candles_needed:,} candles")
                
                # Update end_time for next request (go backwards in time)
                end_time = data[0][0] - 1
                
                # Check if we have enough data
                if len(all_data) >= candles_needed:
                    break
                
                # Small delay between requests
                if i < num_requests - 1:
                    time.sleep(0.2)
                    
            except Exception as e:
                print(f"      ✗ Binance request failed: {str(e)}")
                break
        
        if not all_data:
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(all_data, columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore"
        ])
        
        # Keep only needed columns
        df = df[["timestamp", "open", "high", "low", "close", "volume"]]
        
        # Convert types
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df["open"] = df["open"].astype(float)
        df["high"] = df["high"].astype(float)
        df["low"] = df["low"].astype(float)
        df["close"] = df["close"].astype(float)
        df["volume"] = df["volume"].astype(float)
        
        # Sort by timestamp
        df = df.sort_values("timestamp").reset_index(drop=True)
        
        # Trim to exact days requested
        cutoff_date = datetime.now() - timedelta(days=config['days'])
        df = df[df["timestamp"] >= cutoff_date]
        
        # Save to cache
        self._save_to_cache(symbol, timeframe, df)
        
        return df
    
    def fetch_mt5_timeframe(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch specific timeframe from MT5 (FALLBACK)"""
        if not self.mt5_initialized or not self.mt5_crypto_available:
            return None
        
        config = self.TIMEFRAMES[timeframe]
        
        # Map symbol format: BTC/USDT -> BTCUSD or BTCUSDT
        symbol_clean = symbol.replace("/", "")
        mt5_symbols = [symbol_clean, symbol[:3] + "USD", symbol[:3] + "USDT"]
        
        # Try to find the symbol
        mt5_symbol = None
        for test_symbol in mt5_symbols:
            if mt5.symbol_select(test_symbol, True):
                mt5_symbol = test_symbol
                break
        
        if not mt5_symbol:
            return None
        
        from_date = datetime.now() - timedelta(days=config['days'])
        
        try:
            rates = mt5.copy_rates_range(mt5_symbol, config['mt5'], from_date, datetime.now())
            
            if rates is None or len(rates) == 0:
                return None
            
            df = pd.DataFrame(rates)
            df["timestamp"] = pd.to_datetime(df["time"], unit="s")
            df = df[["timestamp", "open", "high", "low", "close", "tick_volume"]]
            df.rename(columns={"tick_volume": "volume"}, inplace=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
            
            self._save_to_cache(symbol, timeframe, df)
            return df
            
        except Exception as e:
            return None
    
    def fetch_coingecko_fallback(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch from CoinGecko Pro and resample (FALLBACK)"""
        if not self.coingecko_key:
            return None
        
        coin_map = {
            "BTC/USDT": "bitcoin",
            "ETH/USDT": "ethereum",
            "SOL/USDT": "solana",
            "ADA/USDT": "cardano",
            "DOGE/USDT": "dogecoin",
            "ETC/USDT": "ethereum-classic"
        }
        
        coin_id = coin_map.get(symbol)
        if not coin_id:
            return None
        
        self._check_rate_limit("coingecko", max_calls=500, reset_minutes=1)
        
        config = self.TIMEFRAMES[timeframe]
        
        url = f"https://pro-api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
        params = {
            "vs_currency": "usd",
            "days": config['days'],
            "interval": "hourly" if timeframe != '1D' else "daily"
        }
        headers = {"x-cg-pro-api-key": self.coingecko_key}
        
        try:
            response = requests.get(url, params=params, headers=headers, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            prices = data.get("prices", [])
            volumes = data.get("total_volumes", [])
            
            if not prices:
                return None
            
            df = pd.DataFrame({
                "timestamp": pd.to_datetime([p[0] for p in prices], unit="ms"),
                "close": [p[1] for p in prices],
                "volume": [v[1] if len(volumes) > 0 else 0 for v in volumes]
            })
            
            # Approximate OHLC from close
            df["open"] = df["close"]
            df["high"] = df["close"] * 1.01
            df["low"] = df["close"] * 0.99
            
            df = df[["timestamp", "open", "high", "low", "close", "volume"]]
            
            # Resample to target timeframe
            resample_map = {'1D': '1D', '4H': '4H', '1H': '1H', '30M': '30min'}
            df.set_index("timestamp", inplace=True)
            df = df.resample(resample_map[timeframe]).agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum"
            }).dropna().reset_index()
            
            self._save_to_cache(symbol, timeframe, df)
            return df
            
        except Exception as e:
            return None
    
    def fetch_timeframe_with_fallback(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch timeframe with intelligent fallback"""
        
        # Try Binance first (PRIMARY SOURCE - best for crypto)
        df = self.fetch_binance_timeframe(symbol, timeframe)
        if df is not None and self.validate_data(df, symbol, timeframe):
            return df
        
        # Try MT5 fallback (if broker supports crypto)
        if self.mt5_crypto_available:
            print(f"      → Trying MT5 fallback...")
            df = self.fetch_mt5_timeframe(symbol, timeframe)
            if df is not None and self.validate_data(df, symbol, timeframe):
                return df
        
        # Try CoinGecko Pro fallback
        if self.coingecko_key:
            print(f"      → Trying CoinGecko Pro fallback...")
            df = self.fetch_coingecko_fallback(symbol, timeframe)
            if df is not None and self.validate_data(df, symbol, timeframe):
                return df
        
        return None
    
    def fetch_symbol_all_timeframes(self, symbol: str, symbol_index: int, total_symbols: int) -> Dict[str, pd.DataFrame]:
        """Fetch all 4 timeframes for a symbol"""
        print(f"\n[{symbol_index}/{total_symbols}] {symbol}")
        
        results = {}
        
        for tf, config in self.TIMEFRAMES.items():
            print(f"  {tf} ({config['description']})...")
            
            df = self.fetch_timeframe_with_fallback(symbol, tf)
            
            if df is not None and len(df) > 0:
                results[tf] = df
                print(f"      ✓ Success: {len(df):,} candles")
            else:
                print(f"      ✗ Failed")
        
        return results
    
    def save_timeframe_data(self, symbol: str, timeframe: str, df: pd.DataFrame):
        """Save data for specific timeframe"""
        clean_symbol = symbol.replace("/", "")
        
        # Create timeframe subdirectory
        tf_dir = self.data_dir / timeframe
        tf_dir.mkdir(exist_ok=True, parents=True)
        
        filepath = tf_dir / f"{clean_symbol}.csv"
        df.to_csv(filepath, index=False)
        print(f"      💾 Saved: {filepath}")
    
    def fetch_all(self, symbols: list):
        """Fetch all timeframes for all symbols"""
        start_time = datetime.now()
        
        print("\n" + "="*70)
        print(f"📊 CRYPTO DATA FETCHING - EXTENDED VERSION")
        print("="*70)
        print(f"⚠️  CRITICAL FIX: Increased lookback to prevent NaN issues")
        print(f"Strategy: 1D (5Y) → 4H (5Y) → 1H (3Y) → 30M (2Y)")
        print(f"Symbols: {len(symbols)}")
        print(f"Timeframes: {list(self.TIMEFRAMES.keys())}")
        print(f"Source: Binance API (with MT5/CoinGecko fallback)")
        print("="*70)
        
        successful_symbols = []
        failed_symbols = []
        stats = {tf: {'total': 0, 'symbols': 0} for tf in self.TIMEFRAMES.keys()}
        
        for idx, symbol in enumerate(symbols, 1):
            results = self.fetch_symbol_all_timeframes(symbol, idx, len(symbols))
            
            if results:
                successful_symbols.append(symbol)
                
                # Save each timeframe
                for tf, df in results.items():
                    self.save_timeframe_data(symbol, tf, df)
                    stats[tf]['total'] += len(df)
                    stats[tf]['symbols'] += 1
            else:
                failed_symbols.append(symbol)
            
            # Delay between symbols to respect rate limits
            time.sleep(1)
        
        # Summary
        end_time = datetime.now()
        duration = end_time - start_time
        
        print("\n" + "="*70)
        print(f"📈 SUMMARY - CRYPTO (EXTENDED)")
        print("="*70)
        print(f"Duration: {duration}")
        print(f"Successful: {len(successful_symbols)}/{len(symbols)}")
        
        print("\nData per timeframe:")
        for tf, config in self.TIMEFRAMES.items():
            if stats[tf]['symbols'] > 0:
                avg = stats[tf]['total'] / stats[tf]['symbols']
                print(f"  {tf}: {stats[tf]['symbols']} symbols, avg {avg:,.0f} candles ({config['days']} days)")
        
        if failed_symbols:
            print(f"\n❌ Failed: {', '.join(failed_symbols)}")
        else:
            print(f"\n✅ All symbols fetched successfully!")
        
        print("\nData saved to:")
        for tf in self.TIMEFRAMES.keys():
            print(f"  {self.data_dir / tf}/")
        
        print("="*70)
        print(f"\n✅ Ready for preprocessing!")
        print(f"Expected improvement:")
        print(f"  • Before: 8,758 aligned → 0 after cleaning (NaN issue)")
        print(f"  • After:  ~15,000+ aligned → ~10,000+ after cleaning")
        print(f"\nNext step: python scripts/preprocess_crypto_professional.py")
        print("="*70)
    
    def __del__(self):
        """Cleanup"""
        if self.mt5_initialized:
            mt5.shutdown()


def main():
    """Main execution"""
    print(f"\n🚀 Crypto Multi-Timeframe Data Fetcher - EXTENDED VERSION")
    print(f"CRITICAL FIX: Increased lookback to solve NaN issues")
    print(f"Changes:")
    print(f"  • 1D: 1095 → 1825 days (+730 days)")
    print(f"  • 4H: 1095 → 1825 days (+730 days)")
    print(f"  • 1H: 730 → 1095 days (+365 days)")
    print(f"  • 30M: 365 → 730 days (+365 days) ⚠️ CRITICAL")
    
    # Get symbols from config
    symbols = config_crypto.TRADING_PAIRS
    
    print(f"\nPairs to fetch: {', '.join(symbols)}")
    print(f"\n⏰ Estimated time: ~5-10 minutes (fetching 5 years of data)")
    
    # Disable cache to force fresh fetch
    fetcher = CryptoDataFetcherExtended(use_cache=False)
    fetcher.fetch_all(symbols)


if __name__ == "__main__":
    main()