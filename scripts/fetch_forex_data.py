"""
Enhanced Multi-Timeframe Forex Data Fetcher
Combines best features: Multi-timeframe + Caching + Validation + API Fallback

Timeframes:
- 1D: 1095 days (3 years) - Market sentiment & major trends
- 4H: 1095 days (3 years) - Market direction
- 1H: 730 days (2 years) - Entry points
- 30M: 365 days (1 year) - Precise entries

Features:
- MT5 as primary source (unlimited, free)
- Multi-API fallback (Polygon, Alpha Vantage)
- Smart caching system
- Data quality validation
- Rate limiting protection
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

from config import config_common, config_forex

# Try to import MT5
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("❌ MetaTrader5 not installed. Run: pip install MetaTrader5")
    sys.exit(1)


class ForexDataFetcher:
    """Enhanced forex data fetcher with multi-timeframe support"""
    
    # Timeframe configurations
    TIMEFRAMES = {
        '1D': {'days': 1095, 'mt5': mt5.TIMEFRAME_D1, 'description': 'Market Sentiment'},
        '4H': {'days': 1095, 'mt5': mt5.TIMEFRAME_H4, 'description': 'Market Direction'},
        '1H': {'days': 730, 'mt5': mt5.TIMEFRAME_H1, 'description': 'Entry Points'},
        '30M': {'days': 365, 'mt5': mt5.TIMEFRAME_M30, 'description': 'Precise Entry'}
    }
    
    def __init__(self, use_cache: bool = True):
        """Initialize forex data fetcher"""
        self.data_dir = Path(config_common.RAW_DATA_DIR) / 'forex'
        self.cache_dir = Path(config_common.RAW_DATA_DIR) / '.cache' / 'forex'
        self.cache_dir.mkdir(exist_ok=True, parents=True)
        
        self.use_cache = use_cache
        
        # API keys with rotation
        self.alpha_vantage_keys = self._load_api_keys("ALPHAVANTAGE")
        self.polygon_keys = self._load_api_keys("POLYGON")
        
        self.current_av_key_index = 0
        self.current_polygon_key_index = 0
        
        # Rate limiting trackers
        self.api_call_tracker = {
            "alpha_vantage": {"calls": 0, "reset_time": datetime.now()},
            "polygon": {"calls": 0, "reset_time": datetime.now()},
        }
        
        self.mt5_initialized = False
        self._initialize_mt5()
        
        if not self.mt5_initialized:
            print("❌ Failed to initialize MT5. Please ensure MT5 terminal is installed and running.")
            sys.exit(1)
        
        print("✓ Forex Data Fetcher initialized")
        print(f"  Timeframes: 1D, 4H, 1H, 30M")
        print(f"  Source: MetaTrader 5 (primary)")
        print(f"  Cache: {'✓ Enabled' if use_cache else '✗ Disabled'}")
        print(f"  Alpha Vantage keys: {len(self.alpha_vantage_keys)} (fallback)")
        print(f"  Polygon keys: {len(self.polygon_keys)} (fallback)")
    
    def _initialize_mt5(self):
        """Initialize MT5 connection"""
        if not MT5_AVAILABLE:
            return
        
        if mt5.initialize():
            self.mt5_initialized = True
            terminal_info = mt5.terminal_info()
            print(f"  ✓ MT5 connected: {mt5.version()}")
            if terminal_info:
                print(f"  ✓ Terminal: {terminal_info.name}")
        else:
            print(f"  ✗ MT5 initialization failed")
    
    def _load_api_keys(self, prefix: str) -> List[str]:
        """Load multiple API keys from environment"""
        keys = []
        
        # Check for single key
        single_key = os.getenv(f"{prefix}_API_KEY", "")
        if single_key:
            keys.append(single_key)
        
        # Check for multiple keys (KEY_1, KEY_2, etc.)
        i = 1
        while True:
            key = os.getenv(f"{prefix}_API_KEY_{i}", "")
            if not key:
                break
            keys.append(key)
            i += 1
        
        return [k for k in keys if k]
    
    def _get_next_av_key(self) -> Optional[str]:
        """Rotate Alpha Vantage API keys"""
        if not self.alpha_vantage_keys:
            return None
        key = self.alpha_vantage_keys[self.current_av_key_index]
        self.current_av_key_index = (self.current_av_key_index + 1) % len(self.alpha_vantage_keys)
        return key
    
    def _get_next_polygon_key(self) -> Optional[str]:
        """Rotate Polygon API keys"""
        if not self.polygon_keys:
            return None
        key = self.polygon_keys[self.current_polygon_key_index]
        self.current_polygon_key_index = (self.current_polygon_key_index + 1) % len(self.polygon_keys)
        return key
    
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
        cache_key = hashlib.md5(f"{symbol}_{days}_{timeframe}".encode()).hexdigest()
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
        candles_per_day = {'1D': 1, '4H': 6, '1H': 24, '30M': 48}[timeframe]
        min_expected = days * candles_per_day * 0.7  # Allow 30% missing (weekends, holidays)
        
        if len(df) < min_expected:
            print(f"      ⚠ Too few rows: {len(df)} (expected >{min_expected:.0f})")
            return False
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        if missing > 0:
            df.fillna(method='ffill', inplace=True)
        
        # Check for duplicates
        dupes = df.duplicated(subset=["timestamp"]).sum()
        if dupes > 0:
            df.drop_duplicates(subset=["timestamp"], inplace=True)
        
        # Check for invalid prices
        invalid_prices = ((df[["open", "high", "low", "close"]] <= 0).sum().sum())
        if invalid_prices > 0:
            print(f"      ❌ Invalid prices detected: {invalid_prices}")
            return False
        
        return True
    
    def fetch_mt5_timeframe(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch specific timeframe from MT5"""
        if not self.mt5_initialized:
            return None
        
        # Check cache first
        cached = self._load_from_cache(symbol, timeframe)
        if cached is not None:
            print(f"      ✓ Loaded from cache ({len(cached)} candles)")
            return cached
        
        config = self.TIMEFRAMES[timeframe]
        clean_symbol = symbol.replace("/", "")
        from_date = datetime.now() - timedelta(days=config['days'])
        
        try:
            # Try to select symbol
            if not mt5.symbol_select(clean_symbol, True):
                print(f"      ✗ Symbol {clean_symbol} not available")
                return None
            
            # Fetch rates
            rates = mt5.copy_rates_range(clean_symbol, config['mt5'], from_date, datetime.now())
            
            if rates is None or len(rates) == 0:
                return None
            
            # Convert to DataFrame
            df = pd.DataFrame(rates)
            df["timestamp"] = pd.to_datetime(df["time"], unit="s")
            df = df[["timestamp", "open", "high", "low", "close", "tick_volume"]]
            df.rename(columns={"tick_volume": "volume"}, inplace=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
            
            # Save to cache
            self._save_to_cache(symbol, timeframe, df)
            
            return df
            
        except Exception as e:
            print(f"      ✗ MT5 error: {e}")
            return None
    
    def fetch_polygon_fallback(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch from Polygon API as fallback"""
        api_key = self._get_next_polygon_key()
        if not api_key:
            return None
        
        self._check_rate_limit("polygon", max_calls=5, reset_minutes=1)
        
        config = self.TIMEFRAMES[timeframe]
        ticker = f"C:{symbol.replace('/', '')}"
        from_date = (datetime.now() - timedelta(days=config['days'])).strftime("%Y-%m-%d")
        to_date = datetime.now().strftime("%Y-%m-%d")
        
        # Map timeframe to Polygon format
        multiplier, timespan = {
            '1D': (1, 'day'),
            '4H': (4, 'hour'),
            '1H': (1, 'hour'),
            '30M': (30, 'minute')
        }[timeframe]
        
        url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{from_date}/{to_date}"
        params = {"apiKey": api_key, "limit": 50000}
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if data.get("resultsCount", 0) == 0:
                return None
            
            results = data.get("results", [])
            
            df = pd.DataFrame({
                "timestamp": pd.to_datetime([r["t"] for r in results], unit="ms"),
                "open": [r["o"] for r in results],
                "high": [r["h"] for r in results],
                "low": [r["l"] for r in results],
                "close": [r["c"] for r in results],
                "volume": [r.get("v", 0) for r in results]
            })
            
            self._save_to_cache(symbol, timeframe, df)
            return df
            
        except Exception as e:
            return None
    
    def fetch_alpha_vantage_fallback(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Fetch from Alpha Vantage and resample as fallback"""
        api_key = self._get_next_av_key()
        if not api_key or timeframe not in ['4H', '1H']:  # AV only supports hourly
            return None
        
        self._check_rate_limit("alpha_vantage", max_calls=25, reset_minutes=1440)
        
        from_currency = symbol[:3]
        to_currency = symbol[3:]
        
        url = "https://www.alphavantage.co/query"
        params = {
            "function": "FX_INTRADAY",
            "from_symbol": from_currency,
            "to_symbol": to_currency,
            "interval": "60min",
            "apikey": api_key,
            "outputsize": "full"
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            if "Time Series FX (60min)" not in data:
                return None
            
            time_series = data["Time Series FX (60min)"]
            
            records = []
            for timestamp_str, values in time_series.items():
                records.append({
                    "timestamp": pd.to_datetime(timestamp_str),
                    "open": float(values["1. open"]),
                    "high": float(values["2. high"]),
                    "low": float(values["3. low"]),
                    "close": float(values["4. close"]),
                    "volume": 0
                })
            
            df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
            
            # Resample if needed
            if timeframe == '4H':
                df.set_index("timestamp", inplace=True)
                df = df.resample("4H").agg({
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
        
        # Try MT5 first
        df = self.fetch_mt5_timeframe(symbol, timeframe)
        if df is not None and self.validate_data(df, symbol, timeframe):
            return df
        
        # Try Polygon fallback
        if self.polygon_keys:
            print(f"      → Trying Polygon fallback...")
            df = self.fetch_polygon_fallback(symbol, timeframe)
            if df is not None and self.validate_data(df, symbol, timeframe):
                return df
        
        # Try Alpha Vantage fallback (limited timeframes)
        if self.alpha_vantage_keys and timeframe in ['4H', '1H']:
            print(f"      → Trying Alpha Vantage fallback...")
            df = self.fetch_alpha_vantage_fallback(symbol, timeframe)
            if df is not None and self.validate_data(df, symbol, timeframe):
                return df
        
        return None
    
    def fetch_symbol_all_timeframes(self, symbol: str, symbol_index: int, total_symbols: int) -> Dict[str, pd.DataFrame]:
        """Fetch all 4 timeframes for a symbol"""
        print(f"\n[{symbol_index}/{total_symbols}] {symbol}")
        
        results = {}
        
        for tf, config in self.TIMEFRAMES.items():
            print(f"  {tf} ({config['description']})...", end=" ")
            
            df = self.fetch_timeframe_with_fallback(symbol, tf)
            
            if df is not None and len(df) > 0:
                results[tf] = df
                print(f"✓ {len(df)} candles")
            else:
                print(f"✗ Failed")
        
        return results
    
    def save_timeframe_data(self, symbol: str, timeframe: str, df: pd.DataFrame):
        """Save data for specific timeframe"""
        clean_symbol = symbol.replace("/", "")
        
        # Create timeframe subdirectory
        tf_dir = self.data_dir / timeframe
        tf_dir.mkdir(exist_ok=True, parents=True)
        
        filepath = tf_dir / f"{clean_symbol}.csv"
        df.to_csv(filepath, index=False)
    
    def fetch_all(self, symbols: list):
        """Fetch all timeframes for all symbols"""
        start_time = datetime.now()
        
        print("\n" + "="*70)
        print(f"📊 FOREX DATA FETCHING - MULTI-TIMEFRAME (ENHANCED)")
        print("="*70)
        print(f"Strategy: 1D (Sentiment) → 4H (Direction) → 1H (Entry) → 30M (Precise)")
        print(f"Symbols: {len(symbols)}")
        print(f"Timeframes: {list(self.TIMEFRAMES.keys())}")
        print(f"Source: MetaTrader 5 (with API fallback)")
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
            
            # Small delay between symbols
            time.sleep(1)
        
        # Summary
        end_time = datetime.now()
        duration = end_time - start_time
        
        print("\n" + "="*70)
        print(f"📈 SUMMARY - FOREX")
        print("="*70)
        print(f"Duration: {duration}")
        print(f"Successful: {len(successful_symbols)}/{len(symbols)}")
        
        print("\nData per timeframe:")
        for tf, config in self.TIMEFRAMES.items():
            if stats[tf]['symbols'] > 0:
                avg = stats[tf]['total'] / stats[tf]['symbols']
                print(f"  {tf}: {stats[tf]['symbols']} symbols, avg {avg:.0f} candles")
        
        if failed_symbols:
            print(f"\n❌ Failed: {', '.join(failed_symbols)}")
        else:
            print(f"\n✅ All symbols fetched successfully!")
        
        print("\nData saved to:")
        for tf in self.TIMEFRAMES.keys():
            print(f"  {self.data_dir / tf}/")
        
        print("="*70)
        print(f"\n✅ Ready for preprocessing!")
        print(f"Next step: python scripts/preprocess_forex.py")
        print()
    
    def __del__(self):
        """Cleanup MT5 connection"""
        if self.mt5_initialized:
            mt5.shutdown()


def main():
    """Main execution"""
    print(f"\n🚀 Enhanced Forex Multi-Timeframe Data Fetcher")
    print(f"Features: Multi-timeframe + Caching + Validation + API Fallback")
    
    # Get symbols from config
    symbols = config_forex.TRADING_PAIRS
    
    print(f"Pairs to fetch: {', '.join(symbols)}")
    
    fetcher = ForexDataFetcher(use_cache=True)
    fetcher.fetch_all(symbols)


if __name__ == "__main__":
    main()