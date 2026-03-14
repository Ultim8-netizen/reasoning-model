"""
Enhanced Trading Metrics
Economic and statistical performance measures
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

class TradingMetrics:
    """
    Comprehensive trading performance metrics
    Focuses on economic value, not just statistical accuracy
    """
    
    def __init__(self, commission=0.001, slippage=0.0005):
        """
        Args:
            commission: Trading commission (0.1% default)
            slippage: Expected slippage (0.05% default)
        """
        self.commission = commission
        self.slippage = slippage
        self.total_cost = commission + slippage
    
    # ============================================================
    # Classification Metrics
    # ============================================================
    
    def calculate_classification_metrics(self, y_true, y_pred, y_pred_proba=None):
        """
        Calculate all classification metrics
        
        Returns:
            dict with all metrics
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        
        # Handle multi-class
        num_classes = len(np.unique(y_true))
        avg_method = 'weighted' if num_classes > 2 else 'binary'
        
        metrics['precision'] = precision_score(y_true, y_pred, average=avg_method, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=avg_method, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, average=avg_method, zero_division=0)
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        # Per-class metrics
        metrics['classification_report'] = classification_report(
            y_true, y_pred, zero_division=0, output_dict=True
        )
        
        return metrics
    
    # ============================================================
    # Economic Metrics
    # ============================================================
    
    def calculate_returns(self, y_true_returns, y_pred_signals):
        """
        Calculate returns from predictions
        
        Args:
            y_true_returns: Actual returns
            y_pred_signals: Predicted signals (0=short/neutral, 1=long, 2=strong long for tristate)
        
        Returns:
            strategy_returns, buy_hold_returns
        """
        # Convert signals to positions
        if len(np.unique(y_pred_signals)) == 2:
            # Binary: 0=short, 1=long
            positions = (y_pred_signals * 2) - 1  # Convert to [-1, 1]
        else:
            # Tristate: 0=short, 1=neutral, 2=long
            positions = y_pred_signals - 1  # Convert to [-1, 0, 1]
        
        # Calculate strategy returns (with costs)
        raw_returns = positions * y_true_returns
        
        # Apply transaction costs on position changes
        position_changes = np.abs(np.diff(positions, prepend=0))
        costs = position_changes * self.total_cost
        
        strategy_returns = raw_returns - costs
        
        # Buy and hold benchmark
        buy_hold_returns = y_true_returns
        
        return strategy_returns, buy_hold_returns
    
    def sharpe_ratio(self, returns, periods_per_year=252):
        """
        Calculate annualized Sharpe ratio
        
        Args:
            returns: Array of returns
            periods_per_year: 252 for daily, 52 for weekly, 12 for monthly
        """
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns, ddof=1)
        
        if std_return == 0:
            return 0.0
        
        sharpe = (mean_return / std_return) * np.sqrt(periods_per_year)
        return sharpe
    
    def sortino_ratio(self, returns, periods_per_year=252):
        """
        Sortino ratio (only penalizes downside volatility)
        """
        if len(returns) < 2:
            return 0.0
        
        mean_return = np.mean(returns)
        downside_returns = returns[returns < 0]
        
        if len(downside_returns) == 0:
            return np.inf
        
        downside_std = np.std(downside_returns, ddof=1)
        
        if downside_std == 0:
            return 0.0
        
        sortino = (mean_return / downside_std) * np.sqrt(periods_per_year)
        return sortino
    
    def max_drawdown(self, returns):
        """
        Calculate maximum drawdown
        
        Returns:
            max_dd: Maximum drawdown (negative value)
            max_dd_duration: Duration in periods
        """
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        
        max_dd = np.min(drawdown)
        
        # Calculate duration
        if max_dd < 0:
            dd_end = np.argmin(drawdown)
            dd_start = np.argmax(cumulative[:dd_end])
            max_dd_duration = dd_end - dd_start
        else:
            max_dd_duration = 0
        
        return max_dd, max_dd_duration
    
    def calmar_ratio(self, returns, periods_per_year=252):
        """
        Calmar ratio: Annual return / Max drawdown
        """
        annual_return = np.mean(returns) * periods_per_year
        max_dd, _ = self.max_drawdown(returns)
        
        if max_dd == 0:
            return 0.0
        
        return annual_return / abs(max_dd)
    
    def profit_factor(self, returns):
        """
        Profit factor: Total wins / Total losses
        """
        wins = returns[returns > 0].sum()
        losses = abs(returns[returns < 0].sum())
        
        if losses == 0:
            return np.inf if wins > 0 else 0.0
        
        return wins / losses
    
    def win_rate(self, returns):
        """
        Percentage of winning trades
        """
        if len(returns) == 0:
            return 0.0
        
        return np.sum(returns > 0) / len(returns)
    
    def average_win_loss_ratio(self, returns):
        """
        Average win / Average loss
        """
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        
        if len(wins) == 0 or len(losses) == 0:
            return 0.0
        
        avg_win = np.mean(wins)
        avg_loss = abs(np.mean(losses))
        
        return avg_win / avg_loss if avg_loss > 0 else 0.0
    
    def expectancy(self, returns):
        """
        Expected value per trade
        """
        win_rate = self.win_rate(returns)
        win_loss_ratio = self.average_win_loss_ratio(returns)
        
        return (win_rate * win_loss_ratio) - (1 - win_rate)
    
    # ============================================================
    # Comprehensive Report
    # ============================================================
    
    def generate_report(self, y_true, y_pred, y_true_returns=None, y_pred_proba=None):
        """
        Generate comprehensive performance report
        
        Args:
            y_true: True labels (for classification)
            y_pred: Predicted labels
            y_true_returns: Actual returns (optional, for economic metrics)
            y_pred_proba: Prediction probabilities (optional)
        
        Returns:
            dict with all metrics and formatted report string
        """
        report = {}
        
        # Classification metrics
        report['classification'] = self.calculate_classification_metrics(
            y_true, y_pred, y_pred_proba
        )
        
        # Economic metrics (if returns provided)
        if y_true_returns is not None:
            strategy_returns, bh_returns = self.calculate_returns(y_true_returns, y_pred)
            
            report['economic'] = {
                'sharpe_ratio': self.sharpe_ratio(strategy_returns),
                'sortino_ratio': self.sortino_ratio(strategy_returns),
                'max_drawdown': self.max_drawdown(strategy_returns)[0],
                'calmar_ratio': self.calmar_ratio(strategy_returns),
                'profit_factor': self.profit_factor(strategy_returns),
                'win_rate': self.win_rate(strategy_returns),
                'avg_win_loss_ratio': self.average_win_loss_ratio(strategy_returns),
                'expectancy': self.expectancy(strategy_returns),
                'total_return': np.sum(strategy_returns),
                'annualized_return': np.mean(strategy_returns) * 252,
            }
            
            # Benchmark comparison
            report['benchmark'] = {
                'buy_hold_return': np.sum(bh_returns),
                'buy_hold_sharpe': self.sharpe_ratio(bh_returns),
                'outperformance': np.sum(strategy_returns) - np.sum(bh_returns),
            }
        
        # Format report
        report_str = self._format_report(report)
        report['formatted_report'] = report_str
        
        return report
    
    def _format_report(self, report):
        """Format report as readable string"""
        lines = []
        lines.append("\n" + "=" * 60)
        lines.append("📊 COMPREHENSIVE PERFORMANCE REPORT")
        lines.append("=" * 60)
        
        # Classification metrics
        if 'classification' in report:
            cls = report['classification']
            lines.append("\n🎯 CLASSIFICATION METRICS:")
            lines.append(f"  Accuracy:  {cls['accuracy']*100:.2f}%")
            lines.append(f"  Precision: {cls['precision']:.4f}")
            lines.append(f"  Recall:    {cls['recall']:.4f}")
            lines.append(f"  F1-Score:  {cls['f1_score']:.4f}")
            
            lines.append(f"\n  Confusion Matrix:")
            cm = cls['confusion_matrix']
            for row in cm:
                lines.append(f"    {row}")
        
        # Economic metrics
        if 'economic' in report:
            eco = report['economic']
            lines.append("\n💰 ECONOMIC METRICS:")
            lines.append(f"  Sharpe Ratio:      {eco['sharpe_ratio']:.3f}")
            lines.append(f"  Sortino Ratio:     {eco['sortino_ratio']:.3f}")
            lines.append(f"  Max Drawdown:      {eco['max_drawdown']*100:.2f}%")
            lines.append(f"  Calmar Ratio:      {eco['calmar_ratio']:.3f}")
            lines.append(f"  Profit Factor:     {eco['profit_factor']:.3f}")
            lines.append(f"  Win Rate:          {eco['win_rate']*100:.2f}%")
            lines.append(f"  Avg Win/Loss:      {eco['avg_win_loss_ratio']:.3f}")
            lines.append(f"  Expectancy:        {eco['expectancy']:.4f}")
            lines.append(f"  Total Return:      {eco['total_return']*100:.2f}%")
            lines.append(f"  Annual Return:     {eco['annualized_return']*100:.2f}%")
        
        # Benchmark comparison
        if 'benchmark' in report:
            bm = report['benchmark']
            lines.append("\n📈 BENCHMARK COMPARISON:")
            lines.append(f"  Buy & Hold Return: {bm['buy_hold_return']*100:.2f}%")
            lines.append(f"  Buy & Hold Sharpe: {bm['buy_hold_sharpe']:.3f}")
            lines.append(f"  Outperformance:    {bm['outperformance']*100:.2f}%")
            
            if bm['outperformance'] > 0:
                lines.append("\n  ✅ Strategy BEATS buy-and-hold!")
            else:
                lines.append("\n  ⚠️  Strategy underperforms buy-and-hold")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)
    
    def quick_summary(self, y_true, y_pred, y_true_returns=None):
        """
        Quick one-line summary
        """
        accuracy = accuracy_score(y_true, y_pred)
        
        if y_true_returns is not None:
            strategy_returns, _ = self.calculate_returns(y_true_returns, y_pred)
            sharpe = self.sharpe_ratio(strategy_returns)
            total_return = np.sum(strategy_returns)
            
            return f"Accuracy: {accuracy*100:.2f}% | Sharpe: {sharpe:.2f} | Return: {total_return*100:.2f}%"
        else:
            return f"Accuracy: {accuracy*100:.2f}%"


# Convenience functions
def evaluate_model(y_true, y_pred, y_true_returns=None, commission=0.001):
    """
    Quick evaluation function
    """
    metrics = TradingMetrics(commission=commission)
    report = metrics.generate_report(y_true, y_pred, y_true_returns)
    print(report['formatted_report'])
    return report


def compare_models(models_dict, y_true, y_true_returns=None):
    """
    Compare multiple models
    
    Args:
        models_dict: {'model_name': y_pred, ...}
        y_true: True labels
        y_true_returns: True returns (optional)
    """
    metrics = TradingMetrics()
    results = {}
    
    for name, y_pred in models_dict.items():
        report = metrics.generate_report(y_true, y_pred, y_true_returns)
        results[name] = report
    
    # Create comparison table
    print("\n" + "=" * 80)
    print("🏆 MODEL COMPARISON")
    print("=" * 80)
    
    print(f"\n{'Model':<20} {'Accuracy':<12} {'F1-Score':<12} {'Sharpe':<12} {'Return':<12}")
    print("-" * 80)
    
    for name, report in results.items():
        acc = report['classification']['accuracy']
        f1 = report['classification']['f1_score']
        
        if 'economic' in report:
            sharpe = report['economic']['sharpe_ratio']
            ret = report['economic']['total_return']
            print(f"{name:<20} {acc*100:>10.2f}% {f1:>10.4f} {sharpe:>10.3f} {ret*100:>10.2f}%")
        else:
            print(f"{name:<20} {acc*100:>10.2f}% {f1:>10.4f} {'N/A':<12} {'N/A':<12}")
    
    print("=" * 80)
    
    return results