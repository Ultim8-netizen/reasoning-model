"""
Visualization Utilities for Trading Models
Advanced plotting functions for model analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

class TradingVisualizer:
    """Create advanced visualizations for trading models"""
    
    def __init__(self, model_name="Model"):
        self.model_name = model_name
        
    def plot_predictions_vs_actual(self, y_true, y_pred, sample_size=200, save_path=None):
        """
        Plot predictions vs actual returns over time
        """
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        
        # Limit to sample size
        y_true_sample = y_true[:sample_size]
        y_pred_sample = y_pred[:sample_size]
        
        # Plot 1: Returns over time
        axes[0].plot(y_true_sample, label="Actual Returns", linewidth=2, alpha=0.7, color='blue')
        axes[0].plot(y_pred_sample, label="Predicted Returns", linewidth=1.5, alpha=0.7, color='red')
        axes[0].axhline(y=0, color="black", linestyle="--", linewidth=1, alpha=0.5)
        axes[0].set_title(f"{self.model_name} - Predictions vs Actual Returns", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("Time Steps")
        axes[0].set_ylabel("Return")
        axes[0].legend(loc='upper left')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Cumulative returns
        cumulative_actual = np.cumsum(y_true_sample)
        cumulative_pred = np.cumsum(y_pred_sample)
        axes[1].plot(cumulative_actual, label="Actual Cumulative", linewidth=2, alpha=0.7, color='blue')
        axes[1].plot(cumulative_pred, label="Predicted Cumulative", linewidth=2, alpha=0.7, color='red')
        axes[1].set_title("Cumulative Returns", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("Time Steps")
        axes[1].set_ylabel("Cumulative Return")
        axes[1].legend(loc='upper left')
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Prediction errors
        errors = y_true_sample - y_pred_sample
        axes[2].plot(errors, color="red", linewidth=1, alpha=0.6, label='Errors')
        axes[2].axhline(y=0, color="black", linestyle="--", linewidth=1)
        axes[2].fill_between(range(len(errors)), errors, alpha=0.3, color="red")
        axes[2].set_title("Prediction Errors Over Time", fontsize=14, fontweight="bold")
        axes[2].set_xlabel("Time Steps")
        axes[2].set_ylabel("Error (Actual - Predicted)")
        axes[2].legend(loc='upper left')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"  ✓ Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_scatter(self, y_true, y_pred, save_path=None):
        """
        Scatter plot of predictions vs actuals
        """
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.5, s=20, c='blue', edgecolors='none')
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label="Perfect Prediction")
        
        # Quadrant lines
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        
        # Calculate quadrant percentages
        correct_long = np.sum((y_true > 0) & (y_pred > 0))
        correct_short = np.sum((y_true < 0) & (y_pred < 0))
        wrong_long = np.sum((y_true < 0) & (y_pred > 0))
        wrong_short = np.sum((y_true > 0) & (y_pred < 0))
        
        total = len(y_true)
        
        # Add quadrant labels
        ax.text(0.7, 0.95, f'Correct Long: {correct_long/total*100:.1f}%', 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        ax.text(0.05, 0.05, f'Correct Short: {correct_short/total*100:.1f}%', 
                transform=ax.transAxes, fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
        ax.text(0.05, 0.95, f'Wrong Short: {wrong_short/total*100:.1f}%', 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
        ax.text(0.7, 0.05, f'Wrong Long: {wrong_long/total*100:.1f}%', 
                transform=ax.transAxes, fontsize=10, verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
        
        ax.set_title(f"{self.model_name} - Predicted vs Actual Returns", fontsize=14, fontweight="bold")
        ax.set_xlabel("Actual Return")
        ax.set_ylabel("Predicted Return")
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"  ✓ Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_distribution_comparison(self, y_true, y_pred, save_path=None):
        """
        Compare distributions of actual vs predicted returns
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Histograms
        axes[0, 0].hist(y_true, bins=50, alpha=0.6, label='Actual', color='blue', density=True)
        axes[0, 0].hist(y_pred, bins=50, alpha=0.6, label='Predicted', color='red', density=True)
        axes[0, 0].set_title("Distribution Comparison", fontsize=12, fontweight="bold")
        axes[0, 0].set_xlabel("Return")
        axes[0, 0].set_ylabel("Density")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Q-Q plot
        from scipy import stats
        stats.probplot(y_true - y_pred, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title("Q-Q Plot of Errors", fontsize=12, fontweight="bold")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Error distribution
        errors = y_true - y_pred
        axes[1, 0].hist(errors, bins=50, alpha=0.7, color='red', density=True, edgecolor='black')
        axes[1, 0].axvline(x=0, color='black', linestyle='--', linewidth=2)
        axes[1, 0].set_title("Prediction Error Distribution", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Error (Actual - Predicted)")
        axes[1, 0].set_ylabel("Density")
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Box plots
        box_data = [y_true, y_pred, errors]
        axes[1, 1].boxplot(box_data, labels=['Actual', 'Predicted', 'Errors'])
        axes[1, 1].axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
        axes[1, 1].set_title("Box Plot Comparison", fontsize=12, fontweight="bold")
        axes[1, 1].set_ylabel("Return")
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f"{self.model_name} - Distribution Analysis", fontsize=16, fontweight="bold", y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"  ✓ Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_confusion_matrix_style(self, y_true, y_pred, save_path=None):
        """
        Confusion matrix for directional predictions
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create confusion matrix
        actual_up = y_true > 0
        pred_up = y_pred > 0
        
        true_positive = np.sum(actual_up & pred_up)
        true_negative = np.sum(~actual_up & ~pred_up)
        false_positive = np.sum(~actual_up & pred_up)
        false_negative = np.sum(actual_up & ~pred_up)
        
        confusion = np.array([[true_negative, false_positive],
                             [false_negative, true_positive]])
        
        # Plot
        sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Predicted Down', 'Predicted Up'],
                   yticklabels=['Actual Down', 'Actual Up'],
                   ax=ax, cbar_kws={'label': 'Count'})
        
        ax.set_title(f"{self.model_name} - Directional Confusion Matrix", fontsize=14, fontweight="bold")
        
        # Add accuracy
        accuracy = (true_positive + true_negative) / len(y_true) * 100
        ax.text(0.5, -0.15, f'Directional Accuracy: {accuracy:.2f}%', 
                transform=ax.transAxes, fontsize=12, ha='center',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"  ✓ Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_performance_by_magnitude(self, y_true, y_pred, save_path=None):
        """
        Analyze performance by prediction magnitude
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Bin by prediction magnitude
        pred_magnitude = np.abs(y_pred)
        bins = np.percentile(pred_magnitude, [0, 25, 50, 75, 100])
        
        accuracies = []
        bin_labels = []
        
        for i in range(len(bins)-1):
            mask = (pred_magnitude >= bins[i]) & (pred_magnitude < bins[i+1])
            if mask.sum() > 0:
                acc = np.mean((y_true[mask] > 0) == (y_pred[mask] > 0)) * 100
                accuracies.append(acc)
                bin_labels.append(f'{bins[i]:.4f}-{bins[i+1]:.4f}')
        
        # Plot 1: Accuracy by magnitude
        axes[0, 0].bar(range(len(accuracies)), accuracies, color='steelblue', edgecolor='black')
        axes[0, 0].axhline(y=50, color='red', linestyle='--', linewidth=2, label='Random (50%)')
        axes[0, 0].set_xticks(range(len(bin_labels)))
        axes[0, 0].set_xticklabels(bin_labels, rotation=45, ha='right')
        axes[0, 0].set_title("Accuracy by Prediction Magnitude", fontsize=12, fontweight="bold")
        axes[0, 0].set_xlabel("Prediction Magnitude Bins")
        axes[0, 0].set_ylabel("Directional Accuracy (%)")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3, axis='y')
        
        # Plot 2: Prediction magnitude distribution
        axes[0, 1].hist(pred_magnitude, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        axes[0, 1].set_title("Prediction Magnitude Distribution", fontsize=12, fontweight="bold")
        axes[0, 1].set_xlabel("Absolute Prediction Value")
        axes[0, 1].set_ylabel("Frequency")
        axes[0, 1].grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Correlation by magnitude
        correlations = []
        for i in range(len(bins)-1):
            mask = (pred_magnitude >= bins[i]) & (pred_magnitude < bins[i+1])
            if mask.sum() > 10:
                corr = np.corrcoef(y_true[mask], y_pred[mask])[0, 1]
                correlations.append(corr)
            else:
                correlations.append(np.nan)
        
        axes[1, 0].bar(range(len(correlations)), correlations, color='coral', edgecolor='black')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=1)
        axes[1, 0].set_xticks(range(len(bin_labels)))
        axes[1, 0].set_xticklabels(bin_labels, rotation=45, ha='right')
        axes[1, 0].set_title("Correlation by Prediction Magnitude", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Prediction Magnitude Bins")
        axes[1, 0].set_ylabel("Correlation")
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Average error by magnitude
        avg_errors = []
        for i in range(len(bins)-1):
            mask = (pred_magnitude >= bins[i]) & (pred_magnitude < bins[i+1])
            if mask.sum() > 0:
                avg_error = np.mean(np.abs(y_true[mask] - y_pred[mask]))
                avg_errors.append(avg_error)
        
        axes[1, 1].bar(range(len(avg_errors)), avg_errors, color='mediumpurple', edgecolor='black')
        axes[1, 1].set_xticks(range(len(bin_labels)))
        axes[1, 1].set_xticklabels(bin_labels, rotation=45, ha='right')
        axes[1, 1].set_title("Average Error by Prediction Magnitude", fontsize=12, fontweight="bold")
        axes[1, 1].set_xlabel("Prediction Magnitude Bins")
        axes[1, 1].set_ylabel("Mean Absolute Error")
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.suptitle(f"{self.model_name} - Performance by Magnitude Analysis", fontsize=16, fontweight="bold")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"  ✓ Saved: {save_path}")
        else:
            plt.show()
        
        plt.close()

def main():
    """Test visualizations"""
    # Generate sample data
    np.random.seed(42)
    y_true = np.random.randn(1000) * 0.02
    y_pred = y_true * 0.7 + np.random.randn(1000) * 0.01
    
    visualizer = TradingVisualizer("Test Model")
    visualizer.plot_predictions_vs_actual(y_true, y_pred)
    visualizer.plot_scatter(y_true, y_pred)
    visualizer.plot_distribution_comparison(y_true, y_pred)
    visualizer.plot_confusion_matrix_style(y_true, y_pred)
    visualizer.plot_performance_by_magnitude(y_true, y_pred)

if __name__ == "__main__":
    main()