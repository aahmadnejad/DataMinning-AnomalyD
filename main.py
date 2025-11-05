#!/usr/bin/env python3
"""
Time Series Anomaly Detection with TimesNet and Mamba Models

This script provides a comprehensive interface for training time series anomaly detection models
on MSL and SMAP datasets with configurable parameters.

Usage:
    python main.py --models timesnet mamba --datasets MSL SMAP --epochs 30
    python main.py --models timesnet --datasets MSL --epochs 50 --batch_size 32
    python main.py --help
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.tensorboard import SummaryWriter
import logging

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.timesnet import TimesNet
from models.mamba import Mamba
from utils.data_loader import create_data_loaders, get_data_dims
from utils.metrics import evaluate_model

class EarlyStopping:
    """Early stopping utility to prevent overfitting"""
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class TimeSeriesAnomalyDetection:
    """Main class for time series anomaly detection training and evaluation"""
    
    def __init__(self, args):
        self.args = args
        self.device = self._setup_device()
        self.logger = self._setup_logging()
        
        # Create necessary directories
        os.makedirs(args.results_path, exist_ok=True)
        os.makedirs(args.save_path, exist_ok=True)
        
        self.logger.info(f"Initialized TimeSeriesAnomalyDetection with device: {self.device}")
        self.logger.info(f"Models: {args.models}, Datasets: {args.datasets}")
        
    def _setup_device(self):
        """Setup CUDA device"""
        if torch.cuda.is_available():
            device = torch.device('cuda')
            torch.cuda.empty_cache()
            self.logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
            self.logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            device = torch.device('cpu')
            self.logger.warning("CUDA not available! Using CPU.")
        return device
    
    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f'{self.args.results_path}/training.log'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def create_model(self, model_name, input_dim):
        """Create model instance based on model name"""
        model_configs = {
            "timesnet": {
                "d_model": self.args.d_model,
                "d_ff": self.args.d_model * 4,
                "top_k": 3,
                "num_kernels": 4,
                "e_layers": 2,
                "dropout": self.args.dropout
            },
            "mamba": {
                "d_model": min(self.args.d_model, 128),  # Optimized for memory
                "d_state": 16,
                "d_conv": 4,
                "expand": 2,
                "n_layers": 2,
                "dropout": self.args.dropout
            }
        }
        
        if model_name == "timesnet":
            return TimesNet(
                input_dim=input_dim,
                seq_len=self.args.window_size,
                pred_len=self.args.window_size,
                **model_configs[model_name]
            )
        elif model_name == "mamba":
            return Mamba(
                input_dim=input_dim,
                **model_configs[model_name]
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def create_plots(self, history, model_name, dataset_name, save_dir):
        """Create comprehensive training plots"""
        os.makedirs(save_dir, exist_ok=True)
        
        plt.style.use('seaborn-v0_8')
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'{model_name.upper()} Training History on {dataset_name}', 
                     fontsize=16, fontweight='bold')
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Training Loss
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
        axes[0, 0].set_title('Training Loss Over Epochs')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('MSE Loss')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Validation Accuracy
        axes[0, 1].plot(epochs, history['val_accuracy'], 'g-', linewidth=2, label='Accuracy')
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        axes[0, 1].set_ylim(0, 1)
        
        # F1-Score
        axes[0, 2].plot(epochs, history['val_f1'], 'r-', linewidth=2, label='F1-Score')
        axes[0, 2].set_title('Validation F1-Score')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('F1-Score')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].legend()
        axes[0, 2].set_ylim(0, 1)
        
        # Precision and Recall
        axes[1, 0].plot(epochs, history['val_precision'], 'orange', linewidth=2, label='Precision')
        axes[1, 0].plot(epochs, history['val_recall'], 'purple', linewidth=2, label='Recall')
        axes[1, 0].set_title('Precision and Recall')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        axes[1, 0].set_ylim(0, 1)
        
        # ROC-AUC
        axes[1, 1].plot(epochs, history['val_roc_auc'], 'cyan', linewidth=2, label='ROC-AUC')
        axes[1, 1].set_title('ROC-AUC Score')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('ROC-AUC')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        axes[1, 1].set_ylim(0, 1)
        
        # Final Metrics Summary
        final_metrics = {
            'Accuracy': history['val_accuracy'][-1],
            'F1-Score': history['val_f1'][-1],
            'Precision': history['val_precision'][-1],
            'Recall': history['val_recall'][-1],
            'ROC-AUC': history['val_roc_auc'][-1]
        }
        
        bars = axes[1, 2].bar(final_metrics.keys(), final_metrics.values(), 
                             color=['green', 'red', 'orange', 'purple', 'cyan'], alpha=0.7)
        axes[1, 2].set_title('Final Metrics Summary')
        axes[1, 2].set_ylabel('Score')
        axes[1, 2].set_ylim(0, 1)
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        
        for bar, value in zip(bars, final_metrics.values()):
            axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/training_history.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Loss convergence plot
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history['train_loss'], 'b-', linewidth=2, label='Training Loss')
        plt.title(f'{model_name.upper()} - {dataset_name}: Loss Convergence')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.yscale('log')
        plt.savefig(f'{save_dir}/loss_convergence.png', dpi=300, bbox_inches='tight')
        plt.close()

    def train_model(self, model, train_loader, val_loader, model_name, dataset_name):
        """Train model with early stopping and comprehensive logging"""
        
        result_dir = f"{self.args.results_path}/{model_name}-{dataset_name}"
        os.makedirs(result_dir, exist_ok=True)
        
        tb_log_dir = f"{result_dir}/tensorboard"
        writer = SummaryWriter(log_dir=tb_log_dir)
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Training {model_name.upper()} on {dataset_name}")
        self.logger.info(f"Result Directory: {result_dir}")
        self.logger.info(f"TensorBoard logs: {tb_log_dir}")
        self.logger.info(f"Max Epochs: {self.args.epochs} | Early Stopping: Patience={self.args.patience}")
        self.logger.info(f"{'='*60}")
        
        model.to(self.device)
        optimizer = optim.AdamW(model.parameters(), lr=self.args.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        criterion = nn.MSELoss()
        
        # Early stopping
        early_stopping = EarlyStopping(patience=self.args.patience, min_delta=0.001)
        
        history = {
            'train_loss': [],
            'val_accuracy': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'val_roc_auc': [],
            'learning_rate': []
        }
        
        best_f1 = 0
        best_model_path = f"{self.args.save_path}/{model_name}_{dataset_name}_best.pth"
        
        for epoch in range(self.args.epochs):
            # Training phase
            model.train()
            train_loss = 0
            num_batches = 0
            
            progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1:2d}/{self.args.epochs}')
            
            for batch_idx, (data, labels) in enumerate(progress_bar):
                data = data.to(self.device)
                
                optimizer.zero_grad()
                reconstruction = model(data)
                loss = criterion(reconstruction, data)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
                num_batches += 1
                
                if batch_idx % 50 == 0:
                    writer.add_scalar('Train/Batch_Loss', loss.item(), epoch * len(train_loader) + batch_idx)
                
                progress_bar.set_postfix({'loss': f'{loss.item():.6f}'})
            
            avg_train_loss = train_loss / num_batches
            current_lr = optimizer.param_groups[0]['lr']
            
            history['train_loss'].append(avg_train_loss)
            history['learning_rate'].append(current_lr)
            
            # Validation phase
            model.eval()
            with torch.no_grad():
                metrics, _, _, _ = evaluate_model(model, val_loader, self.device)
            
            history['val_accuracy'].append(metrics['accuracy'])
            history['val_precision'].append(metrics['precision'])
            history['val_recall'].append(metrics['recall'])
            history['val_f1'].append(metrics['f1_score'])
            history['val_roc_auc'].append(metrics.get('roc_auc', 0.0))
            
            # TensorBoard logging
            writer.add_scalar('Train/Loss', avg_train_loss, epoch)
            writer.add_scalar('Train/Learning_Rate', current_lr, epoch)
            writer.add_scalar('Val/Accuracy', metrics['accuracy'], epoch)
            writer.add_scalar('Val/Precision', metrics['precision'], epoch)
            writer.add_scalar('Val/Recall', metrics['recall'], epoch)
            writer.add_scalar('Val/F1_Score', metrics['f1_score'], epoch)
            writer.add_scalar('Val/ROC_AUC', metrics.get('roc_auc', 0.0), epoch)
            
            scheduler.step(avg_train_loss)
            
            self.logger.info(f"Epoch {epoch+1:2d}/{self.args.epochs}: Loss={avg_train_loss:.6f}, "
                           f"Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
                           f"AUC={metrics.get('roc_auc', 0.0):.4f}, LR={current_lr:.2e}")
            
            # Save best model
            if metrics['f1_score'] > best_f1:
                best_f1 = metrics['f1_score']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'loss': avg_train_loss,
                    'metrics': metrics,
                    'history': history
                }, best_model_path)
                self.logger.info(f"    -> New best F1: {best_f1:.4f} (saved)")
            
            # Early stopping check
            if early_stopping(avg_train_loss, model):
                self.logger.info(f"    -> Early stopping triggered at epoch {epoch+1}")
                break
        
        writer.close()
        
        # Load best model and evaluate
        checkpoint = torch.load(best_model_path, map_location=self.device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        final_metrics, _, _, _ = evaluate_model(model, val_loader, self.device)
        
        # Create plots
        self.create_plots(history, model_name, dataset_name, result_dir)
        
        # Save results
        pd.DataFrame(history).to_csv(f'{result_dir}/training_history.csv', index=False)
        
        final_results = {
            'model': model_name,
            'dataset': dataset_name,
            'best_epoch': checkpoint['epoch'],
            'total_epochs': len(history['train_loss']),
            'early_stopped': len(history['train_loss']) < self.args.epochs,
            'final_train_loss': history['train_loss'][-1],
            **final_metrics
        }
        
        pd.DataFrame([final_results]).to_csv(f'{result_dir}/final_metrics.csv', index=False)
        
        self.logger.info(f"\nFINAL RESULTS for {model_name.upper()} on {dataset_name}:")
        self.logger.info(f"  Best Epoch:    {checkpoint['epoch']+1}")
        self.logger.info(f"  Total Epochs:  {len(history['train_loss'])}")
        self.logger.info(f"  Early Stopped: {'Yes' if len(history['train_loss']) < self.args.epochs else 'No'}")
        self.logger.info(f"  Final Loss:    {history['train_loss'][-1]:.6f}")
        self.logger.info(f"  Accuracy:      {final_metrics['accuracy']:.4f}")
        self.logger.info(f"  Precision:     {final_metrics['precision']:.4f}")
        self.logger.info(f"  Recall:        {final_metrics['recall']:.4f}")
        self.logger.info(f"  F1-Score:      {final_metrics['f1_score']:.4f}")
        self.logger.info(f"  ROC-AUC:       {final_metrics.get('roc_auc', 0.0):.4f}")
        self.logger.info(f"  Results saved: {result_dir}/")
        
        return final_results

    def run(self):
        """Main training loop"""
        all_results = []
        
        for dataset_name in self.args.datasets:
            self.logger.info(f"\n{'='*70}")
            self.logger.info(f"PROCESSING DATASET: {dataset_name}")
            self.logger.info(f"{'='*70}")
            
            try:
                input_dim = get_data_dims(dataset_name)
                train_loader, val_loader, scaler = create_data_loaders(
                    dataset_name, 
                    window_size=self.args.window_size, 
                    batch_size=self.args.batch_size
                )
                
                self.logger.info(f"Dataset {dataset_name}:")
                self.logger.info(f"  Input dimensions: {input_dim}")
                self.logger.info(f"  Train batches: {len(train_loader)}")
                self.logger.info(f"  Validation batches: {len(val_loader)}")
                
                for model_name in self.args.models:
                    try:
                        model = self.create_model(model_name, input_dim)
                        total_params = sum(p.numel() for p in model.parameters())
                        self.logger.info(f"\nModel {model_name}: {total_params:,} parameters")
                        
                        result = self.train_model(model, train_loader, val_loader, model_name, dataset_name)
                        all_results.append(result)
                        
                        torch.cuda.empty_cache()
                        
                    except Exception as e:
                        self.logger.error(f"ERROR training {model_name} on {dataset_name}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        
            except Exception as e:
                self.logger.error(f"ERROR processing dataset {dataset_name}: {str(e)}")
                import traceback
                traceback.print_exc()
        
        # Generate final summary
        if all_results:
            summary_df = pd.DataFrame(all_results)
            summary_df.to_csv(f"{self.args.results_path}/experiment_summary.csv", index=False)
            
            self.logger.info(f"\n{'='*80}")
            self.logger.info("EXPERIMENT SUMMARY")
            self.logger.info(f"{'='*80}")
            self.logger.info(summary_df[['model', 'dataset', 'total_epochs', 'early_stopped', 
                                       'accuracy', 'f1_score', 'roc_auc']].round(4).to_string())
            
            self.logger.info(f"\nAll results saved to individual folders in {self.args.results_path}/")
            self.logger.info("TensorBoard logs available in each result folder")
            self.logger.info("To view: tensorboard --logdir results/[model-dataset]/tensorboard")
        else:
            self.logger.error("No successful training runs completed.")

def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(
        description='Time Series Anomaly Detection Training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train both models on both datasets
  python main.py --models timesnet mamba --datasets MSL SMAP
  
  # Train only TimesNet on MSL with custom parameters
  python main.py --models timesnet --datasets MSL --epochs 50 --batch_size 32
  
  # Train with early stopping disabled (patience=0)
  python main.py --models mamba --datasets SMAP --patience 0 --epochs 50
        """
    )
    
    # Model and dataset selection
    parser.add_argument('--models', nargs='+', choices=['timesnet', 'mamba'], 
                        default=['timesnet', 'mamba'],
                        help='Models to train (default: both)')
    parser.add_argument('--datasets', nargs='+', choices=['MSL', 'SMAP'], 
                        default=['MSL', 'SMAP'],
                        help='Datasets to use (default: both)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs (default: 30)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training (default: 64)')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate (default: 1e-4)')
    parser.add_argument('--window_size', type=int, default=100,
                        help='Window size for time series (default: 100)')
    
    # Model parameters
    parser.add_argument('--d_model', type=int, default=256,
                        help='Model dimension (default: 256)')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate (default: 0.1)')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=5,
                        help='Early stopping patience (default: 5, 0=disabled)')
    
    # Paths
    parser.add_argument('--data_path', type=str, default='./Datasets',
                        help='Path to datasets (default: ./Datasets)')
    parser.add_argument('--results_path', type=str, default='./results',
                        help='Path to save results (default: ./results)')
    parser.add_argument('--save_path', type=str, default='./checkpoints',
                        help='Path to save model checkpoints (default: ./checkpoints)')
    
    # GPU settings
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (default: cuda)')
    
    args = parser.parse_args()
    
    # Print configuration
    print(f"\n{'='*60}")
    print("TIME SERIES ANOMALY DETECTION TRAINING")
    print(f"{'='*60}")
    print(f"Models: {args.models}")
    print(f"Datasets: {args.datasets}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Window Size: {args.window_size}")
    print(f"Early Stopping Patience: {args.patience}")
    print(f"Results Path: {args.results_path}")
    print(f"{'='*60}\n")
    
    # Initialize and run training
    detector = TimeSeriesAnomalyDetection(args)
    detector.run()

if __name__ == "__main__":
    main()