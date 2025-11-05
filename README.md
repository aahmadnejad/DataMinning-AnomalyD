# Time Series Anomaly Detection

This project implements time series anomaly detection using **TimesNet** and **Mamba** models on MSL and SMAP datasets. The implementation provides a comprehensive training pipeline with early stopping, TensorBoard logging, and detailed result visualization.

## Features

- **Two State-of-the-Art Models**: TimesNet and Mamba
- **Multiple Datasets**: MSL and SMAP anomaly detection datasets
- **Early Stopping**: Prevents overfitting with configurable patience
- **Comprehensive Logging**: TensorBoard integration for training visualization
- **Automatic Plotting**: Training history and metric visualization
- **Command Line Interface**: Single command training with flexible arguments
- **CUDA Support**: GPU acceleration for faster training

## Project Structure

```
code/
├── main.py                 # Main training script with CLI
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── models/
│   ├── timesnet.py        # TimesNet model implementation
│   └── mamba.py           # Mamba model implementation
├── utils/
│   ├── data_loader.py     # Data loading utilities
│   └── metrics.py         # Evaluation metrics
└── config.py              # Configuration parameters
```

##  Installation

1. **Clone or copy this code directory**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare datasets:**
   - Ensure your datasets are in `../Datasets/` directory
   - Expected structure:
     ```
     Datasets/
     ├── MSL/
     │   ├── MSL_train.npy
     │   ├── MSL_test.npy
     │   └── MSL_test_label.npy
     └── SMAP/
         ├── SMAP_train.npy
         ├── SMAP_test.npy
         └── SMAP_test_label.npy
     ```

## Usage

### Basic Usage

```bash
# Train both models on both datasets with default settings
python main.py

# Train specific model(s) on specific dataset(s)
python main.py --models timesnet --datasets MSL
python main.py --models mamba --datasets SMAP
python main.py --models timesnet mamba --datasets MSL SMAP
```

### Advanced Usage

```bash
# Custom training parameters
python main.py --models timesnet --datasets MSL --epochs 50 --batch_size 32 --learning_rate 1e-3

# Disable early stopping
python main.py --models mamba --datasets SMAP --patience 0 --epochs 100

# Custom paths and model parameters
python main.py --models timesnet mamba --datasets MSL SMAP \
               --epochs 30 --batch_size 64 --d_model 512 --dropout 0.2 \
               --results_path ./my_results --save_path ./my_checkpoints
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--models` | list | `[timesnet, mamba]` | Models to train |
| `--datasets` | list | `[MSL, SMAP]` | Datasets to use |
| `--epochs` | int | `30` | Number of training epochs |
| `--batch_size` | int | `64` | Batch size for training |
| `--learning_rate` | float | `1e-4` | Learning rate |
| `--window_size` | int | `100` | Time series window size |
| `--d_model` | int | `256` | Model dimension |
| `--dropout` | float | `0.1` | Dropout rate |
| `--patience` | int | `5` | Early stopping patience (0=disabled) |
| `--data_path` | str | `./Datasets` | Path to datasets |
| `--results_path` | str | `./results` | Path to save results |
| `--save_path` | str | `./checkpoints` | Path to save checkpoints |

## Output Structure

After training, results are organized as follows:

```
results/
├── experiment_summary.csv                    # Overall results summary
├── training.log                              # Training logs
├── timesnet-MSL/                            # TimesNet on MSL results
│   ├── training_history.png                # Training plots
│   ├── loss_convergence.png                # Loss convergence plot
│   ├── training_history.csv                # Training history data
│   ├── final_metrics.csv                   # Final metrics
│   └── tensorboard/                         # TensorBoard logs
├── timesnet-SMAP/                           # TimesNet on SMAP results
├── mamba-MSL/                               # Mamba on MSL results
└── mamba-SMAP/                              # Mamba on SMAP results
```

## Monitoring Training

### TensorBoard

View training progress in real-time:

```bash
# View specific model-dataset combination
tensorboard --logdir results/timesnet-MSL/tensorboard

# View all experiments
tensorboard --logdir results/
```

### Log Files

Monitor training progress:

```bash
# Follow training logs in real-time
tail -f results/training.log
```

## Example Results

Expected performance ranges:
- **MSL Dataset**: Accuracy ~82-83%, F1-Score ~15-17%
- **SMAP Dataset**: Accuracy ~79-80%, F1-Score ~9-12%

## Model Details

### TimesNet
- CNN-based temporal 2D-variation modeling
- FFT-based period analysis
- Optimized for time series pattern recognition

### Mamba
- State space model with linear complexity
- Selective mechanisms for efficient processing
- S4D kernel implementation for long sequences

## Performance Tips

1. **GPU Memory**: Adjust `--batch_size` if you encounter CUDA out-of-memory errors
2. **Training Speed**: Use `--patience 0` to disable early stopping for full training
3. **Model Size**: Reduce `--d_model` for faster training with less memory usage
4. **Convergence**: Monitor TensorBoard for training progress and early stopping decisions

##  Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   ```bash
   python main.py --batch_size 32  # Reduce batch size
   python main.py --d_model 128    # Reduce model size
   ```

2. **Dataset Not Found**:
   ```bash
   python main.py --data_path /path/to/your/Datasets
   ```

3. **Permission Errors**:
   ```bash
   python main.py --results_path ./my_results --save_path ./my_checkpoints
   ```

## 📄 License

This code is provided for research and educational purposes.
