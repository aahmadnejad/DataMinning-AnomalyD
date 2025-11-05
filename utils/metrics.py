import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, matthews_corrcoef
import torch

def calculate_metrics(y_true, y_pred, y_scores=None):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'mcc': mcc
    }
    
    if y_scores is not None:
        y_scores = np.array(y_scores).flatten()
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
            metrics['roc_auc'] = roc_auc
        except:
            metrics['roc_auc'] = 0.0
            
        try:
            avg_precision = average_precision_score(y_true, y_scores)
            metrics['avg_precision'] = avg_precision
        except:
            metrics['avg_precision'] = 0.0
    
    return metrics

def threshold_predictions(scores, threshold=None, percentile=90):
    if threshold is None:
        threshold = np.percentile(scores, percentile)
    predictions = (scores > threshold).astype(int)
    return predictions, threshold

def evaluate_model(model, data_loader, device, threshold_percentile=90):
    model.eval()
    all_scores = []
    all_labels = []
    
    with torch.no_grad():
        for data, labels in data_loader:
            data = data.to(device)
            outputs = model(data)
            
            if isinstance(outputs, tuple):
                scores = outputs[0]
            else:
                scores = outputs
            
            reconstruction_errors = torch.mean((data - scores) ** 2, dim=-1)
            all_scores.extend(reconstruction_errors.cpu().numpy().flatten())
            all_labels.extend(labels.numpy().flatten())
    
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    predictions, threshold = threshold_predictions(all_scores, percentile=threshold_percentile)
    
    metrics = calculate_metrics(all_labels, predictions, all_scores)
    metrics['threshold'] = threshold
    
    return metrics, all_scores, all_labels, predictions