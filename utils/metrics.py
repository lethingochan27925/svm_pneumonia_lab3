import numpy as np

def _counts(y_true, y_pred, positive=1):
    tp = int(((y_pred == positive) & (y_true == positive)).sum())
    fp = int(((y_pred == positive) & (y_true != positive)).sum())
    fn = int(((y_pred != positive) & (y_true == positive)).sum())
    return tp, fp, fn

def precision(y_true, y_pred, positive=1):
    tp, fp, _ = _counts(y_true, y_pred, positive)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall(y_true, y_pred, positive=1):
    tp, _, fn = _counts(y_true, y_pred, positive)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def f1_score(y_true, y_pred, positive=1):
    p = precision(y_true, y_pred, positive)
    r = recall(y_true, y_pred, positive)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())

def hinge_loss(y_true, scores):
    labels = np.where(y_true == 1, 1.0, -1.0)
    return float(np.maximum(0.0, 1.0 - labels * scores).mean())

def print_metrics(y_true, y_pred, title=""):
    if title:
        print(f"\n{title}")
    print(f"  accuracy  {accuracy(y_true, y_pred):.4f}")
    print(f"  f1        {f1_score(y_true, y_pred):.4f}")
