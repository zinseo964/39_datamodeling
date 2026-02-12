import numpy as np

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred):

    # Hydrological R²:
    # Square of Pearson correlation coefficient between observation and prediction

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    y_true_mean = np.mean(y_true)
    y_pred_mean = np.mean(y_pred)

    num = np.sum((y_true - y_true_mean) * (y_pred - y_pred_mean))
    den = np.sqrt(
        np.sum((y_true - y_true_mean)**2) *
        np.sum((y_pred - y_pred_mean)**2)
    )

    if den == 0:
        return float("nan")

    r = num / den
    return r**2

def nse(y_true, y_pred):
    """NSE (Nash–Sutcliffe Efficiency)"""
    num = float(np.sum((y_true - y_pred)**2))
    den = float(np.sum((y_true - np.mean(y_true))**2))
    return 1.0 - num/den if den > 0 else float("nan")

def pbias(y_true, y_pred):
    # PBIAS(%) = 100 * sum(pred-obs) / sum(obs)
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(100.0 * np.sum(y_pred - y_true) / (np.sum(y_true) + 1e-12))

def evaluate_metrics(y_true, y_pred):
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R²": r2(y_true, y_pred),
        "NSE": nse(y_true, y_pred),
        "PBIAS(%)": pbias(y_true, y_pred),
    }
