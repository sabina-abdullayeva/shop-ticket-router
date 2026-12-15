"""Общие метрики для dev и test."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ABCD_TEAMS = ["account", "billing", "delivery", "orders", "refunds", "shop"]


def routing_metrics(df: pd.DataFrame, top: np.ndarray, conf: np.ndarray, threshold: float) -> dict:
    team, abcd, oos = df["team"].to_numpy(), (df["source"] == "abcd").to_numpy(), (df["team"] == "operator").to_numpy()
    final = np.where(conf >= threshold, top, "operator")
    routed = abcd & (final != "operator")
    care = team == "care"
    return {
        "abcd_macro_f1": float(f1_score(team[abcd], top[abcd], labels=ABCD_TEAMS, average="macro", zero_division=0)),
        "abcd_accuracy": float((top == team)[abcd].mean()),
        "operator_recall": float((final == "operator")[oos].mean()),
        "care_recall": float((top == "care")[care].mean()),
        "routed_share": float(routed.sum() / abcd.sum()),
        "routed_precision": float((final == team)[routed].mean()) if routed.any() else 0.0,
    }


def pick_threshold(df: pd.DataFrame, top: np.ndarray, conf: np.ndarray, target: float) -> float:
    """Наименьший порог, при котором точность автоматической маршрутизации ABCD не ниже target."""
    for t in np.arange(0.2, 0.96, 0.05):
        if routing_metrics(df, top, conf, t)["routed_precision"] >= target:
            return round(float(t), 2)
    return 0.95
