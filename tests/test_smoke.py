from src.wqds.data import RISK_MAP, CLASS_ORDER
from src.wqds.metrics import ordinal_metrics

def test_risk_map():
    assert RISK_MAP["Excellent"] == "Low"
    assert RISK_MAP["Poor"] == "High"

def test_ordinal_perfect():
    y=["Low","Moderate","High"]
    assert ordinal_metrics(y,y)["mean_absolute_class_error"] == 0
