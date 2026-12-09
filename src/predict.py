from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL = joblib.load(ROOT / "models" / "compressive_strength_rf.joblib")

def predict_7_and_28_day(mix):
    """
    mix must contain the nine mix-design features listed below.
    Curing age is inserted as 7 and 28 days.
    This is a research estimate, not a laboratory test or code certification.
    """
    base = {
        "Cement": mix["Cement"],
        "FA": mix["FA"],
        "GGBS": mix["GGBS"],
        "SF": mix["SF"],
        "DG": mix["DG"],
        "W/B": mix["W/B"],
        "Sand": mix["Sand"],
        "CA": mix["CA"],
        "SP": mix["SP"],
    }
    rows = []
    for age in [7, 28]:
        rows.append({**base, "Curing age": age})
    X = pd.DataFrame(rows)
    predictions = MODEL.predict(X)
    return {"7_day_CS_MPa": float(predictions[0]),
            "28_day_CS_MPa": float(predictions[1])}

if __name__ == "__main__":
    example = {
        "Cement": 300, "FA": 100, "GGBS": 50, "SF": 10,
        "DG": 0, "W/B": 0.40, "Sand": 700, "CA": 1050, "SP": 5
    }
    print(predict_7_and_28_day(example))
