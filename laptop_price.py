
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA_FILE = Path("laptops.csv")
MODEL_FILE = Path("model.joblib")
FEATURES = ["age_years", "ram_gb", "storage_gb", "cpu_tier", "condition"]


def train():
    df = pd.read_csv(DATA_FILE)
    X, y = df[FEATURES], df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Trained on {len(X_train)} laptops, tested on {len(X_test)}")
    print(f"Average error: {mean_absolute_error(y_test, pred):.0f}  |  R2: {r2_score(y_test, pred):.2f}")
    joblib.dump(model, MODEL_FILE)
    return model


def ask(prompt, cast=int):
    while True:
        try:
            return cast(input(prompt))
        except ValueError:
            print("Please enter a number.")


def main():
    if "--retrain" in sys.argv or not MODEL_FILE.exists():
        model = train()
    else:
        model = joblib.load(MODEL_FILE)

    print("\nEnter the laptop's details:")
    specs = pd.DataFrame([{
        "age_years": ask("Age in years: "),
        "ram_gb": ask("RAM (GB): "),
        "storage_gb": ask("Storage (GB): "),
        "cpu_tier": ask("CPU tier (1 = basic, 5 = top): "),
        "condition": ask("Condition (1 = poor, 4 = like new): "),
    }])
    print(f"\nEstimated used price: {model.predict(specs)[0]:.0f}")


if __name__ == "__main__":
    main()
