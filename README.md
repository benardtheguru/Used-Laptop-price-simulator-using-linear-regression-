# Used Laptop Price Simulator

A small machine learning project that estimates the resale price of a used laptop
from its age, RAM, storage, CPU tier and condition, using scikit-learn's
`LinearRegression`.

## Run it

```bash
pip install -r requirements.txt
python laptop_price.py
```

The first run trains the model from `laptops.csv` and saves it to `model.joblib`.
Later runs load the saved model. Use `--retrain` to train again after changing the data.

## Data

`laptops.csv` has these columns: `age_years, ram_gb, storage_gb, cpu_tier (1-5),
condition (1-4), price`.

**The included data is synthetic sample data** so the project runs out of the box.
For real estimates, replace it with real used-laptop listings in the same format.

## Ideas to extend

- Add brand as a feature (one-hot encoding)
- Try `RandomForestRegressor` and compare errors
- Wrap it in a small Flask or Streamlit page
