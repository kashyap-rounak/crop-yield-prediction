# Crop Yield Prediction

Estimate national crop yield one harvest year ahead. The model learns from all countries and crops in the source CSV. India is the default country in the Streamlit app and the focus of the historical plots, notebook, and country-specific error analysis.

## Dataset

Use `yield_df.csv` from the [Kaggle Crop Yield Prediction Dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset). The verified file contains 28,242 rows from 101 countries and 10 crops spanning 1990–2013. It contains 23 observed years, with 2003 absent. The source index column is ignored.

| Field | Meaning |
| --- | --- |
| `Area`, `Item`, `Year` | Country, crop, harvest year |
| `average_rain_fall_mm_per_year` | Average annual rainfall in mm |
| `pesticides_tonnes` | Annual national pesticide use in metric tonnes |
| `avg_temp` | Average temperature in °C |
| `hg/ha_yield` | Target in hectograms per hectare. Divide by 10,000 for metric tons per hectare. |

## Setup and run

From the project directory, use Python 3.13. The following commands use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. For a fresh checkout, create `data/raw/` and place the extracted `yield_df.csv` there. The raw file and trained model are already available in the verified local workspace. Copy `.env.example` to `.env` to override paths. Relative paths resolve from the project root.

```powershell
python -m src.train
python -m streamlit run app/app.py
```

Training runs preprocessing, cross-validation, evaluation, and the final full-data fit. For independent inspection, run `python -m src.preprocessing` to export the engineered CSV or `python -m src.evaluate` to regenerate reports from the saved evaluation pipelines. Open the EDA notebook with `python -m notebook notebooks/eda.ipynb` from the activated environment and select its Python kernel.

## Training and evaluation

1. Keep all countries and crops. Remove rows with missing keys, unusable years, or invalid target values. Convert missing or invalid numeric predictors to missing values for fold-local median imputation. Preserve repeated observations and flag extreme predictor and target values using 1.5 × IQR fences. The CSV includes descriptive flags across the full file. Each training fold learns its own predictor fences. The target flag is excluded from predictors.
2. Multiply rainfall by temperature. For each country and crop, average repeated observations within a year and join that yield to the following calendar year. Missing predecessor years leave a missing lag. For each training fold, pool countries with fewer than 30 rows into `Other`, preserve India, and one-hot encode country and crop.
3. Reserve the last four observed years for testing. Use three expanding-window folds on earlier whole years for GridSearchCV, minimizing mean validation RMSE. The baseline uses ordinary least squares. The forest tunes feature sampling and minimum leaf size. XGBoost tunes tree depth and learning rate. Cache CSV preprocessing by source content and cache fitted transformations across grid candidates.
4. Score each selected pipeline on later years. This is a **rolling one-year-ahead** test. The previous harvest's observed yield is available at prediction time, including for later test years. Model weights remain fixed throughout testing. India metrics filter the same prediction vector. The production bundle refits the cross-validation winner on every observed year.

### Global test set

Measured on 5,009 rows from 2010–2013. RMSE and MAE are in hg/ha.

| Model | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 21,766.40 | 13,273.59 | 0.9481 |
| Random Forest | 15,381.83 | 7,639.44 | 0.9741 |
| XGBoost | 15,322.67 | 7,691.33 | 0.9743 |

### India test subset

Measured on 704 India rows from the same period, using the same global models.

| Model | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 18,184.80 | 10,769.67 | 0.9767 |
| Random Forest | 14,458.75 | 7,879.30 | 0.9853 |
| XGBoost | 11,070.38 | 6,260.31 | 0.9914 |

XGBoost won on development-fold RMSE (18,335.89 hg/ha). Its mean absolute test error was about **0.63 t/ha in India** and **0.77 t/ha globally**. The global and India tables in `results/` and `models/metrics.json` are regenerated from each training run. India errors by crop and both tree feature-importance plots are in `results/`.

## Prediction interface

```python
from src.predict import predict

yield_hg_ha = predict({
    "Area": "India",
    "Item": "Rice, paddy",
    "average_rain_fall_mm_per_year": 1083.0,
    "pesticides_tonnes": 40000.0,
    "avg_temp": 25.0,
})
yield_t_ha = yield_hg_ha / 10_000
```

The saved artifact supplies the year, previous observed harvest, fitted encoder and estimator. With the original CSV the scenario year is **2014**, immediately after 2013. Retrain with newer observations to move this horizon forward. Unknown country or crop names raise a descriptive `ValueError`. The app offers observed country-crop combinations, defaults inputs to their historical medians, and displays historical yields alongside each estimate.

## Project structure

```text
crop-yield-prediction/
├── data/
│   ├── raw/                       # yield_df.csv
│   └── processed/                 # yield_features.csv and local cache
├── notebooks/eda.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/                        # .gitkeep, model.pkl, evaluation pipelines, metrics.json
├── app/app.py
├── tests/
│   ├── fixtures/yield_sample.csv
│   └── test_preprocessing.py
├── results/                       # two metric tables, India crop errors, four plots
├── requirements.txt
├── pyproject.toml
├── README.md
├── .gitignore
└── .env.example
```

## Limitations

- India has 4,048 raw rows, the most of any single country here. Those rows represent only **184 distinct country-crop-year observations** across eight crops. Global training broadens crop, climate, and yield coverage. Repeated rows affect the weight of individual harvests in training and row-level test metrics.
- The global chart averages reporting countries equally within each crop-year. It does not account for harvested area. National rainfall, temperature and pesticide totals also conceal local variation. State- and district-level yield, weather and management data from [India’s Open Government Data Platform](https://www.data.gov.in/) are a future extension.
- High pooled R² includes differences in yield scale across crops. Consult the India crop-level errors when interpreting a particular crop. The time split measures future years for the represented geography. Performance in entirely new countries, present-day seasons, and multiyear forecasts with unavailable harvest history requires separate evaluation.

