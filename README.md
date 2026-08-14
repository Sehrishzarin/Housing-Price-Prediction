# Housing Price Prediction

An end-to-end machine learning project: data preprocessing, model training,
hyperparameter tuning, SHAP explainability, and a live interactive prediction
tool, deployed with Streamlit.

## 🔗 Live Demo
[[Add your Streamlit deployment link here after deploying]](https://housing-price-prediction-akzstswq8eyasvgiifsbkc.streamlit.app/)

## Project Overview
This project predicts house prices from features such as area, bedrooms,
bathrooms, floors, year built, location, condition, and garage availability.

**Pipeline covered:**
1. Load the dataset with Pandas
2. Check missing values
3. Remove duplicate rows
4. Encode categorical features
5. Apply StandardScaler to numerical features
6. Generate a correlation matrix and heatmap
7. Exploratory plots: histogram, scatter plot, box plot
8. Train a baseline Random Forest Regressor
9. Tune hyperparameters with RandomizedSearchCV
10. Compare model performance before vs after tuning
11. Explain predictions with SHAP
12. Interactive prediction form (Streamlit)

## Files in this repo
| File | Purpose |
|---|---|
| `main.py` | Streamlit app: loads data, trains/tunes model, shows SHAP, live prediction |
| `requirements.txt` | Python dependencies for deployment |
| `House_Price_Prediction_Dataset.csv` | Dataset used by the app |
| `README.md` | This file |

## Run Locally
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install -r requirements.txt
streamlit run main.py
```

The app will open at `http://localhost:8501`.

## Model
- **Algorithm:** Random Forest Regressor
- **Tuning method:** RandomizedSearchCV (5-fold cross-validation)
- **Explainability:** SHAP (SHapley Additive exPlanations)

## Dataset
Housing Price Prediction Dataset (Kaggle) — 2,000 rows, 10 columns:
Area, Bedrooms, Bathrooms, Floors, YearBuilt, Location, Condition, Garage, Price.

## Author
[Your name here]
