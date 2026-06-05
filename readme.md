# 🎓 Campus Placement Predictor

Predicts campus placement probability using a tuned Random Forest model trained on 215 student records.

🔗 **[Live Demo](https://placement-predictor-project.streamlit.app)**

## Features
- Full EDA with 10+ visualizations
- 4 model comparison (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- 5-fold stratified cross validation
- SHAP explainability — feature impact visualization
- GridSearchCV hyperparameter tuning
- Interactive Streamlit app with personalized feedback

## Model Results
| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 0.8372 | 0.8772 |
| Decision Tree | 0.7442 | 0.8308 |
| Random Forest | 0.8372 | 0.8889 |
| XGBoost | 0.7674 | 0.8333 |

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost, SHAP, Streamlit, Matplotlib, Seaborn

## Run Locally
pip install -r requirements.txt
python -m streamlit run app.py