# Wine Quality Prediction

Predicts whether a red wine is good (quality 7 or higher) from its chemical properties.

## Dataset
Red Wine Quality, UCI Machine Learning Repository (Cortez et al., 2009).
1599 rows, 1359 after removing duplicates.

## Steps
1. Cleaned the data
2. Explored it with charts
3. Compared Logistic Regression, SVM and Random Forest using cross-validated F1
4. Tested the best model (SVM)

## Results
- Accuracy: 80.5% (always guessing "not good" gives 86.4%)
- Recall for good wine: 78%
- Precision for good wine: 39%

Accuracy is below the simple guess because the model is tuned to find the rare good wines, which causes false alarms.

## How to run
    pip install pandas scikit-learn matplotlib seaborn joblib
    python wine.py

## Charts
![Quality scores](chart1_quality.png)
![Correlation](chart2_correlation.png)
![Confusion matrix](chart3_confusion.png)
![Feature importance](chart4_importance.png)

## Web app
A Streamlit app with live prediction, bulk CSV prediction and model insights.

    pip install -r requirements.txt
    streamlit run app.py