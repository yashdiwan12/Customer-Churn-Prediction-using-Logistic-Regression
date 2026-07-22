# Predicting Telecom Customer Churn with Logistic Regression

## Objective
Build and evaluate a **Logistic Regression** classifier, using Pandas and Scikit-Learn, to flag telecom customers who are likely to churn based on their demographic profile and service-usage history.

---

## Dataset
- **Dataset**: Telco Customer Churn Dataset
- **Source**: [Kaggle Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## Libraries Used
- `pandas` - loading and reshaping the data
- `numpy` - numerical operations
- `scikit-learn` - train/test split, scaling, LogisticRegression, and evaluation metrics
- `matplotlib` & `seaborn` - churn distribution plot, confusion matrix heatmap, and coefficient chart

---

## Methodology

1. **Task 1: Understanding the Data**
   - Loaded the dataset and inspected shape, dtypes, and sample rows.
   - Split predictors into numeric (`tenure`, `MonthlyCharges`, `TotalCharges`) and categorical (`gender`, `Contract`, `InternetService`, etc.), with `Churn` as the target.
   - Plotted the churn class distribution to confirm the imbalance (~27% churners).

2. **Task 2: Cleaning and Preparing the Data**
   - Converted `TotalCharges` to numeric, imputing missing entries with the median.
   - Label-encoded the target (`Yes` -> 1, `No` -> 0).
   - One-hot encoded the categorical predictors (`pd.get_dummies`).
   - Created an 80/20 stratified train/test split.
   - Scaled all features with `StandardScaler`.

3. **Task 3: Building the Model**
   - Trained a `LogisticRegression` model with `class_weight='balanced'` to partially offset the class imbalance.
   - Generated class predictions and churn probabilities on the test set.

4. **Task 4: Evaluating Performance**
   - Computed accuracy, precision, recall, F1-score, and ROC-AUC.
   - Visualized results with a confusion matrix heatmap and a bar chart of the top positive/negative coefficients.

---

## Results

- **Accuracy**: ~80%
- **Precision**: higher than recall, meaning positive churn predictions are fairly reliable
- **Recall**: comparatively lower, so some true churners are still missed despite balanced class weights
- **Key drivers**: month-to-month contracts and low tenure increase predicted churn risk; longer contracts and higher tenure reduce it

---

## Conclusion

This project trained a Logistic Regression model to predict telecom customer churn. Contract length and tenure emerged as the strongest predictors, with month-to-month subscribers at the greatest risk of leaving.

The model reached roughly 80% accuracy, but recall on the churn class stayed modest even after weighting classes, reflecting the dataset's underlying imbalance. Logistic Regression's linear decision boundary also limits its ability to capture feature interactions without manual engineering. Future iterations could try ensemble models such as Random Forest or Gradient Boosting, combined with resampling techniques like SMOTE, to improve recall on churners.

---

## How to Run

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/yashdiwan12/Customer-Churn-Prediction-using-Logistic-Regression.git
   ```

2. **Download the Dataset**:
   Download the Telco Customer Churn Dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place the `WA_Fn-UseC_-Telco-Customer-Churn.csv` file in the root directory.

3. **Install Dependencies**:
   Ensure you have the required libraries installed:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

4. **Run the Notebook**:
   Open and execute the Jupyter notebook:
   ```bash
   jupyter notebook "Assignment-2 (1).ipynb"
   ```

---

## Visualizations

<img width="656" height="335" alt="image" src="https://github.com/user-attachments/assets/54398cd0-868d-4a30-9588-3a8852653cc3" />
<img width="571" height="498" alt="image" src="https://github.com/user-attachments/assets/4c608965-5990-4d49-8334-5f78ead9b1b5" />
<img width="962" height="632" alt="image" src="https://github.com/user-attachments/assets/a574478e-0127-4a12-9a03-b770d63f55a9" />
<img width="1277" height="711" alt="image" src="https://github.com/user-attachments/assets/3aa67af1-54c1-4d46-b049-4f8d0119e725" />

---

## Author

- **Name**: Yash Diwan
- **Email**: diwanyash12@gmail.com
- **LinkedIn**: [Yash Diwan](https://linkedin.com/in/diwanyash)
- **GitHub**: [yashdiwan12](https://github.com/yashdiwan12)
