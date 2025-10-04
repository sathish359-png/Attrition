import pandas as pd
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r"C:\Users\gnana\Downloads\project\project_III\Employee_Attrition.csv")

from sklearn.preprocessing import LabelEncoder
df['Attrition']= LabelEncoder().fit_transform(df['Attrition'])

categorical_cols = ['BusinessTravel','Department','EducationField','Gender','JobRole', 'MaritalStatus', 'Over18', 'OverTime']

df= pd.get_dummies(df,columns=categorical_cols)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

y = df['Attrition']
X = df.drop(['Attrition', 'EmployeeNumber', 'EmployeeCount'], axis=1, errors='ignore')
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

logreg = LogisticRegression(max_iter=500)
logreg.fit(X_train, y_train)
y_pred_logreg = logreg.predict(X_test)
y_proba_logreg = logreg.predict_proba(X_test)[:, 1]

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
logreg.fit(X_train, y_train)

logreg = LogisticRegression(max_iter=500)
logreg.fit(X_train, y_train)
y_pred_logreg = logreg.predict(X_test)
y_proba_logreg = logreg.predict_proba(X_test)[:,1]

rf = RandomForestClassifier(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:,1]

def metrics(y_true, y_pred, y_proba):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'AUC-ROC': roc_auc_score(y_true, y_proba),
        'ConfusionMatrix': confusion_matrix(y_true, y_pred)
    }
logreg_metrics = metrics(y_test, y_pred_logreg, y_proba_logreg)
rf_metrics = metrics(y_test, y_pred_rf, y_proba_rf)

logreg_metrics = metrics(y_test, y_pred_logreg, y_proba_logreg)

rf_metrics = metrics(y_test, y_pred_rf, y_proba_rf)

print("----Logistic Regression----")
print(logreg_metrics)
print("\n----Random Forest----")
print(rf_metrics)

at_risk_indices = np.argsort(y_proba_rf)[::-1][:10]
at_risk_probs = y_proba_rf[at_risk_indices]
print('Top at-risk employee indices:', at_risk_indices)
print('Corresponding probabilities:', at_risk_probs)


import streamlit as st
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# Assume X_train, X_test, y_train, y_test are loaded as per your workflow

def metrics(y_true, y_pred, y_proba):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
        'AUC-ROC': roc_auc_score(y_true, y_proba),
        'ConfusionMatrix': confusion_matrix(y_true, y_pred)
    }

st.title("HR Attrition Risk Prediction Dashboard")

model_choice = st.selectbox("Select Model", ["Logistic Regression", "Random Forest"])
if model_choice == "Logistic Regression":
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
else:
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

results = metrics(y_test, y_pred, y_proba)
st.write("### Evaluation Metrics")
for k, v in results.items():
    if k != 'ConfusionMatrix':
        st.write(f"{k}: {v}")
    else:
        st.write("Confusion Matrix:", v)

# Show top 10 at-risk employees
at_risk_indices = np.argsort(y_proba)[::-1][:10]
at_risk_probs = y_proba[at_risk_indices]
st.write("### Top 10 At-Risk Employees")
st.write("Indices:", at_risk_indices)
st.write("Probabilities:", at_risk_probs)
