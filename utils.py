import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler as s
from sklearn.model_selection import train_test_split as tts
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix
)


def load_and_preprocess():
    jobs_df = pd.read_csv('fake_job_postings.csv')

    unneeded_labels = np.array(['job_id', 'location', 'department', 'title', 'function'])

    jobs_df = jobs_df.drop(unneeded_labels, axis=1)

    text_features = np.array(['description', 'company_profile', 'requirements', 'benefits'])

    for col in text_features:
        jobs_df[col] = jobs_df[col].str.len()
        jobs_df[col] = jobs_df[col].fillna(0)
    
    categorical_features = np.array(['employment_type', 'required_education', 'required_experience'])

    for col in categorical_features:
        jobs_df[col] = jobs_df[col].fillna('Unknown')
    
    jobs_df = pd.get_dummies(jobs_df, columns=categorical_features)

    null_indicator_features = np.array(['industry', 'salary_range'])

    for col in null_indicator_features:
        jobs_df[col] = jobs_df[col].isnull().astype(int)

    X = jobs_df.drop('fraudulent', axis=1)
    y = jobs_df['fraudulent']

    X_trn, X_tst, y_trn, y_tst = tts(X, y, train_size=.8, stratify=y, random_state=42)

    scaler = s()

    X_trn = scaler.fit_transform(X_trn)
    X_tst = scaler.transform(X_tst)

    return X_trn, X_tst, y_trn, y_tst


def plot_confusion_matrix(
    y: np.ndarray, 
    y_hat: np.ndarray, 
) -> pd.DataFrame:
    
    cfm = confusion_matrix(y_true=y, y_pred=y_hat)    
    
    labels = ['Legitimate', 'Fraudulent']
        
    columns, index = labels, labels
    fig, ax = plt.subplots()  
    cfm_df = pd.DataFrame(cfm, index=index, columns=columns)
    sns.heatmap(cfm_df, annot=True, fmt='g', ax=ax)
    plt.show()
    return cfm_df


