"""
Titanic Survival Prediction - Machine Learning Classification
Author: Aditya Patel
"""

import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, roc_auc_score
)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


class TitanicClassifier:
    """
    Binary classification pipeline for Titanic survival prediction.
    
    Implements end-to-end ML workflow including data preprocessing,
    feature engineering, model training, and evaluation.
    """
    
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def load_data(self, filepath=None):
        """Load dataset from file or seaborn's built-in dataset."""
        if filepath:
            self.data = pd.read_csv(filepath)
        else:
            self.data = sns.load_dataset('titanic')
        self.data.columns = self.data.columns.str.lower()
        return self
    
    def preprocess(self):
        """Handle missing values and create derived features."""
        df = self.data.copy()
        
        # Impute missing values
        df['age'] = df.groupby(['pclass', 'sex'])['age'].transform(
            lambda x: x.fillna(x.median())
        )
        df['age'] = df['age'].fillna(df['age'].median())
        df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
        df['fare'] = df.groupby('pclass')['fare'].transform(
            lambda x: x.fillna(x.median())
        )
        
        # Feature engineering
        df['family_size'] = df['sibsp'] + df['parch'] + 1
        df['is_alone'] = (df['family_size'] == 1).astype(int)
        df['sex_encoded'] = (df['sex'] == 'male').astype(int)
        
        # One-hot encoding
        df = pd.concat([df, pd.get_dummies(df['embarked'], prefix='embarked')], axis=1)
        df = pd.concat([df, pd.get_dummies(df['pclass'], prefix='pclass')], axis=1)
        
        self.data = df
        return self
    
    def prepare_features(self, test_size=0.2):
        """Select features and split into train/test sets."""
        numeric_cols = ['age', 'fare', 'family_size', 'is_alone', 'pclass', 'sex_encoded']
        encoded_cols = [c for c in self.data.columns if c.startswith(('embarked_', 'pclass_'))]
        
        self.feature_names = [c for c in numeric_cols + encoded_cols if c in self.data.columns]
        
        X = self.data[self.feature_names].fillna(0)
        y = self.data['survived']
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
        )
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        return self
    
    def train(self):
        """Train logistic regression, random forest, and XGBoost models."""
        # Logistic Regression
        lr = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
        lr.fit(self.X_train_scaled, self.y_train)
        self.models['Logistic Regression'] = ('scaled', lr)
        
        # Random Forest
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_split=10,
            min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = ('raw', rf)
        
        # XGBoost
        xgb_clf = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE,
            use_label_encoder=False, eval_metric='logloss'
        )
        xgb_clf.fit(self.X_train, self.y_train)
        self.models['XGBoost'] = ('raw', xgb_clf)
        
        return self
    
    def evaluate(self):
        """Evaluate all models and return metrics DataFrame."""
        results = []
        
        for name, (data_type, model) in self.models.items():
            X_eval = self.X_test_scaled if data_type == 'scaled' else self.X_test
            
            y_pred = model.predict(X_eval)
            y_prob = model.predict_proba(X_eval)[:, 1]
            
            results.append({
                'Model': name,
                'Accuracy': round(accuracy_score(self.y_test, y_pred), 4),
                'Precision': round(precision_score(self.y_test, y_pred), 4),
                'Recall': round(recall_score(self.y_test, y_pred), 4),
                'F1': round(f1_score(self.y_test, y_pred), 4),
                'ROC-AUC': round(roc_auc_score(self.y_test, y_prob), 4)
            })
        
        return pd.DataFrame(results)
    
    def cross_validate(self, cv=5):
        """Perform k-fold cross-validation for each model."""
        X_full = pd.concat([self.X_train, self.X_test])
        y_full = pd.concat([self.y_train, self.y_test])
        
        cv_results = []
        for name, (data_type, model) in self.models.items():
            X_cv = self.scaler.fit_transform(X_full) if data_type == 'scaled' else X_full
            scores = cross_val_score(model, X_cv, y_full, cv=cv, scoring='f1')
            cv_results.append({
                'Model': name,
                'CV_Mean': round(scores.mean(), 4),
                'CV_Std': round(scores.std(), 4)
            })
        
        return pd.DataFrame(cv_results)
    
    def get_feature_importance(self):
        """Return feature importance from XGBoost model."""
        _, model = self.models['XGBoost']
        importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        return importance
    
    def get_confusion_matrix(self, model_name='XGBoost'):
        """Return confusion matrix for specified model."""
        data_type, model = self.models[model_name]
        X_eval = self.X_test_scaled if data_type == 'scaled' else self.X_test
        y_pred = model.predict(X_eval)
        return confusion_matrix(self.y_test, y_pred)
    
    def tune_xgboost(self, param_grid=None):
        """Hyperparameter tuning for XGBoost using GridSearchCV."""
        if param_grid is None:
            param_grid = {
                'max_depth': [3, 4, 5],
                'learning_rate': [0.05, 0.1],
                'n_estimators': [50, 100],
                'subsample': [0.8, 0.9]
            }
        
        xgb_clf = xgb.XGBClassifier(
            random_state=RANDOM_STATE, use_label_encoder=False, eval_metric='logloss'
        )
        
        grid_search = GridSearchCV(xgb_clf, param_grid, cv=3, scoring='f1', n_jobs=-1)
        grid_search.fit(self.X_train, self.y_train)
        
        self.models['XGBoost (Tuned)'] = ('raw', grid_search.best_estimator_)
        return grid_search.best_params_, grid_search.best_score_


def main():
    """Run the complete classification pipeline."""
    print("=" * 60)
    print("  TITANIC SURVIVAL PREDICTION")
    print("  Binary Classification with Ensemble Methods")
    print("=" * 60)
    
    # Initialize and run pipeline
    clf = TitanicClassifier()
    clf.load_data().preprocess().prepare_features().train()
    
    # Display results
    print(f"\nDataset: {len(clf.data)} samples | Features: {len(clf.feature_names)}")
    print(f"Train: {len(clf.X_train)} | Test: {len(clf.X_test)}")
    
    print("\n[Model Performance]")
    print(clf.evaluate().to_string(index=False))
    
    print("\n[Cross-Validation (5-Fold)]")
    print(clf.cross_validate().to_string(index=False))
    
    print("\n[Feature Importance - Top 5]")
    print(clf.get_feature_importance().head().to_string(index=False))
    
    print("\n[Confusion Matrix - XGBoost]")
    cm = clf.get_confusion_matrix()
    print(f"  TN: {cm[0,0]}  FP: {cm[0,1]}")
    print(f"  FN: {cm[1,0]}  TP: {cm[1,1]}")
    
    print("\n" + "=" * 60)
    print("  Pipeline Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
