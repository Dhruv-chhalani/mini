
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

def train_model(data_path, model_name):
    # Load data
    df = pd.read_csv(data_path)

    # Define features and target
    X = df.drop('fire_type', axis=1)
    y = df['fire_type']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model with GridSearchCV
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
    grid_search.fit(X_train_scaled, y_train)

    # Best model
    best_rf = grid_search.best_estimator_

    # Predictions
    y_pred = best_rf.predict(X_test_scaled)

    # Evaluation
    print(f"Model: {model_name}")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=best_rf.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=best_rf.classes_, yticklabels=best_rf.classes_)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(f'confusion_matrix_{model_name}.png')
    print(f"Saved confusion_matrix_{model_name}.png")

    # Feature Importance
    feature_importances = pd.Series(best_rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feature_importances, y=feature_importances.index)
    plt.title(f'Feature Importance - {model_name}')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.savefig(f'feature_importance_{model_name}.png')
    print(f"Saved feature_importance_{model_name}.png")

    # Save model and scaler
    with open(f'{model_name}.pkl', 'wb') as f:
        pickle.dump(best_rf, f)
    with open(f'{model_name}_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Saved {model_name}.pkl and {model_name}_scaler.pkl")

# Train on imbalanced data
train_model('fire_data_imbalanced.csv', 'original_model')

# Train on balanced data
train_model('fire_data_balanced.csv', 'balanced_model')
