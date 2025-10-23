import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import itertools

# Function to return the most frequent value in the data, for majority voting
def mode(arr):
    values, counts = np.unique(arr, axis=0, return_counts=True)
    return values[np.argmax(counts, axis=0)]

# Loading and splitting the dataset
df = pd.read_csv("train.csv")
print(f"Dataset shape: {df.shape}")
print(f"Dataset Head:\n{df.head()}")

X = df.drop('label', axis=1)
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Taking a subset of the data for training and testing: Using only 200 samples
X_train, y_train = X_train[:140], y_train[:140] # 70% training data
X_test, y_test = X_test[:60], y_test[:60] # 30% testing data

# Getting user inputs with default values for ensemble parameters
n_estimators = int(input("Enter number of ensemble estimators [default=10]: ") or 10)
n_neighbors = int(input("Enter n_neighbors for KNN [default=20]: ") or 20)
max_depth = int(input("Enter max_depth for DecisionTree [default=10]: ") or 10)
min_split = int(input("Enter min_samples_split for DecisionTree [default=18]: ") or 18)
# svc_C = float(input("Enter C for SVC [default=1.0, should be positive], " \
# "trade-off between achieving a low error on the training data and maximizing the margin between classes.: ") or 1.0)

# Defining base learners for the ensemble
base_learners = [
    (DecisionTreeClassifier, {'max_depth': max_depth, 'random_state': 42}),
    (LogisticRegression, {'max_iter':1000,'solver':'liblinear', 'random_state': 42}),  
    (KNeighborsClassifier, {'n_neighbors': n_neighbors}),
    (SVC, {'kernel': 'linear', 'random_state': 42})
]

# A class to represent a heterogeneous ensemble using bootstrap aggregation
class BootstrapAggregation:
    def __init__(self, n_estimators, base_learners):
        self.n_estimators = n_estimators
        self.base_learners = base_learners
        self.models = []

    # Creating a bootstrap sample from the training data
    def _bootstrap_sample(self, X, y):
        indices = np.random.choice(len(X), size=len(X), replace=True)
        return X.iloc[indices], y.iloc[indices]

    # Training the ensemble with bootstrap samples
    def fit(self, X, y):
        trained_models = []
        for _ in range(self.n_estimators):
            learner_class, params = self.base_learners[np.random.choice(len(self.base_learners))]
            X_sample, y_sample = self._bootstrap_sample(X, y)
            
            # Scaling the data for Logistic Regression and Support Vector Machine (SVM)
            scaler = StandardScaler() if learner_class in [LogisticRegression, SVC] else None
            X_scaled = scaler.fit_transform(X_sample) if scaler else X_sample
            
            model = learner_class(**params)
            model.fit(X_scaled, y_sample)
            trained_models.append(model)
            self.models.append((model, scaler))
        print(f"\nTrained {self.n_estimators} models.")
        print(f"\nBase learners trained with bootstrap aggregation are : {[model.__class__.__name__ for model in trained_models]}\n")

    # Predicting using majority voting across all models
    def predict(self, X):
        predictions = []
        for model, scaler in self.models:
            X_input = scaler.transform(X) if scaler else X
            predictions.append(model.predict(X_input))
        return mode(np.array(predictions))

# Training and predicting with ensemble learning
ensemble = BootstrapAggregation(n_estimators, base_learners)
ensemble.fit(X_train, y_train)
y_pred_ensemble = ensemble.predict(X_test)

# Evaluating base learners and ensemble learners
results = []
for learner_class, params in base_learners:
    # Scaling the data for Logistic Regression and Support Vector Machine (SVM)
    scaler = StandardScaler() if learner_class in [LogisticRegression, SVC] else None
    X_tr, X_te = (scaler.fit_transform(X_train), scaler.transform(X_test)) if scaler else (X_train, X_test)
    
    model = learner_class(**params)
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    
    # Computing accuracy and precision for each base learner
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    results.append({'Model': learner_class.__name__, 'Accuracy': acc, 'Precision': prec})
    print(f"{learner_class.__name__}: Accuracy={acc:.4f}, Precision={prec:.4f}")

# Computing ensemble metrics
ensemble_acc = accuracy_score(y_test, y_pred_ensemble)
ensemble_prec = precision_score(y_test, y_pred_ensemble, average='macro', zero_division=0)
results.append({'Model': 'Ensemble', 'Accuracy': ensemble_acc, 'Precision': ensemble_prec})
print(f"\nEnsemble: Accuracy={ensemble_acc:.4f}, Precision={ensemble_prec:.4f}")

# Plotting accuracy comparison for base learners and ensemble
plt.figure(figsize=(8, 5))
plt.bar([r['Model'] for r in results], [r['Accuracy'] for r in results], color='skyblue')
plt.ylabel('Accuracy')
plt.title('Base Learners vs Ensemble Accuracy')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Computing diversity metrics for model predictions
def compute_diversity_metrics(predictions):
    models = list(predictions.keys())
    diversity = []
    
    # Calculating pairwise diversity metrics
    for m1, m2 in itertools.combinations(models, 2):

        p1, p2 = predictions[m1], predictions[m2]

        # Calculating agreement, and Pearson correlation
        agree = np.mean(p1 == p2)
        # Using numpy to calculate Pearson correlation coefficient
        rho = np.corrcoef(p1, p2)[0, 1]
        
        diversity.append({
            'Model 1': m1, 'Model 2': m2,
            'Disagreement': 1 - agree, 'Pearson': rho
        })
    return pd.DataFrame(diversity)

# Collecting predictions for diversity metrics
predictions = {}
for learner_class, params in base_learners:
    # Scaling the data for Logistic Regression and Support Vector Machine (SVM)
    scaler = StandardScaler() if learner_class in [LogisticRegression, SVC] else None
    X_tr, X_te = (scaler.fit_transform(X_train), scaler.transform(X_test)) if scaler else (X_train, X_test)
    
    model = learner_class(**params)
    model.fit(X_tr, y_train)
    predictions[learner_class.__name__] = model.predict(X_te)
predictions['Ensemble'] = y_pred_ensemble

# Displaying diversity metrics for pairwise model comparisons
diversity_df = compute_diversity_metrics(predictions)
print("\nDiversity Metrics (pairwise):")
print(diversity_df)

# Plotting Pearson correlation heatmap for model predictions
pivot_corr = diversity_df.pivot(index='Model 1', columns='Model 2', values='Pearson')
plt.figure(figsize=(6, 5))
sns.heatmap(pivot_corr, annot=True, cmap='coolwarm', center=0)
plt.title('Pearson Correlation Between Classifiers')
plt.show()