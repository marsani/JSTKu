from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

def train_framework_ann(hidden_layers=(100,), lr=0.001, epochs=200):
    iris = load_iris()
    X, y = iris.data, iris.target
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    clf = MLPClassifier(hidden_layer_sizes=hidden_layers, 
                        learning_rate_init=lr, 
                        max_iter=epochs, 
                        random_state=42)
    
    clf.fit(X_train, y_train)
    
    accuracy = clf.score(X_test, y_test)
    loss_history = clf.loss_curve_
    
    return clf, accuracy, loss_history, (X_test, y_test)

def get_iris_dataframe():
    iris = load_iris()
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['target'] = iris.target
    df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    return df
