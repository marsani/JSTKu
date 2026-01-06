import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

def generate_heart_data(n_samples=500):
    """Generates 500+ records of dummy heart disease data."""
    np.random.seed(42)
    
    # X1: Usia (20 - 80)
    age = np.random.randint(20, 81, n_samples)
    
    # X2: Tekanan darah (90 - 180)
    bp = np.random.randint(90, 181, n_samples)
    
    # X3: Kolesterol (150 - 400)
    chol = np.random.randint(150, 401, n_samples)
    
    # X4: Detak jantung maksimum (100 - 200)
    max_hr = np.random.randint(100, 201, n_samples)
    
    # X5: Riwayat diabetes (0, 1)
    diabetes = np.random.randint(0, 2, n_samples)
    
    # X6: BMI (18 - 40)
    bmi = np.random.uniform(18, 40, n_samples)
    
    # Y: Status penyakit (Probability based on risk factors)
    # Risk score: 
    risk = (age/80 * 0.3) + (bp/180 * 0.3) + (chol/400 * 0.2) - (max_hr/200 * 0.1) + (diabetes * 0.2) + (bmi/40 * 0.2)
    # Binary: If risk > threshold + noise
    status = (risk + np.random.normal(0, 0.1, n_samples) > 0.8).astype(int)
    
    df = pd.DataFrame({
        'X1_Age': age,
        'X2_BP': bp,
        'X3_Chol': chol,
        'X4_Max_HR': max_hr,
        'X5_Diabetes': diabetes,
        'X6_BMI': bmi,
        'Y_Status': status
    })
    return df

def train_heart_model(df, hidden_layers=(64, 64), lr=0.01, epochs=500):
    X = df.drop('Y_Status', axis=1)
    y = df['Y_Status']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = MLPClassifier(hidden_layer_sizes=hidden_layers,
                          learning_rate_init=lr,
                          max_iter=epochs,
                          random_state=42)
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    
    return model, report, cm, (X_test, y_test), scaler
