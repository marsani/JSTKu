import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def generate_retail_data():
    """Generates 24 months of dummy retail sales data."""
    np.random.seed(42)
    months = np.arange(1, 25)
    
    # X2: Biaya promosi (juta rupiah) - range 5-15
    promo = np.random.uniform(5, 15, 24)
    
    # X3: Harga produk (ribu rupiah) - range 50-70
    price = np.random.uniform(50, 70, 24)
    
    # X4: Indeks musiman (1.0 - 1.5) - sinusoidal
    seasonal = 1.0 + 0.25 * np.sin(2 * np.pi * months / 12) + np.random.normal(0, 0.05, 24)
    
    # Generate Y (Sales) based on variables with some noise
    # Base sales + effect of promo - effect of price + seasonal effect
    sales = []
    prev_sale = 100 # Initial sales for month 0
    for i in range(24):
        # Formula: 0.5*prev + 3*promo - 0.5*price + 20*seasonal + noise
        current_sale = (0.5 * prev_sale) + (3 * promo[i]) - (0.2 * price[i]) + (30 * seasonal[i]) + np.random.normal(0, 5)
        sales.append(current_sale)
        prev_sale = current_sale
        
    # X1: Penjualan bulan sebelumnya
    sales_prev = [100] + sales[:-1]
    
    df = pd.DataFrame({
        'Bulan': months,
        'X1_Prev_Sales': sales_prev,
        'X2_Promo': promo,
        'X3_Price': price,
        'X4_Seasonal': seasonal,
        'Y_Sales': sales
    })
    return df

def train_sales_model(df, hidden_layers=(64, 32), lr=0.01, epochs=500):
    X = df[['X1_Prev_Sales', 'X2_Promo', 'X3_Price', 'X4_Seasonal']]
    y = df['Y_Sales']
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # We use all data for visualization in this case study, but split for metric
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    model = MLPRegressor(hidden_layer_sizes=hidden_layers,
                         learning_rate_init=lr,
                         max_iter=epochs,
                         random_state=42,
                         solver='adam')
    
    model.fit(X_train, y_train)
    
    # Predictions for the whole set for visualization
    df['Prediction'] = model.predict(X_scaled)
    
    accuracy_score = model.score(X_test, y_test) # R2 Score
    return model, accuracy_score, df, scaler
