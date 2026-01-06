import os
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.perceptron import Perceptron, get_logic_gate_data
from src.mlp_scratch import MLPScratch, get_xor_data
from src.ann_framework import train_framework_ann, get_iris_dataframe
from src.sales_prediction import generate_retail_data, train_sales_model
from src.heart_diagnosis import generate_heart_data, train_heart_model

st.set_page_config(page_title="JST Progressive Learning", layout="wide")

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Aplikasi Pembelajaran JST Progresif")
st.markdown("---")

menu = st.sidebar.selectbox("Pilih Level", [
    "Level 1: Basic Perceptron",
    "Level 2: MLP from Scratch",
    "Level 3: Modern ANN Framework",
    "Level 4: Prediksi Penjualan Retail",
    "Level 5: Diagnosis Penyakit Jantung"
])

if menu == "Level 1: Basic Perceptron":
    st.header("Level 1: Basic Perceptron (Linear Classifier)")
    
    st.subheader("📝 Penjelasan Kasus: Gerbang Logika")
    st.markdown("""
    **Kasus**: Bagaimana sebuah komputer bisa mempelajari nalar dasar seperti gerbang logika?
    
    Perceptron adalah model JST paling sederhana. Pada level ini, kita menantang Perceptron untuk mempelajari **Gerbang Logika** (AND, OR, NAND, NOR).
    - **Tujuan**: Menemukan garis pemisah (decision boundary) yang memisahkan input 0 dan 1.
    - **Karakteristik**: Masalah ini bersifat **Linear**, artinya satu garis lurus sudah cukup untuk memisahkan hasil '0' dan '1'.
    """)
    
    st.info("Perceptron adalah unit dasar JST yang hanya bisa memisahkan data yang linear.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        gate = st.selectbox("Pilih Gerbang Logika", ["AND", "OR", "NAND", "NOR"])
        lr = st.slider("Learning Rate", 0.01, 1.0, 0.1)
        epochs = st.slider("Max Epochs", 10, 200, 100)
        
        if st.button("Latih Perceptron"):
            X, y = get_logic_gate_data(gate)
            model = Perceptron(input_size=2, lr=lr, epochs=epochs)
            history = model.train(X, y)
            
            st.success(f"Selesai dalam {len(history)} epoch")
            st.write("Weights Akhir:", model.weights)
            
            # Show results table
            results = []
            for i in range(len(X)):
                pred = model.predict(X[i])
                results.append({"X1": X[i,0], "X2": X[i,1], "Target": y[i], "Prediction": pred})
            st.table(pd.DataFrame(results))

    with col2:
        if 'history' in locals():
            errors = [h['error'] for h in history]
            fig = px.line(x=range(len(errors)), y=errors, title="Training Error vs Epochs")
            fig.update_layout(xaxis_title="Epoch", yaxis_title="Total Error")
            st.plotly_chart(fig)

elif menu == "Level 2: MLP from Scratch":
    st.header("Level 2: MLP from Scratch (XOR Problem)")
    
    st.subheader("📝 Penjelasan Kasus: Dilema XOR")
    st.markdown("""
    **Kasus**: Mengapa Perceptron dasar gagal pada gerbang **XOR**?
    
    Gerbang XOR memberikan hasil '1' hanya jika inputnya berbeda (0,1 atau 1,0). Masalahnya, kita tidak bisa membuat satu garis lurus untuk memisahkan output XOR. Ini disebut masalah **Non-Linear**.
    
    - **Solusi**: Kita butuh **Hidden Layer** (lapisan tersembunyi).
    - **Algoritma**: Kita menggunakan **Backpropagation** untuk memperbaiki error dari belakang ke depan.
    - **Aktivasi**: Menggunakan fungsi **Sigmoid** untuk menangani nilai non-linear.
    """)
    
    st.info("Multi-Layer Perceptron menggunakan backpropagation untuk menyelesaikan masalah non-linear.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        hidden = st.slider("Hidden Units", 2, 10, 4)
        lr_mlp = st.slider("LR", 0.01, 1.0, 0.5)
        epochs_mlp = st.slider("Epochs", 500, 10000, 2000)
        
        if st.button("Latih MLP"):
            X, y = get_xor_data()
            model = MLPScratch(2, hidden, 1, lr=lr_mlp)
            history = model.train(X, y, epochs=epochs_mlp)
            
            # Prediction table
            preds = model.forward(X)
            results = []
            for i in range(len(X)):
                results.append({"X1": X[i,0], "X2": X[i,1], "Target": y[i,0], "Prediction": round(preds[i,0], 4)})
            st.table(pd.DataFrame(results))

    with col2:
        if 'history' in locals():
            loss = [h['loss'] for h in history]
            fig = px.line(x=[h['epoch'] for h in history], y=loss, title="Loss curve (XOR)")
            st.plotly_chart(fig)

elif menu == "Level 3: Modern ANN Framework":
    st.header("Level 3: Klasifikasi Iris dengan Framework")
    
    st.subheader("📝 Penjelasan Kasus: Klasifikasi Bunga Iris")
    st.markdown("""
    **Kasus**: Bisakah mesin membedakan jenis bunga berdasarkan ukuran fisiknya?
    
    Kita menggunakan dataset **Iris** yang legendaris, berisi 150 data bunga dengan 4 fitur:
    1. Panjang Sepal
    2. Lebar Sepal
    3. Panjang Petal
    4. Lebar Petal
    
    - **Tujuan**: Mengklasifikasikan bunga ke dalam 3 spesies (*Setosa, Versicolor, Virginica*).
    - **Metode**: Kita menggunakan library **Scikit-Learn** (`MLPClassifier`) yang sudah dioptimasi untuk menangani data tabular kompleks secara efisien.
    """)
    
    st.info("Menggunakan Scikit-Learn untuk dataset tabular.")
    
    df = get_iris_dataframe()
    st.dataframe(df.head())
    
    if st.button("Run Training"):
        model, acc, history, data = train_framework_ann()
        st.metric("Test Accuracy", f"{acc*100:.2f}%")
        
        fig = px.line(y=history, title="Training Loss (MLPClassifier)")
        st.plotly_chart(fig)

elif menu == "Level 4: Prediksi Penjualan Retail":
    st.header("Level 4: Prediksi Penjualan Produk Retail")
    
    st.subheader("📝 Penjelasan Kasus: Peramalan Penjualan")
    st.markdown("""
    **Kasus**: Sebuah perusahaan retail ingin memprediksi jumlah penjualan bulanan berdasarkan data historis 24 bulan.
    
    **Variabel Input**:
    - **X1**: Penjualan bulan sebelumnya (Auto-regressive).
    - **X2**: Biaya promosi (Juta Rupiah).
    - **X3**: Harga produk (Ribu Rupiah).
    - **X4**: Indeks musiman (Faktor eksternal).
    - **Y (Target)**: Penjualan bulan berjalan.
    
    **Tujuan**: Membangun model **MLP Regressor** untuk memprediksi nilai kontinu (jumlah penjualan), bukan sekadar klasifikasi kategori. Ini membantu perusahaan dalam optimasi stok dan budget promosi.
    """)
    
    df_sales = generate_retail_data()
    
    st.write("### 📊 Dataset Historis (24 Bulan)")
    st.dataframe(df_sales, width='stretch') 
    
    st.markdown("---")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Konfigurasi Model")
        h1 = st.number_input("Hidden Layer 1 Neurons", 10, 128, 64)
        h2 = st.number_input("Hidden Layer 2 Neurons", 5, 64, 32)
        lr_sales = st.slider("Learning Rate", 0.001, 0.1, 0.01, format="%.3f")
        epochs_sales = st.slider("Max Epochs", 100, 2000, 500)
        
        if st.button("Latih Model Prediksi"):
            with st.spinner("Melatih model..."):
                model_out, score, df_with_pred, sc = train_sales_model(df_sales, hidden_layers=(h1, h2), lr=lr_sales, epochs=epochs_sales)
                st.session_state['sales_results'] = (score, df_with_pred, model_out, sc)
                
    with col2:
        if 'sales_results' in st.session_state:
            score, df_res, trained_model, trained_scaler = st.session_state['sales_results']
            st.metric("Model R² Score (Akurasi Regresi)", f"{score:.4f}")
            
            # Plot Actual vs Predicted
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_res['Bulan'], y=df_res['Y_Sales'], name='Actual Sales', line=dict(color='blue', width=2)))
            fig.add_trace(go.Scatter(x=df_res['Bulan'], y=df_res['Prediction'], name='Predicted Sales', line=dict(color='red', dash='dash')))
            
            fig.update_layout(title="Perbandingan Penjualan Aktual vs Prediksi", xaxis_title="Bulan", yaxis_title="Jumlah Penjualan")
            st.plotly_chart(fig)
            
            st.success("Analisis: Garis merah (prediksi) berusaha mengikuti pola garis biru (aktual). Semakin dekat kedua garis, model semakin akurat.")

    st.markdown("---")
    if 'sales_results' in st.session_state:
        st.subheader("🚀 Prediksi Penjualan untuk Data Baru")
        st.info("Input data variabel di bawah ini untuk memprediksi angka penjualan menggunakan model yang telah dilatih.")
        
        c1, c2, c3, c4 = st.columns(4)
        with c1: in_x1 = st.number_input("Penjualan Bulan Sebelumnya", 0, 1000, 150)
        with c2: in_x2 = st.number_input("Biaya Promosi (Juta)", 0.0, 50.0, 10.0)
        with c3: in_x3 = st.number_input("Harga Produk (Ribu)", 10.0, 200.0, 60.0)
        with c4: in_x4 = st.number_input("Indeks Musiman", 0.5, 2.0, 1.1)
        
        if st.button("Hitung Prediksi Penjualan"):
            score, df_res, trained_model, trained_scaler = st.session_state['sales_results']
            
            # Prepare and Scale input data with Feature Names to avoid warnings
            new_data_df = pd.DataFrame([[in_x1, in_x2, in_x3, in_x4]], 
                                       columns=['X1_Prev_Sales', 'X2_Promo', 'X3_Price', 'X4_Seasonal'])
            new_data_scaled = trained_scaler.transform(new_data_df)
            
            # Predict
            pred_y = trained_model.predict(new_data_scaled)
            
            st.markdown(f"""
            <div style="background-color: #d4edda; padding: 20px; border-radius: 10px; border: 1px solid #c3e6cb; text-align: center;">
                <h2 style="color: #155724; margin:0;">Prediksi Penjualan</h2>
                <h1 style="color: #155724; font-size: 50px; margin: 10px 0;">{pred_y[0]:.2f}</h1>
                <p style="color: #155724; font-weight: bold;">Unit / Juta Rupiah</p>
            </div>
            """, unsafe_allow_html=True)

elif menu == "Level 5: Diagnosis Penyakit Jantung":
    st.header("Level 5: Sistem Diagnosis Penyakit Jantung")
    
    st.subheader("📝 Penjelasan Kasus: Klasifikasi Medis")
    st.markdown("""
    **Kasus**: Sebuah rumah sakit ingin membangun sistem untuk membantu dokter mendiagnosis penyakit jantung.
    
    **Variabel Input (Data Pasien)**:
    - **X1**: Usia (Tahun).
    - **X2**: Tekanan darah (mmHg).
    - **X3**: Kadar kolesterol (mg/dL).
    - **X4**: Detak jantung maksimum.
    - **X5**: Riwayat diabetes (0=Tidak, 1=Ya).
    - **X6**: Indeks massa tubuh (BMI).
    - **Y (Target)**: Status penyakit (0=Sehat, 1=Sakit).
    
    **Tujuan**: Menggunakan **MLP Classifier** dengan dataset 500 pasien untuk mendeteksi pola risiko kesehatan yang mengarah pada penyakit jantung. Ini adalah contoh klasifikasi biner pada data terstruktur.
    """)
    
    df_heart = generate_heart_data(n_samples=500)
    st.write("### 📋 Preview Dataset Pasien (Total 500 Record)")
    st.dataframe(df_heart.head(10))
    
    st.markdown("---")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Konfigurasi Saraf")
        h_heart = st.slider("Neurons in Hidden Layers", 16, 128, 64)
        lr_heart = st.slider("Learning Rate", 0.001, 0.05, 0.01, format="%.3f")
        
        if st.button("Jalankan Diagnosis Training"):
            with st.spinner("Menganalisis data medis..."):
                model, report, cm, data, sc_h = train_heart_model(df_heart, hidden_layers=(h_heart, h_heart), lr=lr_heart)
                st.session_state['heart_results'] = (report, cm, model, sc_h)
                
    with col2:
        if 'heart_results' in st.session_state:
            report, cm, trained_heart_model, trained_heart_scaler = st.session_state['heart_results']
            
            # Show Metrics
            m1, m2 = st.columns(2)
            m1.metric("Akurasi Model", f"{report['accuracy']*100:.2f}%")
            m2.metric("Precision (Sakit)", f"{report['1']['precision']*100:.2f}%")
            
            st.write("### 📉 Confusion Matrix")
            # Create Confusion Matrix Plot
            fig_cm = px.imshow(cm, 
                               labels=dict(x="Prediksi", y="Aktual", color="Jumlah"),
                               x=['Sehat', 'Sakit'],
                               y=['Sehat', 'Sakit'],
                               text_auto=True,
                               color_continuous_scale='Blues')
            st.plotly_chart(fig_cm)
            
            st.success("Model berhasil mempelajari pola dari 500 data pasien untuk melakukan diagnosis otomatis.")

    st.markdown("---")
    if 'heart_results' in st.session_state:
        st.subheader("🩺 Diagnosis Pasien Baru")
        st.info("Input parameter medis pasien di bawah ini untuk mendapatkan diagnosis instan.")
        
        c1, c2, c3 = st.columns(3)
        with c1: h_age = st.number_input("Usia", 1, 120, 45)
        with c2: h_bp = st.number_input("Tekanan Darah (mmHg)", 50, 250, 130)
        with c3: h_chol = st.number_input("Kolesterol (mg/dL)", 100, 600, 220)
        
        c4, c5, c6 = st.columns(3)
        with c4: h_max_hr = st.number_input("Detak Jantung Maks", 50, 220, 150)
        with c5: h_diab = st.selectbox("Riwayat Diabetes", [(0, "Tidak"), (1, "Ya")], format_func=lambda x: x[1])[0]
        with c6: h_bmi = st.number_input("BMI", 10.0, 60.0, 26.5)
        
        if st.button("Lakukan Diagnosis Medis"):
            report, cm, trained_heart_model, trained_heart_scaler = st.session_state['heart_results']
            
            # Prepare with feature names
            patient_df = pd.DataFrame([[h_age, h_bp, h_chol, h_max_hr, h_diab, h_bmi]], 
                                      columns=['X1_Age', 'X2_BP', 'X3_Chol', 'X4_Max_HR', 'X5_Diabetes', 'X6_BMI'])
            patient_scaled = trained_heart_scaler.transform(patient_df)
            
            # Predict
            diagnosis = trained_heart_model.predict(patient_scaled)[0]
            
            if diagnosis == 0:
                st.balloons()
                st.markdown("""
                <div style="background-color: #d4edda; padding: 25px; border-radius: 10px; border: 2px solid #c3e6cb; text-align: center;">
                    <h1 style="color: #155724; font-size: 40px; margin: 0;">SEHAT ✅</h1>
                    <p style="color: #155724; font-size: 18px; margin-top: 10px;">Pasien menunjukkan indikator kesehatan jantung yang baik berdasarkan pola data.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background-color: #f8d7da; padding: 25px; border-radius: 10px; border: 2px solid #f5c6cb; text-align: center;">
                    <h1 style="color: #721c24; font-size: 40px; margin: 0;">PERLU TINDAKAN ⚠️</h1>
                    <p style="color: #721c24; font-size: 18px; margin-top: 10px;">Terdeteksi risiko indikasi penyakit jantung. Disarankan konsultasi lebih lanjut dengan dokter.</p>
                </div>
                """, unsafe_allow_html=True)

