import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model pipeline
try:
    model = joblib.load('model_xgb_loan_approval.pkl')
except FileNotFoundError:
    st.error("Model file 'model_xgb_loan_approval.pkl' not found. Please make sure the model file is in the same directory.")
    st.stop()

st.set_page_config(page_title="Prediksi Persetujuan Pinjaman", page_icon="💰", layout="wide")

st.title('💰 Prediksi Persetujuan Pinjaman')

st.write("Masukkan informasi di bawah ini untuk memprediksi apakah pinjaman akan disetujui.")



def user_input_features():

    # Categorical feature options

    home_ownership_options = ['RENT', 'OWN', 'MORTGAGE', 'OTHER']

    loan_intent_options = ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'DEBTCONSOLIDATION', 'HOMEIMPROVEMENT']

    loan_grade_options = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

    default_options = ['No', 'Yes']

    education_options = ['Master', 'High School', 'Bachelor', 'Associate', 'Doctorate']

    gender_display_options = ['Male', 'Female']

    gender_value_map = {'Male': 'male', 'Female': 'female'}



    st.header('Detail Peminjam')

    col_p1, col_p2, col_p3 = st.columns(3)

    with col_p1:

        person_age = st.number_input('Umur', min_value=18, max_value=100, value=25)

        person_income = st.number_input('Pendapatan Tahunan ($)', min_value=0, value=50000, step=1000)

    with col_p2:

        selected_gender_display = st.selectbox('Jenis Kelamin', options=gender_display_options)

        person_gender = gender_value_map[selected_gender_display]

        person_education = st.selectbox('Pendidikan', options=education_options)

    with col_p3:

        person_emp_exp = st.number_input('Pengalaman Kerja (Tahun)', min_value=0, max_value=50, value=5)

        credit_score = st.number_input('Skor Kredit', min_value=300, max_value=850, value=650)

        person_home_ownership = st.selectbox('Kepemilikan Rumah', options=home_ownership_options)



    st.header('Detail Pinjaman')

    col_l1, col_l2, col_l3 = st.columns(3)

    with col_l1:

        loan_amnt = st.number_input('Jumlah Pinjaman ($)', min_value=500, value=10000, step=500)

        loan_int_rate = st.number_input('Tingkat Bunga Pinjaman (%)', min_value=0.0, value=10.0, step=0.1, format="%.2f")

    with col_l2:

        loan_intent = st.selectbox('Tujuan Pinjaman', options=loan_intent_options)

        loan_grade = st.selectbox('Grade Pinjaman', options=loan_grade_options)

    with col_l3:

        loan_percent_income = st.number_input('Rasio Pinjaman dari Pendapatan', min_value=0.0, max_value=1.0, value=0.2, step=0.01, format="%.2f")

        cb_person_cred_hist_length = st.number_input('Lama Sejarah Kredit (Tahun)', min_value=0, max_value=30, value=5)

        previous_loan_defaults_on_file = st.selectbox('Pernah Gagal Bayar?', options=default_options)



    data = {

        'person_age': person_age,

        'person_income': person_income,

        'person_home_ownership': person_home_ownership,

        'person_emp_exp': person_emp_exp,

        'loan_intent': loan_intent,

        'loan_grade': loan_grade,

        'loan_amnt': loan_amnt,

        'loan_int_rate': loan_int_rate,

        'loan_percent_income': loan_percent_income,

        'cb_person_cred_hist_length': cb_person_cred_hist_length,

        'person_education': person_education,

        'credit_score': credit_score,

        'previous_loan_defaults_on_file': previous_loan_defaults_on_file,

        'person_gender': person_gender,

    }

    features = pd.DataFrame(data, index=[0])

    return features



input_df = user_input_features()



if st.button('🔮 Prediksi Sekarang'):

    try:

        # Make prediction

        prediction = model.predict(input_df)

        prediction_proba = model.predict_proba(input_df)



        st.header('Hasil Prediksi')

        prob_approval = prediction_proba[0][1]

        if prediction[0] == 1:
            st.success('**SELAMAT! Pinjaman Anda KEMUNGKINAN BESAR DISETUJUI.**', icon="✅")
        else:
            st.error('**MAAF! Pinjaman Anda KEMUNGKINAN BESAR DITOLAK.**', icon="❌")

        st.subheader('Probabilitas Persetujuan Pinjaman:')
        st.progress(float(prob_approval))
        st.markdown(f"<h2 style='text-align: center; color: {'green' if prob_approval > 0.5 else 'red'};'>{prob_approval*100:.2f}%</h2>", unsafe_allow_html=True)

        st.info("Penafian: Prediksi ini dibuat oleh model Machine Learning dan tidak menjamin hasil di dunia nyata. Keputusan akhir tetap ada pada lembaga pemberi pinjaman.", icon="ℹ️")

    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")
        st.error("Ini mungkin disebabkan oleh ketidakcocokan antara input dan data yang digunakan untuk melatih model. Pastikan file model 'model_xgb_loan_approval.pkl' sesuai.")
