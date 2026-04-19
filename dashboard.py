import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import warnings

warnings.filterwarnings('ignore')

# Confg page
st.set_page_config(
    page_title="Prediksi Status Mahasiswa Jaya Jaya Institut",
    layout="wide",
)

# Cust css
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Google+Sans:ital,opsz,wght@0,17..18,400..700;1,17..18,400..700&family=Montserrat:ital,wght@0,100..900;1,100..900&display=swap');

html, body, [class*="css"] { font-family: 'Montserrat', sans-serif; }

.main-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.4rem;
    background: linear-gradient(135deg, #f97316 0%, #ef4444 50%, #a855f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 4px;
    text-align: center;
}
.sub-title {
    font-family: 'Montserrat', sans-serif;
    font-weight: 300;
    font-size: 1.1rem;
    color: #94a3b8;
    margin-bottom: 30px;
    text-align: center;
}
.section-header {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1.2rem;
    color: #f1f5f9;
    border-left: 4px solid #f97316;
    padding-left: 10px;
    margin: 20px 0 12px 0;
}
.pred-box {
    border-radius: 14px;
    padding: 30px;
    text-align: center;
    margin: 20px 0;
}
</style>
""", unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_models():
    model  = joblib.load('model/student_dropout_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    le     = joblib.load('model/label_encoder.pkl')
    return model, scaler, le

try:
    model, scaler, le = load_models()
    FEATURE_COLS = list(scaler.feature_names_in_)
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan folder 'model' berisi file .pkl yang diperlukan. Error: {e}")
    st.stop()

# Mapping Data Kategorik 
MARITAL_MAP = {'Single':1,'Married':2,'Widower':3,'Divorced':4,'Facto Union':5,'Legally Separated':6}
APP_MODE_MAP = {
    '1st phase - general contingent':1,'Ordinance No. 612/93':2,
    '1st phase - special contingent (Azores Island)':5,
    'Ordinance No. 533-A/99, item b2) (Different Plan)':7,
    'Ordinance No. 533-A/99, item b3 (Other Institution)':10,
    'Ordinance No. 854-B/99':15,'International student (bachelor)':16,
    '1st phase - special contingent (Madeira Island)':17,
    '2nd phase - general contingent':18,'3rd phase - general contingent':26,
    'Holders of other higher courses':27,'Transfer':43,
    'Change of course':44,'Technological specialization diploma holders':51,
    'Change of institution/course':53,'Short cycle diploma holders':57,
    'Change of institution/course (International)':58,'Over 23 years old':39,
}
COURSE_MAP = {
    'Biofuel Production':33,'Animation and Multimedia':171,'Social Service (evening)':8014,
    'Agronomy':9003,'Communication Design':9070,'Veterinary Nursing':9085,
    'Informatics Engineering':9119,'Equinculture':9130,'Management':9147,
    'Social Service':9238,'Tourism':9254,'Nursing':9500,
    'Oral Hygiene':9556,'Advertising and Marketing':9670,'Journalism':9773,
    'Basic Education':9853,'Management (evening)':9991,
}
ATTEND_MAP = {'Daytime':1,'Evening':0}
PREV_QUAL_MAP = {
    'Secondary education':1,'Higher education - bachelor\'s degree':2,
    'Higher education - degree':3,'Higher education - master\'s':4,
    'Higher education - doctorate':5,'Frequency of higher education':6,
    '12th year of schooling - not completed':9,'11th year of schooling - not completed':10,
    'Other - 11th year of schooling':12,'10th year of schooling':14,
    '10th year of schooling - not completed':15,
    'Basic education 3rd cycle (9th/10th/11th year) or equiv.':19,
    'Basic education 2nd cycle (6th/7th/8th year) or equiv.':38,
    'Technological specialization course':39,
    'Higher education - degree (1st cycle)':40,
    'Professional higher technical course':42,
    'Higher education - master (2nd cycle)':43,
}
NATIONALITY_MAP = {
    'Portuguese':1,'German':2,'Spanish':6,'Italian':11,'Dutch':13,
    'English':14,'Lithuanian':17,'Romanian':21,'Moldova (Republic of)':22,
    'Mexican':24,'Ukrainian':25,'Russian':26,'Cuban':32,'Colombian':41,
    'Brazilian':62,'Santomean':100,'Guinean':101,'Angolan':103,'Mozambican':105,
    'Turkish':108,'Cape Verdean':109,
}
GENDER_MAP = {'Male':1,'Female':0}

MOM_QUAL_MAP = {
    'Secondary Education - 12th Year of Schooling or Eq.': 1, 'Higher Education - Bachelor\'s Degree': 2,
    'Higher Education - Degree': 3, 'Higher Education - Master\'s': 4, 'Higher Education - Doctorate': 5,
    'Frequency of Higher Education': 6, '12th Year of Schooling - Not Completed': 9,
    '11th Year of Schooling - Not Completed': 10, '7th Year (Old)': 11, 'Other - 11th Year of Schooling': 12,
    '10th Year of Schooling': 14, 'General commerce course': 18,
    'Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.': 19, 'Technical-professional course': 22,
    '7th year of schooling': 26, '2nd cycle of the general high school course': 27,
    '9th Year of Schooling - Not Completed': 29, '8th year of schooling': 30, 'Unknown': 34,
    'Can\'t read or write': 35, 'Can read without having a 4th year of schooling': 36,
    'Basic education 1st cycle (4th/5th year) or equiv.': 37, 'Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.': 38,
    'Technological specialization course': 39, 'Higher education - degree (1st cycle)': 40,
    'Specialized higher studies course': 41, 'Professional higher technical course': 42,
    'Higher Education - Master (2nd cycle)': 43, 'Higher Education - Doctorate (3rd cycle)': 44
}

DAD_QUAL_MAP = {
    'Secondary Education - 12th Year of Schooling or Eq.': 1, 'Higher Education - Bachelor\'s Degree': 2,
    'Higher Education - Degree': 3, 'Higher Education - Master\'s': 4, 'Higher Education - Doctorate': 5,
    'Frequency of Higher Education': 6, '12th Year of Schooling - Not Completed': 9,
    '11th Year of Schooling - Not Completed': 10, '7th Year (Old)': 11, 'Other - 11th Year of Schooling': 12,
    '2nd year complementary high school course': 13, '10th Year of Schooling': 14, 'General commerce course': 18,
    'Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.': 19, 'Complementary High School Course': 20,
    'Technical-professional course': 22, 'Complementary High School Course - not concluded': 25,
    '7th year of schooling': 26, '2nd cycle of the general high school course': 27,
    '9th Year of Schooling - Not Completed': 29, '8th year of schooling': 30,
    'General Course of Administration and Commerce': 31, 'Supplementary Accounting and Administration': 33,
    'Unknown': 34, 'Can\'t read or write': 35, 'Can read without having a 4th year of schooling': 36,
    'Basic education 1st cycle (4th/5th year) or equiv.': 37, 'Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.': 38,
    'Technological specialization course': 39, 'Higher education - degree (1st cycle)': 40,
    'Specialized higher studies course': 41, 'Professional higher technical course': 42,
    'Higher Education - Master (2nd cycle)': 43, 'Higher Education - Doctorate (3rd cycle)': 44
}

MOM_OCC_MAP = {
    'Student': 0, 'Representatives of the Legislative Power and Executive Bodies, Directors, Directors and Executive Managers': 1,
    'Specialists in Intellectual and Scientific Activities': 2, 'Intermediate Level Technicians and Professions': 3,
    'Administrative staff': 4, 'Personal Services, Security and Safety Workers and Sellers': 5,
    'Farmers and Skilled Workers in Agriculture, Fisheries and Forestry': 6, 'Skilled Workers in Industry, Construction and Craftsmen': 7,
    'Installation and Machine Operators and Assembly Workers': 8, 'Unskilled Workers': 9, 'Armed Forces Professions': 10,
    'Other Situation': 90, '(blank)': 99, 'Health professionals': 122, 'teachers': 123,
    'Specialists in information and communication technologies (ICT)': 125, 'Intermediate level science and engineering technicians and professions': 131,
    'Technicians and professionals, of intermediate level of health': 132, 'Intermediate level technicians from legal, social, sports, cultural and similar services': 134,
    'Office workers, secretaries in general and data processing operators': 141, 'Data, accounting, statistical, financial services and registry-related operators': 143,
    'Other administrative support staff': 144, 'personal service workers': 151, 'sellers': 152, 'Personal care workers and the like': 153,
    'Skilled construction workers and the like, except electricians': 171, 'Skilled workers in printing, precision instrument manufacturing, jewelers, artisans and the like': 173,
    'Workers in food processing, woodworking, clothing and other industries and crafts': 175, 'cleaning workers': 191,
    'Unskilled workers in agriculture, animal production, fisheries and forestry': 192, 'Unskilled workers in extractive industry, construction, manufacturing and transport': 193,
    'Meal preparation assistants': 194
}

DAD_OCC_MAP = {
    'Student': 0, 'Representatives of the Legislative Power and Executive Bodies, Directors, Directors and Executive Managers': 1,
    'Specialists in Intellectual and Scientific Activities': 2, 'Intermediate Level Technicians and Professions': 3,
    'Administrative staff': 4, 'Personal Services, Security and Safety Workers and Sellers': 5,
    'Farmers and Skilled Workers in Agriculture, Fisheries and Forestry': 6, 'Skilled Workers in Industry, Construction and Craftsmen': 7,
    'Installation and Machine Operators and Assembly Workers': 8, 'Unskilled Workers': 9, 'Armed Forces Professions': 10,
    'Other Situation': 90, '(blank)': 99, 'Armed Forces Officers': 101, 'Armed Forces Sergeants': 102, 'Other Armed Forces personnel': 103,
    'Directors of administrative and commercial services': 112, 'Hotel, catering, trade and other services directors': 114,
    'Specialists in the physical sciences, mathematics, engineering and related techniques': 121, 'Health professionals': 122, 'teachers': 123,
    'Specialists in finance, accounting, administrative organization, public and commercial relations': 124, 'Intermediate level science and engineering technicians and professions': 131,
    'Technicians and professionals, of intermediate level of health': 132, 'Intermediate level technicians from legal, social, sports, cultural and similar services': 134,
    'Information and communication technology technicians': 135, 'Office workers, secretaries in general and data processing operators': 141,
    'Data, accounting, statistical, financial services and registry-related operators': 143, 'Other administrative support staff': 144,
    'personal service workers': 151, 'sellers': 152, 'Personal care workers and the like': 153, 'Protection and security services personnel': 154,
    'Market-oriented farmers and skilled agricultural and animal production workers': 161, 'Farmers, livestock keepers, fishermen, hunters and gatherers, subsistence': 163,
    'Skilled construction workers and the like, except electricians': 171, 'Skilled workers in metallurgy, metalworking and similar': 172,
    'Skilled workers in electricity and electronics': 174, 'Workers in food processing, woodworking, clothing and other industries and crafts': 175,
    'Fixed plant and machine operators': 181, 'assembly workers': 182, 'Vehicle drivers and mobile equipment operators': 183,
    'Unskilled workers in agriculture, animal production, fisheries and forestry': 192, 'Unskilled workers in extractive industry, construction, manufacturing and transport': 193,
    'Meal preparation assistants': 194, 'Street vendors (except food) and street service providers': 195
}



def encode_row(row_dict):
    d = row_dict.copy()
    d['Marital_status'] = MARITAL_MAP.get(d['Marital_status'], 1)
    d['Application_mode'] = APP_MODE_MAP.get(d['Application_mode'], 1)
    d['Course'] = COURSE_MAP.get(d['Course'], 9147)
    d['Daytime_evening_attendance'] = ATTEND_MAP.get(d['Daytime_evening_attendance'], 1)
    d['Previous_qualification'] = PREV_QUAL_MAP.get(d['Previous_qualification'], 1)
    d['Nacionality'] = NATIONALITY_MAP.get(d['Nacionality'], 1)
    d['Gender'] = GENDER_MAP.get(d['Gender'], 1)
    d['Mothers_qualification'] = MOM_QUAL_MAP.get(d['Mothers_qualification'], 19)
    d['Fathers_qualification'] = DAD_QUAL_MAP.get(d['Fathers_qualification'], 19)
    d['Mothers_occupation']  = MOM_OCC_MAP.get(d['Mothers_occupation'], 5)
    d['Fathers_occupation']  = DAD_OCC_MAP.get(d['Fathers_occupation'], 9)
    
    return d

# UI
st.markdown('<p class="main-title">Prediksi Status Mahasiswa</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Input data mahasiswa di bawah ini untuk melihat hasil prediksi</p>', unsafe_allow_html=True)

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<p class="section-header">Data Pribadi</p>', unsafe_allow_html=True)
        marital   = st.selectbox("Status Pernikahan", list(MARITAL_MAP.keys()))
        gender    = st.selectbox("Jenis Kelamin", list(GENDER_MAP.keys()))
        age       = st.number_input("Usia Saat Mendaftar", 17, 70, 20)
        displaced = st.selectbox("Apakah Merupakan Mahasiswa Terlantar?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        special   = st.selectbox("Kebutuhan Khusus?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        intl      = st.selectbox("Mahasiswa Internasional?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")

    with col2:
        st.markdown('<p class="section-header">Akademik & Pendaftaran</p>', unsafe_allow_html=True)
        app_mode  = st.selectbox("Mode Pendaftaran", list(APP_MODE_MAP.keys()))
        app_order = st.number_input("Urutan Pilihan (1-9)", 1, 9, 1)
        course    = st.selectbox("Program Studi", list(COURSE_MAP.keys()))
        attend    = st.selectbox("Waktu Kuliah", list(ATTEND_MAP.keys()))
        prev_qual = st.selectbox("Kualifikasi Sebelumnya", list(PREV_QUAL_MAP.keys()))
        prev_grade= st.number_input("Nilai Kualifikasi Sebelumnya", 0.0, 200.0, 120.0)
        adm_grade = st.number_input("Nilai Masuk (Admission Grade)", 0.0, 200.0, 127.0)
        nationality = st.selectbox("Kewarganegaraan", list(NATIONALITY_MAP.keys()))

    with col3:
        st.markdown('<p class="section-header">Keuangan & Semester 1</p>', unsafe_allow_html=True)
        debtor   = st.selectbox("Memiliki Hutang?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        tuition  = st.selectbox("Biaya Kuliah Lunas?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
        scholar  = st.selectbox("Beasiswa?", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")

        st.markdown("**Semester 1**")
        s1_credited  = st.number_input("Unit Diakui Pada Sememester 1 (0-30)", 0, 30, 0)
        s1_enrolled  = st.number_input("Unit Terdaftar Pada Sememester 1 (0-30)", 0, 30, 6)
        s1_evals     = st.number_input("Evaluasi Pada Sememester 1 (0-40)", 0, 40, 6)
        s1_approved  = st.number_input("Unit Lulus Pada Sememester 1 (0-30)", 0, 30, 5)
        s1_grade     = st.number_input("Nilai Rata-rata Pada Sememester 1 (0-20)", 0.0, 20.0, 12.0)
        s1_no_eval   = st.number_input("Tanpa Evaluasi Pada Sememester 1 (0-20)", 0, 20, 0)

    col4, col5 = st.columns(2)
    with col4:
        st.markdown('<p class="section-header">Semester 2</p>', unsafe_allow_html=True)
        s2_credited = st.number_input("Unit Diakui Pada Semester 2 (0-30)", 0, 30, 0)
        s2_enrolled = st.number_input("Unit Terdaftar Pada Semester 2 (0-30)", 0, 30, 6)
        s2_evals    = st.number_input("Evaluasi Pada Semester 2 (0-40)", 0, 40, 6)
        s2_approved = st.number_input("Unit Lulus Pada Semester 2 (0-30)", 0, 30, 5)
        s2_grade    = st.number_input("Nilai Rata-rata Pada Semester 2 (0-20)", 0.0, 20.0, 12.0)
        s2_no_eval  = st.number_input("Tanpa Evaluasi Pada Semester 2 (0-20)", 0, 20, 0)

    with col5:
        st.markdown('<p class="section-header">Ekonomi & Keluarga</p>', unsafe_allow_html=True)
        unemp  = st.number_input("Tingkat Pengangguran (%) (0-30)", 0.0, 30.0, 10.0)
        infl   = st.number_input("Inflasi (%) (-5-20)", -5.0, 20.0, 1.0)
        gdp    = st.number_input("GDP Per Capita (-10-10)", -10.0, 10.0, 0.0)
        
        st.markdown("**Data Orang Tua (Kode)**")
        mom_qual = st.selectbox("Kualifikasi Ibu", list(MOM_QUAL_MAP.keys()))
        dad_qual = st.selectbox("Kualifikasi Ayah", list(DAD_QUAL_MAP.keys()))
        mom_occ  = st.selectbox("Pekerjaan Ibu", list(MOM_OCC_MAP.keys()))
        dad_occ  = st.selectbox("Pekerjaan Ayah", list(DAD_OCC_MAP.keys()))

    submitted = st.form_submit_button("Prediksi Berdasarkan Data!", use_container_width=True)


# Logic 
if submitted:
    input_dict = {
        'Marital_status': marital, 'Application_mode': app_mode, 'Application_order': app_order,
        'Course': course, 'Daytime_evening_attendance': attend, 'Previous_qualification': prev_qual,
        'Previous_qualification_grade': prev_grade, 'Nacionality': nationality,
        'Mothers_qualification': mom_qual, 'Fathers_qualification': dad_qual,
        'Mothers_occupation': mom_occ, 'Fathers_occupation': dad_occ,
        'Admission_grade': adm_grade, 'Displaced': displaced, 'Educational_special_needs': special,
        'Debtor': debtor, 'Tuition_fees_up_to_date': tuition, 'Gender': gender,
        'Scholarship_holder': scholar, 'Age_at_enrollment': age, 'International': intl,
        'Curricular_units_1st_sem_credited': s1_credited, 'Curricular_units_1st_sem_enrolled': s1_enrolled,
        'Curricular_units_1st_sem_evaluations': s1_evals, 'Curricular_units_1st_sem_approved': s1_approved,
        'Curricular_units_1st_sem_grade': s1_grade, 'Curricular_units_1st_sem_without_evaluations': s1_no_eval,
        'Curricular_units_2nd_sem_credited': s2_credited, 'Curricular_units_2nd_sem_enrolled': s2_enrolled,
        'Curricular_units_2nd_sem_evaluations': s2_evals, 'Curricular_units_2nd_sem_approved': s2_approved,
        'Curricular_units_2nd_sem_grade': s2_grade, 'Curricular_units_2nd_sem_without_evaluations': s2_no_eval,
        'Unemployment_rate': unemp, 'Inflation_rate': infl, 'GDP': gdp,
    }
    
    encoded = encode_row(input_dict)
    X = pd.DataFrame([encoded])[FEATURE_COLS]
    X_scaled = scaler.transform(X)
    
    pred_idx  = model.predict(X_scaled)[0]
    pred_prob = model.predict_proba(X_scaled)[0]
    pred_label = le.inverse_transform([pred_idx])[0]

    color_map = {'Dropout':'#ef4444', 'Graduate':'#22c55e', 'Enrolled':'#3b82f6'}
    emoji_map = {'Dropout':'⚠️', 'Graduate':'🎉', 'Enrolled':'📘'}

    st.markdown(f"""
    <div class="pred-box" style="background: linear-gradient(135deg, {color_map[pred_label]}22, {color_map[pred_label]}44); border: 2px solid {color_map[pred_label]};">
        <div style="font-family:'Syne',sans-serif; font-size:3.5rem; font-weight:800; color:{color_map[pred_label]};">
            {emoji_map[pred_label]} {pred_label}
        </div>
        <p style="color:#e2e8f0; font-size:1.2rem; margin-top:10px;">Status mahasiswa diprediksi sebagai <b>{pred_label}</b></p>
    </div>
    """, unsafe_allow_html=True)

    # Chart Probabilitas
    st.subheader("Probabilitas Klasifikasi")
    prob_df = pd.DataFrame({
        'Status': le.classes_,
        'Probabilitas (%)': (pred_prob * 100).round(2),
    }).sort_values('Probabilitas (%)', ascending=False)

    fig_prob = px.bar(
        prob_df, x='Status', y='Probabilitas (%)',
        color='Status', color_discrete_map=color_map,
        text_auto='.1f',
    )
    fig_prob.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='#e2e8f0', showlegend=False)
    st.plotly_chart(fig_prob, use_container_width=True)

st.markdown("---")
st.markdown("<div style='text-align:center; color:#64748b; font-size:0.8rem;'>Jaya Jaya Institut Student Prediction System | Model: Random Forest Classifier</div>", unsafe_allow_html=True)