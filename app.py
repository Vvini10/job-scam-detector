import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Job Scam Detector", page_icon="🛡️", layout="wide")

# ---------------- CUSTOM UI ----------------
st.markdown("""
<style>
body {
    background-color: #f5f7fa;
}
.block-container {
    padding-top: 2rem;
}
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}
textarea {
    border-radius: 10px !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<h1 style='text-align: center; color: #4CAF50;'>
🛡️ Job Scam Detection System
</h1>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "reports" not in st.session_state:
    st.session_state.reports = []

# ---------------- USERS ----------------
users = {
    "admin": "1234",
    "user": "password"
}

# ---------------- CLEANING ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]*>', '', text)
    text = re.sub(r'[^a-zA-Z0-9 ]', '', text)
    return text

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")

    df["description"] = df["description"].fillna("")
    df["title"] = df["title"].fillna("")

    df["text"] = df["title"] + " " + df["description"]
    df["text"] = df["text"].apply(clean_text)

    df = df.drop_duplicates()
    return df

df = load_data()

# ---------------- MODEL ----------------
@st.cache_resource
def train_model():
    X = df["text"]
    y = df["fraudulent"]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    x_vec = vectorizer.fit_transform(X)

    model = LogisticRegression(class_weight="balanced")
    model.fit(x_vec, y)

    return model, vectorizer

model, vectorizer = train_model()

# ---------------- LOGIN ----------------
def login():
    st.markdown("## 🔐 Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username in users and users[username] == password:
            st.session_state.logged_in = True
            st.success("Login successful")
            st.rerun()
        else:
            st.error("Invalid credentials")

# ---------------- LOGOUT ----------------
def logout():
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

# ---------------- DASHBOARD ----------------
def dashboard():
    st.markdown("## 📊 Dashboard")

    total = len(df)
    scams = df["fraudulent"].sum()
    safe = total - scams

    col1, col2, col3 = st.columns(3)

    col1.markdown("### 📄 Total Jobs")
    col1.success(total)

    col2.markdown("### 🚨 Scam Jobs")
    col2.error(int(scams))

    col3.markdown("### ✅ Safe Jobs")
    col3.info(int(safe))

    st.subheader("📊 Job Type Distribution")
    if "employment_type" in df.columns:
        st.bar_chart(df["employment_type"].value_counts())
    else:
        st.info("No employment type data available")

    st.subheader("🥧 Fraud Percentage")
    fraud_counts = df["fraudulent"].value_counts()

    fig, ax = plt.subplots()
    ax.pie(fraud_counts, labels=["Real", "Scam"], autopct="%1.1f%%")
    st.pyplot(fig)

# ---------------- ANALYZE ----------------
def analyze():
    st.markdown("## 🔍 Analyze Job")

    job = st.text_area("Paste Job Description")
    email = st.text_input("Recruiter Email")
    company = st.text_input("Company Name")

    if st.button("Analyze"):
        text = clean_text(job)
        vec = vectorizer.transform([text])

        prob = model.predict_proba(vec)[0][1]

        scam_keywords = [
            "registration fee", "earn money", "no interview",
            "urgent hiring", "limited seats", "whatsapp only",
            "easy income", "work from home", "guaranteed job",
            "no experience required", "instant joining"
        ]

        keyword_score = sum(1 for k in scam_keywords if k in job.lower()) * 15
        final_score = prob * 100 + keyword_score

        # Email check
        free_domains = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com"]
        domain = email.split("@")[-1] if "@" in email else ""

        if domain in free_domains:
            st.warning("⚠️ Unofficial email domain")
            final_score += 15
        elif company and company.lower() not in domain:
            st.warning("⚠️ Email may not match company")
            final_score += 10

        # Result
        if prob > 0.4 or final_score > 60:
            st.error(f"❌ Scam Detected ({round(final_score,2)}%)")
        else:
            st.success(f"✅ Likely Safe ({round(100-final_score,2)}%)")

        st.write("ML Confidence:", round(prob * 100, 2), "%")

        st.session_state.reports.append({
            "job": job,
            "score": final_score
        })

# ---------------- REPORT ----------------
def report():
    st.markdown("## 🚨 Report Scam")

    job = st.text_area("Enter suspicious job")

    if st.button("Submit"):
        st.session_state.reports.append({
            "job": job,
            "score": 100
        })
        st.success("Reported successfully")

# ---------------- SUPPORT ----------------
def support():
    st.markdown("## 🆘 Support")

    st.info("⚠️ Never pay money for a job")

    st.write("""
    - Verify company website
    - Avoid WhatsApp-only recruiters
    - Check official email domain
    -Contact us:
    - help@jobscam.ai
    - contact@jobscam.in
    """)

# ---------------- MAIN ----------------
def main_app():
    st.sidebar.markdown("## 📱 Navigation")

    menu = st.sidebar.radio("Go to", [
        "Dashboard",
        "Analyze Job",
        "Report Scam",
        "Support"
    ])

    logout()

    if menu == "Dashboard":
        dashboard()
    elif menu == "Analyze Job":
        analyze()
    elif menu == "Report Scam":
        report()
    elif menu == "Support":
        support()

# ---------------- FLOW ----------------
if st.session_state.logged_in:
    main_app()
else:
    login()