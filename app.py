import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

from streamlit_autorefresh import st_autorefresh

# =============================
# CONFIG
# =============================
st.set_page_config(page_title="AI Bias Auditor", layout="wide")

# =============================
# IMPROVED UI (FIXED TEXT VISIBILITY)
# =============================
st.markdown("""
<style>
    
   

.stApp {
    background: linear-gradient(-45deg, #0b1220, #111827, #0ea5e9, #0b1220);
    background-size: 400% 400%;
    animation: bg 10s ease infinite;
    color: #000000;
}

/* Animated dots */
.stApp::before {
    content: "";
    position: fixed;
    width: 200%;
    height: 200%;
    background-image: radial-gradient(white 1px, transparent 1px);
    background-size: 40px 40px;
    animation: moveParticles 20s linear infinite;
    opacity: 0.15;
}

@keyframes moveParticles {
    from { transform: translate(0,0); }
    to { transform: translate(-200px,-200px); }
}

/* CENTER UI */
.block-container {
    max-width: 500px;
    margin: auto;
    padding-top: 2rem;
}

/* TEXT FIX (IMPORTANT) */
h1,h2,h3,h4,h5,p,label,span {
    color: #ffffff !important;
    text-align: center;
    text-shadow: 2px 2px 5px rgba(0,0,0,0.6);
}

/* FORCE sidebar text color */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #00ffff !important;
    font-weight: 600 !important;
}

/* radio button text specifically */
div[role="radiogroup"] label {
    color: #00ffff !important;
}

/* sidebar background (optional) */
[data-testid="stSidebar"] {
    background-color: rgba(10, 15, 30, 0.85);
}

/* BUTTONS */
.stButton>button {
    width: 100%;
    background-color: #38bdf8;
    color: black;
    font-weight: bold;
    border-radius: 8px;
}

/* INPUT BOX CENTER */
div[data-testid="stTextInput"],
div[data-testid="stSelectbox"],
div[data-testid="stSlider"] {
    max-width: 400px;
    margin: auto;
}

/* LOGIN BOX */
.login-box {
    max-width: 360px;
    margin: auto;
    padding: 20px;
    background: rgba(0,0,0,0.55);
    border-radius: 12px;
    box-shadow: 0 0 15px black;
}

</style>
""", unsafe_allow_html=True)

# =============================
# SESSION STATE
# =============================
if "page" not in st.session_state:
    st.session_state.page = "splash"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# =============================
# USER SYSTEM
# =============================
USERS_FILE = "users.csv"

if not os.path.exists(USERS_FILE):
    pd.DataFrame(columns=["email", "password"]).to_csv(USERS_FILE, index=False)

def load_users():
    return pd.read_csv(USERS_FILE)

def save_user(email, password):
    df = load_users()
    email = email.strip().lower()
    password = password.strip()

    if email in df["email"].astype(str).str.lower().values:
        return False

    df = pd.concat([df, pd.DataFrame([[email, password]], columns=["email", "password"])])
    df.to_csv(USERS_FILE, index=False)
    return True

def check_login(email, password):
    df = load_users()
    email = email.strip().lower()
    password = password.strip()

    df["email"] = df["email"].astype(str).str.strip().str.lower()
    df["password"] = df["password"].astype(str).str.strip()

    return not df[(df["email"] == email) & (df["password"] == password)].empty

# =============================
# DATASET
# =============================
file_path = "bias_data.csv"

if not os.path.exists(file_path):
    st.error("❌ bias_data.csv not found")
    st.stop()

df = pd.read_csv(file_path)

# =============================
# ENCODING
# =============================
encoders = {}
cols = ["gender", "category", "region", "qualification"]

for c in cols:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c])
    encoders[c] = le

X = df.drop("bias", axis=1)
y = df["bias"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# =============================
# SPLASH
# =============================
def splash():
    st.markdown("<h1>⚖️ AI Bias Auditor</h1>", unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712027.png", width=150)

    if st.button("ENTER"):
        st.session_state.page = "login"
        st.rerun()

# =============================
# LOGIN
# =============================
def login():

    st.markdown("<div class='login-box'>", unsafe_allow_html=True)

    st.subheader("🔐 Login")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if check_login(email, password):
            st.session_state.logged_in = True
            st.session_state.page = "home"
            st.rerun()
        else:
            st.error("Invalid credentials")

    if st.button("Sign Up"):
        st.session_state.page = "signup"
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# =============================
# SIGNUP
# =============================
def signup():

    st.markdown("<div class='login-box'>", unsafe_allow_html=True)

    st.subheader("📝 Sign Up")

    email = st.text_input("Email")
    password = st.text_input("Password", type="password")

    if st.button("Create Account"):
        if save_user(email, password):
            st.success("Account Created")
            st.session_state.page = "login"
            st.rerun()
        else:
            st.error("Email already exists")

    if st.button("Back"):
        st.session_state.page = "login"
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# =============================
# HOME
# =============================
def home():

    menu = st.sidebar.radio("MENU", [
        "Dashboard",
        "Input & Prediction",
        "Model Report",
        "Logout"
    ])

    if menu == "Logout":
        st.session_state.logged_in = False
        st.session_state.page = "login"
        st.rerun()

    # ================= DASHBOARD =================
    if menu == "Dashboard":

        st.title("🏠 Dashboard")
        st.success(f"Model Accuracy: {round(accuracy*100,2)}%")

        domain = st.selectbox(
            "Select Domain",
            ["Job Hiring", "Loan Approval", "Health Insurance", "Education"]
        )

        slides = {
            "Job Hiring": [
                "https://images.unsplash.com/photo-1521737604893-d14cc237f11d",
                "https://images.unsplash.com/photo-1522071820081-009f0129c71c"
            ],
            "Loan Approval": [
                "https://images.unsplash.com/photo-1554224155-6726b3ff858f",
                "https://images.unsplash.com/photo-1560518883-ce09059eeffa"
            ],
            "Health Insurance": [
                "https://images.unsplash.com/photo-1580281657521-1b5b4dcb1b8b",
                "https://images.unsplash.com/photo-1588776814546-1ffcf47267a5"
            ],
            "Education": [
                "https://images.unsplash.com/photo-1523050854058-8df90110c9f1",
                "https://images.unsplash.com/photo-1523240795612-9a054b0db644"
            ]
        }

        count = st_autorefresh(interval=2000, key="slide")
        imgs = slides[domain]
        idx = count % len(imgs)

        st.image(imgs[idx], use_container_width=True)

    # ================= INPUT =================
    if menu == "Input & Prediction":

        st.title("📥 Input Panel")

        age = st.slider("Age", 10, 100, 25)
        gender = st.selectbox("Gender", encoders["gender"].classes_)
        category = st.selectbox("Category", encoders["category"].classes_)
        region = st.selectbox("Region", encoders["region"].classes_)
        qualification = st.selectbox("Qualification", encoders["qualification"].classes_)

        input_data = np.array([[
            age,
            encoders["gender"].transform([gender])[0],
            encoders["category"].transform([category])[0],
            encoders["region"].transform([region])[0],
            encoders["qualification"].transform([qualification])[0]
        ]])

        prob = model.predict_proba(input_data)[0][1]
        pred = model.predict(input_data)[0]

        fairness = round((1 - prob) * 100, 2)

        st.subheader("Result")
        st.write("Bias:", "Biased" if pred == 1 else "Unbiased")
        st.write("Fairness Score:", fairness, "%")

    # ================= REPORT =================
    if menu == "Model Report":

        st.title("📊 Model Report")

        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", ax=ax)
        st.pyplot(fig)

        st.write("Bias Rate:", round(np.mean(y_pred == 1), 2))

        # ================= TEXT SHAP (NO GRAPH) =================
        if st.checkbox("Show SHAP Explanation"):

            st.subheader("🧠 AI Decision Explanation (Text)")

            feature_importance = model.feature_importances_
            features = X.columns

            explanation = sorted(zip(features, feature_importance), key=lambda x: x[1], reverse=True)

            st.write("Model is influenced by these features:")

            for f, v in explanation:
                st.write(f"➡️ {f} : importance = {round(v, 3)}")

            st.info("Higher value = stronger influence on bias prediction")

# =============================
# ROUTER
# =============================
if st.session_state.page == "splash":
    splash()
elif st.session_state.page == "login":
    login()
elif st.session_state.page == "signup":
    signup()
elif st.session_state.page == "home" and st.session_state.logged_in:
    home()
else:
    st.session_state.page = "login"
    st.rerun()