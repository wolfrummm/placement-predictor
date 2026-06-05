import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Placement Predictor",
    page_icon="🎓",
    layout="wide"
)

# ── Load model & encoders ─────────────────────────────────────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return model, encoders

model, encoders = load_model()

# ── Dataset averages (from your EDA) ─────────────────────────
placed_avg    = {'ssc_p': 70.2, 'hsc_p': 67.4, 'degree_p': 67.3,
                 'etest_p': 72.1, 'mba_p': 62.5}
notplaced_avg = {'ssc_p': 59.8, 'hsc_p': 58.2, 'degree_p': 58.9,
                 'etest_p': 68.4, 'mba_p': 61.1}

# ── Header ────────────────────────────────────────────────────
st.title("🎓 Campus Placement Predictor")
st.markdown("Fill in your academic profile to predict placement probability.")
st.divider()

# ── Sidebar inputs ────────────────────────────────────────────
st.sidebar.header("Your Academic Profile")

gender         = st.sidebar.selectbox("Gender", ["M", "F"])
ssc_p          = st.sidebar.slider("SSC % (10th)", 40.0, 100.0, 70.0, step=0.1)
ssc_b          = st.sidebar.selectbox("SSC Board", ["Central", "Others"])
hsc_p          = st.sidebar.slider("HSC % (12th)", 40.0, 100.0, 67.0, step=0.1)
hsc_b          = st.sidebar.selectbox("HSC Board", ["Central", "Others"])
hsc_s          = st.sidebar.selectbox("HSC Stream", ["Commerce", "Science", "Arts"])
degree_p       = st.sidebar.slider("Degree %", 40.0, 100.0, 67.0, step=0.1)
degree_t       = st.sidebar.selectbox("Degree Type", ["Sci&Tech", "Comm&Mgmt", "Others"])
workex         = st.sidebar.selectbox("Work Experience", ["No", "Yes"])
etest_p        = st.sidebar.slider("Employability Test %", 40.0, 100.0, 72.0, step=0.1)
specialisation = st.sidebar.selectbox("MBA Specialisation", ["Mkt&HR", "Mkt&Fin"])
mba_p          = st.sidebar.slider("MBA %", 40.0, 100.0, 62.0, step=0.1)

# ── Encode inputs ─────────────────────────────────────────────
def encode_input():
    raw = {
        'gender':         gender,
        'ssc_b':          ssc_b,
        'hsc_b':          hsc_b,
        'hsc_s':          hsc_s,
        'degree_t':       degree_t,
        'workex':         workex,
        'specialisation': specialisation
    }
    encoded = {}
    for col, val in raw.items():
        try:
            encoded[col] = encoders[col].transform([val])[0]
        except:
            encoded[col] = 0

    return pd.DataFrame([{
    'sl_no':          1,
    'gender':         encoded['gender'],
    'ssc_p':          ssc_p,
    'ssc_b':          encoded['ssc_b'],
    'hsc_p':          hsc_p,
    'hsc_b':          encoded['hsc_b'],
    'hsc_s':          encoded['hsc_s'],
    'degree_p':       degree_p,
    'degree_t':       encoded['degree_t'],
    'workex':         encoded['workex'],
    'etest_p':        etest_p,
    'specialisation': encoded['specialisation'],
    'mba_p':          mba_p
}])

# ── Predict button ────────────────────────────────────────────
st.sidebar.divider()
predict_btn = st.sidebar.button("🔍 Predict Placement", use_container_width=True)

if predict_btn:
    input_df = encode_input()
    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    placed_prob    = probability[1] * 100
    notplaced_prob = probability[0] * 100

    # ── Result card ───────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        if prediction == 1:
            st.success("### ✅ Likely Placed")
        else:
            st.error("### ❌ Unlikely to be Placed")

    with col2:
        st.metric("Placement Probability",  f"{placed_prob:.1f}%")

    with col3:
        st.metric("Non-Placement Probability", f"{notplaced_prob:.1f}%")

    st.divider()

    # ── Probability gauge ─────────────────────────────────────
    st.subheader("Placement Probability")
    st.progress(int(placed_prob))
    st.caption(f"{placed_prob:.1f}% chance of placement based on your profile")

    st.divider()

    # ── Your profile vs average ───────────────────────────────
    st.subheader("Your Profile vs Dataset Average")

    user_scores = {
        'SSC %':    ssc_p,
        'HSC %':    hsc_p,
        'Degree %': degree_p,
        'Etest %':  etest_p,
        'MBA %':    mba_p
    }
    placed_scores = {
        'SSC %':    placed_avg['ssc_p'],
        'HSC %':    placed_avg['hsc_p'],
        'Degree %': placed_avg['degree_p'],
        'Etest %':  placed_avg['etest_p'],
        'MBA %':    placed_avg['mba_p']
    }

    labels   = list(user_scores.keys())
    user_vals   = list(user_scores.values())
    placed_vals = list(placed_scores.values())

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, user_vals,   width,
                   label='Your Score',         color='steelblue', edgecolor='white')
    bars2 = ax.bar(x + width/2, placed_vals,  width,
                   label='Placed Avg',         color='mediumseagreen', edgecolor='white')

    for bar, val in zip(bars1, user_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10)
    for bar, val in zip(bars2, placed_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Score (%)')
    ax.set_ylim(0, 110)
    ax.legend()
    ax.set_title('Your Scores vs Average Placed Student')
    st.pyplot(fig)

    st.divider()

    # ── Personalized feedback ─────────────────────────────────
    st.subheader("Profile Feedback")

    feedback = []
    if ssc_p < placed_avg['ssc_p']:
        feedback.append(f"📌 Your SSC % ({ssc_p:.1f}) is below the placed average "
                        f"({placed_avg['ssc_p']}). Highlight other strengths.")
    else:
        feedback.append(f"✅ Strong SSC % ({ssc_p:.1f}) — above placed average.")

    if hsc_p < placed_avg['hsc_p']:
        feedback.append(f"📌 Your HSC % ({hsc_p:.1f}) is below the placed average "
                        f"({placed_avg['hsc_p']}).")
    else:
        feedback.append(f"✅ Strong HSC % ({hsc_p:.1f}) — above placed average.")

    if degree_p < placed_avg['degree_p']:
        feedback.append(f"📌 Your Degree % ({degree_p:.1f}) is below the placed average "
                        f"({placed_avg['degree_p']}).")
    else:
        feedback.append(f"✅ Strong Degree % ({degree_p:.1f}) — above placed average.")

    if workex == "Yes":
        feedback.append("✅ Work experience significantly boosts placement probability.")
    else:
        feedback.append("📌 No work experience — consider internships or projects to compensate.")

    for line in feedback:
        st.write(line)

else:
    # ── Default state ─────────────────────────────────────────
    st.info("👈 Fill in your profile in the sidebar and click **Predict Placement**")

    st.subheader("About this app")
    st.write("""
    This app predicts campus placement probability using a tuned Random Forest 
    model trained on 215 student records. It evaluates academic performance, 
    work experience, specialization, and test scores to estimate placement likelihood.
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Model",    "Random Forest")
    col2.metric("Dataset",  "215 students")
    col3.metric("Features", "12")