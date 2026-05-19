import streamlit as st
import torch
import joblib
import numpy as np
from PIL import Image
from torchvision import transforms
from models.hybrid_layers import TabularNet, ImageNet, HybridModel

st.set_page_config(
    page_title="CardioCare AI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');

:root {
    --bg: #fdf6f0;
    --surface: #ffffff;
    --surface2: #fef9f6;
    --border: rgba(180,80,60,0.12);
    --accent: #e05a3a;
    --accent2: #f0836a;
    --green: #2d9e6b;
    --text: #1e1410;
    --muted: #7a5e55;
    --radius: 14px;
    --radius-sm: 8px;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background: #fdf6f0 !important;
}

[data-testid="stHeader"], [data-testid="stToolbar"], footer {
    display: none !important;
}

h1, h2, h3, h4 {
    font-family: 'DM Serif Display', serif !important;
    letter-spacing: -0.02em;
}

[data-testid="stAlert"] {
    border-radius: var(--radius-sm) !important;
    border-left-width: 3px !important;
    font-size: 0.875rem !important;
    background: #fff8f5 !important;
    color: var(--text) !important;
}

hr { border-color: var(--border) !important; }

[data-testid="stBaseButton-primary"] button,
button[kind="primary"] {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    font-size: 0.9rem !important;
    padding: 0.65rem 2rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 18px rgba(224,90,58,0.30) !important;
}

[data-testid="stBaseButton-primary"] button:hover,
button[kind="primary"]:hover {
    background: #c8452a !important;
    box-shadow: 0 6px 28px rgba(224,90,58,0.45) !important;
    transform: translateY(-1px) !important;
}

[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] select,
[data-testid="stTextInput"] input {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stNumberInput"] input:focus,
[data-testid="stTextInput"] input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(224,90,58,0.15) !important;
}

[data-testid="stWidgetLabel"] p,
label,
.stSelectbox label {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stCheckbox"] label {
    color: var(--text) !important;
    text-transform: none !important;
    font-size: 0.9rem !important;
    letter-spacing: normal !important;
}

[data-testid="stFileUploader"] {
    background: #fff8f5 !important;
    border: 1.5px dashed rgba(224,90,58,0.2) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.2s !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
}

[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1.5rem 2rem !important;
}

[data-testid="stMetricValue"] {
    font-family: 'DM Serif Display', serif !important;
    font-size: 3rem !important;
    color: var(--text) !important;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
}

[data-testid="stImage"] img {
    border-radius: var(--radius) !important;
    border: 1px solid var(--border) !important;
    max-height: 300px !important;
    width: 100% !important;
    object-fit: contain !important;
}

[data-testid="stImage"] {
    max-height: 300px !important;
    overflow: hidden !important;
}

.hero-banner {
    background: #1a0a06;
    border-radius: 0 0 24px 24px;
    padding: 2.8rem 1rem 2.2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    margin-bottom: 2rem;
}

.hero-svg {
    position: absolute;
    top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none;
}

.hero-content { position: relative; z-index: 2; }

.hero-content h1 {
    font-family: 'DM Serif Display', serif !important;
    font-size: clamp(2.4rem, 5vw, 3.6rem) !important;
    color: #fff !important;
    margin: 0.5rem 0 0.6rem !important;
    line-height: 1.1 !important;
}

.hero-content h1 em { color: #f4836a; font-style: italic; }

.hero-content p {
    color: rgba(255,255,255,0.5);
    font-size: 1rem;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

.hero-chips {
    display: flex;
    justify-content: center;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-bottom: 0.75rem;
}

.chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 999px;
    padding: 0.25rem 0.75rem;
    font-size: 0.72rem;
    color: rgba(255,255,255,0.45);
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.chip.online { border-color: rgba(45,158,107,0.4); color: #3ecf8e; }

.section-label {
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    font-weight: 600;
    color: var(--muted);
    margin-bottom: 1.1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.section-label::after { content: ''; flex: 1; height: 1px; background: var(--border); }

.result-card {
    border-radius: var(--radius);
    padding: 2.25rem 2.5rem;
    margin-top: 1rem;
    border: 1px solid;
    position: relative;
    overflow: hidden;
}

.result-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}

.result-high { background: rgba(224,90,58,0.06); border-color: rgba(224,90,58,0.22); }
.result-high::before { background: linear-gradient(90deg, var(--accent), var(--accent2)); }
.result-low { background: rgba(45,158,107,0.06); border-color: rgba(45,158,107,0.2); }
.result-low::before { background: linear-gradient(90deg, var(--green), #5ac49a); }

.result-label {
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 0.5rem;
}

.result-label.high { color: var(--accent); }
.result-label.low  { color: var(--green); }

.result-score {
    font-family: 'DM Serif Display', serif;
    font-size: 3.5rem;
    line-height: 1;
    color: var(--text);
    margin-bottom: 0.25rem;
}

.result-message { font-size: 0.95rem; color: var(--muted); line-height: 1.55; }

.ecg-placeholder {
    background: #fff8f5;
    border: 1.5px dashed rgba(224,90,58,0.2);
    border-radius: 14px;
    padding: 3.5rem 2rem;
    text-align: center;
    color: #b08070;
    font-size: 0.88rem;
    line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)

device = torch.device("cpu")
img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@st.cache_resource(show_spinner="Loading AI models...")
def load_all_resources():
    scaler   = joblib.load("robust_scaler.pkl")
    imputer  = joblib.load("median_imputer.pkl")
    tab_m    = TabularNet().to(device)
    img_m    = ImageNet().to(device)
    hybrid_m = HybridModel().to(device)
    ckpt = torch.load("final_hybrid_model.pth", map_location=device)
    if isinstance(ckpt, dict) and all(k in ckpt for k in ('tab', 'img', 'hybrid')):
        tab_m.load_state_dict(ckpt['tab'])
        img_m.load_state_dict(ckpt['img'])
        hybrid_m.load_state_dict(ckpt['hybrid'])
    elif isinstance(ckpt, dict) and 'hybrid' in ckpt:
        hybrid_m.load_state_dict(ckpt['hybrid'])
    else:
        hybrid_m.load_state_dict(ckpt)
    tab_m.eval(); img_m.eval(); hybrid_m.eval()
    return tab_m, img_m, hybrid_m, scaler, imputer

try:
    tab_m, img_m, hybrid_m, scaler, imputer = load_all_resources()
except Exception as e:
    st.error(f"Initialization error: {e}")
    st.stop()

HERO_SVG = (
    '<svg class="hero-svg" viewBox="0 0 900 200" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">'
    '<ellipse cx="180" cy="100" rx="340" ry="200" fill="rgba(180,50,30,0.16)"/>'
    '<ellipse cx="720" cy="100" rx="300" ry="180" fill="rgba(80,20,10,0.20)"/>'
    '<ellipse cx="450" cy="100" rx="200" ry="140" fill="rgba(140,30,15,0.10)"/>'
    '<g transform="translate(450,100) scale(1.2)">'
    '<path d="M0,-52 C18,-52 34,-42 40,-28 C46,-14 44,2 36,16 L0,58 L-36,16 C-44,2 -46,-14 -40,-28 C-34,-42 -18,-52 0,-52 Z" fill="none" stroke="rgba(240,120,90,0.12)" stroke-width="2"/>'
    '<path d="M0,-44 C15,-44 28,-35 33,-23 C38,-11 36,3 29,14 L0,50 L-29,14 C-36,3 -38,-11 -33,-23 C-28,-35 -15,-44 0,-44 Z" fill="rgba(200,60,40,0.55)" stroke="rgba(240,110,75,0.45)" stroke-width="0.8"/>'
    '<path d="M0,-32 C9,-32 16,-26 19,-18 L0,32 L-19,-18 C-16,-26 -9,-32 0,-32 Z" fill="rgba(255,120,80,0.22)"/>'
    '<ellipse cx="-11" cy="-16" rx="8" ry="10" fill="rgba(255,150,110,0.15)"/>'
    '<ellipse cx="11" cy="-16" rx="8" ry="10" fill="rgba(255,150,110,0.15)"/>'
    '</g>'
    '<g transform="translate(190,105) scale(0.55)" opacity="0.30">'
    '<path d="M0,-44 C15,-44 28,-35 33,-23 C38,-11 36,3 29,14 L0,50 L-29,14 C-36,3 -38,-11 -33,-23 C-28,-35 -15,-44 0,-44 Z" fill="rgba(200,60,40,0.5)" stroke="rgba(240,100,70,0.35)" stroke-width="1"/>'
    '</g>'
    '<g transform="translate(680,88) scale(0.42)" opacity="0.22">'
    '<path d="M0,-44 C15,-44 28,-35 33,-23 C38,-11 36,3 29,14 L0,50 L-29,14 C-36,3 -38,-11 -33,-23 C-28,-35 -15,-44 0,-44 Z" fill="rgba(200,60,40,0.5)" stroke="rgba(240,100,70,0.35)" stroke-width="1"/>'
    '</g>'
    '<g transform="translate(810,130) scale(0.28)" opacity="0.15">'
    '<path d="M0,-44 C15,-44 28,-35 33,-23 C38,-11 36,3 29,14 L0,50 L-29,14 C-36,3 -38,-11 -33,-23 C-28,-35 -15,-44 0,-44 Z" fill="rgba(200,60,40,0.5)"/>'
    '</g>'
    '<g transform="translate(80,135) scale(0.3)" opacity="0.15">'
    '<path d="M0,-44 C15,-44 28,-35 33,-23 C38,-11 36,3 29,14 L0,50 L-29,14 C-36,3 -38,-11 -33,-23 C-28,-35 -15,-44 0,-44 Z" fill="rgba(200,60,40,0.5)"/>'
    '</g>'
    '<line x1="0" y1="120" x2="900" y2="120" stroke="rgba(255,180,140,0.07)" stroke-width="0.5"/>'
    '<line x1="0" y1="80" x2="900" y2="80" stroke="rgba(255,180,140,0.04)" stroke-width="0.5"/>'
    '<line x1="0" y1="160" x2="900" y2="160" stroke="rgba(255,180,140,0.04)" stroke-width="0.5"/>'
    '<polyline points="0,120 60,120 80,120 96,80 112,158 126,96 142,120 260,120 278,120 294,84 310,156 324,100 340,120 420,120" fill="none" stroke="rgba(240,120,80,0.28)" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>'
    '<polyline points="480,120 560,120 578,120 594,82 610,156 624,98 640,120 760,120 778,120 794,85 810,155 824,99 840,120 900,120" fill="none" stroke="rgba(240,120,80,0.28)" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="96" cy="80" r="2.5" fill="rgba(240,130,90,0.5)"/>'
    '<circle cx="594" cy="82" r="2.5" fill="rgba(240,130,90,0.5)"/>'
    '<circle cx="294" cy="84" r="2" fill="rgba(240,130,90,0.35)"/>'
    '<circle cx="794" cy="85" r="2" fill="rgba(240,130,90,0.35)"/>'
    '</svg>'
)

st.markdown(f"""
<div class="hero-banner">
  {HERO_SVG}
  <div class="hero-content">
    <div class="hero-chips">
      <span class="chip online">&#9679; System Online</span>
      <span class="chip">CPU Inference Mode</span>
      <span class="chip">Hybrid AI &middot; ECG + Vitals</span>
    </div>
    <h1>Cardio<em>Care</em> AI</h1>
    <p>Advanced cardiovascular risk stratification powered by a hybrid neural network &mdash; analysing patient vitals alongside ECG imaging in one unified assessment.</p>
  </div>
</div>
""", unsafe_allow_html=True)

col_left, col_right = st.columns([1.05, 0.95], gap="large")

with col_left:
    st.markdown('<div class="section-label">Patient Vitals</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        age_yrs = st.number_input("Age (Years)", min_value=0, max_value=110, value=None, placeholder="e.g. 45")
    with r1c2:
        sex = st.selectbox("Biological Sex", [None, 1, 2],
                           format_func=lambda x: "Select..." if x is None else ("Male" if x == 2 else "Female"))

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        height = st.number_input("Height (cm)", min_value=0, value=None, placeholder="e.g. 170")
    with r2c2:
        weight = st.number_input("Weight (kg)", min_value=0, value=None, placeholder="e.g. 70")

    st.markdown('<div class="section-label" style="margin-top:0.75rem">Blood Pressure</div>', unsafe_allow_html=True)
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        ap_hi = st.number_input("Systolic (mmHg)", min_value=0, value=None, placeholder="e.g. 120")
    with r3c2:
        ap_lo = st.number_input("Diastolic (mmHg)", min_value=0, value=None, placeholder="e.g. 80")

    st.markdown('<div class="section-label" style="margin-top:0.75rem">Lab Results</div>', unsafe_allow_html=True)
    r4c1, r4c2 = st.columns(2)
    with r4c1:
        chol = st.selectbox("Cholesterol Level", [None, 1, 2, 3],
                            format_func=lambda x: "Select..." if x is None else ["Normal", "Above Normal", "Well Above Normal"][x - 1])
    with r4c2:
        gluc = st.selectbox("Glucose Level", [None, 1, 2, 3],
                            format_func=lambda x: "Select..." if x is None else ["Normal", "Above Normal", "Well Above Normal"][x - 1])

    st.markdown('<div class="section-label" style="margin-top:0.75rem">Lifestyle Factors</div>', unsafe_allow_html=True)
    lc1, lc2, lc3 = st.columns(3)
    with lc1:
        smoke  = st.checkbox("Smoker")
    with lc2:
        alco   = st.checkbox("Alcohol Use")
    with lc3:
        active = st.checkbox("Active Lifestyle")

with col_right:
    st.markdown('<div class="section-label">ECG Image</div>', unsafe_allow_html=True)
    file = st.file_uploader("Drag and drop or click to upload", type=['jpg', 'png', 'jpeg'],
                            label_visibility="collapsed")
    if file:
        img_pil = Image.open(file).convert('RGB')
        st.image(img_pil, use_container_width=True, caption="ECG - Uploaded")
    else:
        st.markdown("""
        <div class="ecg-placeholder">
            <div style="font-size:2rem;margin-bottom:0.75rem;opacity:0.5">&#129928;</div>
            <strong style="color:#8a5548;display:block;margin-bottom:0.4rem">No ECG image uploaded</strong>
            Supported formats: JPG, PNG, JPEG<br>
            The model analyses waveform morphology<br>alongside patient vitals.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    run = st.button("Analyse Cardiovascular Risk", type="primary", use_container_width=True)

if run:
    missing = []
    if not file:
        missing.append("ECG image")
    if not age_yrs:
        missing.append("Age")
    if sex is None:
        missing.append("Biological Sex")
    if not height:
        missing.append("Height")
    if not weight:
        missing.append("Weight")
    if not ap_hi:
        missing.append("Systolic BP")
    if not ap_lo:
        missing.append("Diastolic BP")
    if chol is None:
        missing.append("Cholesterol Level")
    if gluc is None:
        missing.append("Glucose Level")

    if missing:
        st.warning(f"Please fill in all required fields before analysing: **{', '.join(missing)}**")
    else:
        with st.spinner("Running hybrid inference..."):
            age_days = age_yrs * 365.25
            raw    = np.array([[age_days, sex, height, weight, ap_hi, ap_lo,
                                chol, gluc, int(smoke), int(alco), int(active)]])
            scaled = scaler.transform(imputer.transform(raw))

            tab_tensor = torch.tensor(scaled, dtype=torch.float32).to(device)
            img_tensor = img_transform(img_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                t_f    = tab_m(tab_tensor)
                i_f    = img_m(img_tensor)
                output = hybrid_m(t_f, i_f)

            prob = torch.softmax(output, dim=1)[0][1].item()

        st.markdown("<hr>", unsafe_allow_html=True)
        pct = prob * 100

        if prob > 0.5:
            st.markdown(f"""
            <div class="result-card result-high">
                <div class="result-label high">High Risk Detected</div>
                <div class="result-score">{pct:.1f}%</div>
                <div class="result-message">The model identified elevated cardiovascular risk.
                A consultation with a qualified cardiologist is strongly recommended.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-low">
                <div class="result-label low">Low Risk</div>
                <div class="result-score">{pct:.1f}%</div>
                <div class="result-message">No significant cardiovascular risk markers detected.
                Continue maintaining a balanced diet, regular activity, and periodic check-ups.</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        mc1, mc2, mc3 = st.columns(3)
        bmi = weight / ((height / 100) ** 2)
        with mc1:
            st.metric("BMI", f"{bmi:.1f}")
        with mc2:
            st.metric("Systolic BP", f"{ap_hi} mmHg")
        with mc3:
            st.metric("Risk Score", f"{pct:.2f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        st.info("Disclaimer: CardioCare AI is a screening aid and does not constitute a medical diagnosis. "
                "All findings should be reviewed by a licensed healthcare professional.")