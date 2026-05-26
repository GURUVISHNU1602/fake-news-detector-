# ================================
# app.py
# ================================

import pandas as pd
import streamlit as st

from predict import predict_article

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================
# CUSTOM CSS
# =========================================

_BASE_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>

<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:wght@600;700&display=swap" rel="stylesheet">

<style>

html, body, [class*="css"]  {
    font-family: 'DM Sans', sans-serif !important;
}

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #0f172a 0%,
        #111827 50%,
        #1e293b 100%
    );
    color: white;
}

/* Hero section */
.hero-wrap {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 22px;
    padding: 2rem;
    margin-bottom: 2rem;
    backdrop-filter: blur(8px);
}

.hero-wrap h1 {
    font-family: 'Fraunces', serif !important;
    font-size: 3rem;
    margin-bottom: 0.5rem;
}

.hero-sub {
    color: rgba(255,255,255,0.8);
    font-size: 1.1rem;
    line-height: 1.7;
}

/* Step cards */
.step-row {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    margin-top: 1.5rem;
}

.step-pill {
    flex: 1;
    min-width: 150px;
    background: rgba(255,255,255,0.06);
    border-radius: 15px;
    padding: 1rem;
    border: 1px solid rgba(255,255,255,0.08);
}

.step-num {
    color: #2dd4bf;
    font-weight: 700;
    font-size: 0.75rem;
}

.step-txt {
    margin-top: 0.35rem;
    color: white;
}

/* Text area */
textarea {
    border-radius: 18px !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    background: rgba(255,255,255,0.04) !important;
    color: white !important;
}

/* Buttons */
.stButton > button {
    border-radius: 14px;
    height: 3rem;
    font-size: 1rem;
    font-weight: 600;
    background: linear-gradient(
        135deg,
        #14b8a6,
        #6366f1
    );
    color: white;
    border: none;
}

/* Verdict cards */
.verdict-card {
    border-radius: 18px;
    padding: 1.5rem;
    margin-top: 1rem;
    margin-bottom: 1rem;
}

.verdict-kicker {
    font-size: 0.8rem;
    letter-spacing: 0.1em;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.verdict-title {
    font-size: 2rem;
    font-family: 'Fraunces', serif !important;
    font-weight: 700;
}

.verdict-sub {
    font-size: 1rem;
    margin-top: 0.4rem;
}

/* Metrics */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    border-radius: 15px;
    padding: 1rem;
    border: 1px solid rgba(255,255,255,0.08);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #111827;
}

</style>
"""

st.markdown(_BASE_CSS, unsafe_allow_html=True)

# =========================================
# SIDEBAR
# =========================================

with st.sidebar:

    st.title("📰 Fake News Detector")

    st.markdown("### How to use")

    st.markdown(
        """
1. Paste a complete news article  
2. Click **Analyze Article**  
3. View AI prediction results  
"""
    )

    st.divider()

    st.markdown("### Important")

    st.markdown(
        """
- AI prediction is not always perfect  
- Longer articles improve accuracy  
- Educational purpose only  
"""
    )

    st.divider()

    st.caption("Built with Streamlit + Machine Learning")

# =========================================
# HERO
# =========================================

hero = """
<div class="hero-wrap">

<h1>Fake News Detector</h1>

<p class="hero-sub">
Analyze whether a news article appears real or fake
using Machine Learning and Natural Language Processing.
</p>

<div class="step-row">

<div class="step-pill">
<div class="step-num">STEP 1</div>
<div class="step-txt">Paste article text</div>
</div>

<div class="step-pill">
<div class="step-num">STEP 2</div>
<div class="step-txt">Analyze with AI</div>
</div>

<div class="step-pill">
<div class="step-num">STEP 3</div>
<div class="step-txt">View prediction</div>
</div>

</div>
</div>
"""

st.markdown(hero, unsafe_allow_html=True)

# =========================================
# MAIN LAYOUT
# =========================================

left, right = st.columns((1.2, 1), gap="large")

# =========================================
# LEFT SIDE
# =========================================

with left:

    st.markdown("### Paste News Article")

    text = st.text_area(
        "article",
        label_visibility="collapsed",
        height=320,
        placeholder="Paste full news article here..."
    )

    analyze = st.button(
        "Analyze Article",
        use_container_width=True
    )

# =========================================
# RIGHT SIDE
# =========================================

with right:

    st.markdown("### AI Analysis Tips")

    st.info(
        """
✔ Longer articles work better  
✔ Proper news format improves accuracy  
✔ Headlines + body text recommended  
"""
    )

    st.markdown("### Model Features")

    st.markdown(
        """
- TF-IDF Vectorization  
- Logistic Regression  
- NLP Processing  
- Confidence Scoring  
"""
    )

st.divider()

# =========================================
# ANALYSIS
# =========================================

if analyze:

    with st.spinner("Analyzing article..."):

        result = predict_article(text)

    # =========================
    # UNKNOWN
    # =========================

    if result["label"] == "UNKNOWN":

        st.warning(result["headline"])

    else:

        # =========================
        # COLORS
        # =========================

        if result["label"] == "REAL NEWS":

            border = "#10b981"
            bg = "rgba(16,185,129,0.12)"

        elif result["label"] == "FAKE NEWS":

            border = "#fb7185"
            bg = "rgba(251,113,133,0.12)"

        else:

            border = "#facc15"
            bg = "rgba(250,204,21,0.12)"

        # =========================
        # VERDICT CARD
        # =========================

        st.markdown(
            f"""
            <div class="verdict-card"
            style="
                border:2px solid {border};
                background:{bg};
            ">

            <div class="verdict-kicker">
            AI VERDICT
            </div>

            <div class="verdict-title">
            {result["label"]}
            </div>

            <div class="verdict-sub">
            Confidence Score:
            <strong>
            {max(result["p_real"], result["p_fake"]):.1%}
            </strong>
            </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

        # =========================
        # METRICS
        # =========================

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "P (Real)",
            f"{result['p_real']:.1%}"
        )

        c2.metric(
            "P (Fake)",
            f"{result['p_fake']:.1%}"
        )

        c3.metric(
            "Word Count",
            result["word_count"]
        )

        # =========================
        # CHART
        # =========================

        chart = pd.DataFrame(
            {
                "Probability": [
                    result["p_real"],
                    result["p_fake"]
                ]
            },
            index=["Real", "Fake"]
        )

        st.markdown("### Prediction Probability")

        st.bar_chart(chart)

        # =========================
        # LOW WORD WARNING
        # =========================

        if result["word_count"] < 40:

            st.warning(
                "Very short articles may produce inaccurate predictions."
            )

# =========================================
# FOOTER
# =========================================

st.markdown(
    """
    <div style="
        text-align:center;
        opacity:0.6;
        margin-top:3rem;
        font-size:0.9rem;
    ">
    Educational Project • Fake News Detection using Machine Learning
    </div>
    """,
    unsafe_allow_html=True,
)
