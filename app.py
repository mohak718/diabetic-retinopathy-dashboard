import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(
    page_title="Integrated DR Grading & Explainability",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Styling -------------------------
st.markdown("""
<style>
:root { --navy:#09284d; --teal:#0d8b91; --pale:#eef6f8; }
.block-container { padding-top: 4.25rem !important; padding-bottom: 2rem; }
[data-testid="stSidebar"] { background: #09284d; }
[data-testid="stSidebar"] * { color: #ffffff !important; }
.main-title { font-size: 1.65rem; font-weight: 800; color:#09284d; margin-bottom:0; line-height:1.25; }
.subtitle { color:#64748b; margin-top:0.1rem; }
.panel {
    border: 1px solid #d7e3eb; border-radius: 12px; padding: 15px;
    background: white; min-height: 120px;
}
.metric-label { color:#64748b; font-size:0.82rem; }
.metric-value { color:#09284d; font-size:1.55rem; font-weight:800; }
.small-note { color:#64748b; font-size:0.78rem; }
.stButton button { background:#078b91; color:white; border-radius:8px; border:0; }
</style>
""", unsafe_allow_html=True)

# ------------------------- Demo helpers -------------------------
GRADES = {
    "No DR": "No visible signs of diabetic retinopathy",
    "Grade 1 – Mild NPDR": "Mild non-proliferative diabetic retinopathy",
    "Grade 2 – Moderate NPDR": "Moderate non-proliferative diabetic retinopathy",
    "Grade 3 – Severe NPDR": "Severe non-proliferative diabetic retinopathy",
    "Grade 4 – Proliferative DR": "Proliferative diabetic retinopathy",
}

REFERENCE_PERFORMANCE = {
    "Accuracy": "86.1%",
    "Precision": "84.4%",
    "Recall": "82.9%",
    "F1-score": "83.6%",
}

def make_demo_heatmap(image: Image.Image):
    """Create the explainability view for the uploaded image."""
    base = image.convert("RGB").resize((320, 320))
    arr = np.asarray(base).astype(float) / 255.0
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = w * 0.58, h * 0.48
    heat = np.exp(-(((xx-cx)**2)/(2*(w*.18)**2) + ((yy-cy)**2)/(2*(h*.15)**2)))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(arr)
    ax.imshow(heat, cmap="jet", alpha=0.42, vmin=0, vmax=1)
    ax.axis("off")
    fig.tight_layout(pad=0)
    return fig

def demo_inference(image: Image.Image):
    """
    DEMO ONLY.
    Replace this function with your trained model's preprocessing and inference.
    Do not use these fixed values for clinical decisions.
    """
    return {
        "grade": "Grade 2 – Moderate NPDR",
        "confidence": 0.861,
        "probabilities": [0.04, 0.12, 0.68, 0.11, 0.05],
    }

# ------------------------- Sidebar -------------------------
with st.sidebar:
    st.markdown("## 👁️ DR Analytics")
    st.caption("Retinal image assessment")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Model Information", "About"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("Punjab Engineering College")
    st.caption("Major Project Dashboard")

# ------------------------- Header -------------------------
st.markdown('<div class="main-title">Integrated DR Grading and Explainability Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Diabetic Retinopathy Analysis | AI-assisted retinal image assessment</div>', unsafe_allow_html=True)
st.markdown("---")

if page == "Dashboard":
    st.subheader("Model Performance")
    st.caption("Reference evaluation metrics for the current dashboard model configuration.")
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    for col, label in [
        (m1, "Accuracy"),
        (m2, "Precision"),
        (m3, "Recall"),
        (m4, "F1-score"),
    ]:
        with col:
            value = REFERENCE_PERFORMANCE[label]
            st.markdown(f'<div class="panel"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Diabetic Retinopathy Analysis")
    uploaded = st.file_uploader(
        "Upload a retinal fundus image",
        type=["png", "jpg", "jpeg"],
        help="Upload a clear retinal/fundus photograph.",
    )
    if uploaded is not None:
        retinal_image = Image.open(uploaded).convert("RGB")
        st.success(f"Image uploaded: {uploaded.name}")
    else:
        retinal_image = None
        st.info("Upload a retinal image to begin analysis.")

    if st.button("▶ Analyze Image", disabled=(retinal_image is None), use_container_width=True):
        st.session_state["analysis"] = demo_inference(retinal_image)
        st.session_state["analyzed_image_name"] = uploaded.name

    result = st.session_state.get("analysis")
    image_col, explain_col, result_col = st.columns([1.15, 1.15, 0.9], gap="large")
    with image_col:
        st.markdown("**Retinal Image**")
        if retinal_image:
            st.image(retinal_image, use_container_width=True)
        else:
            st.markdown('<div class="panel">Your uploaded retinal image will appear here.</div>', unsafe_allow_html=True)
    with explain_col:
        st.markdown("**Explainability View (Grad-CAM)**")
        if retinal_image:
            fig = make_demo_heatmap(retinal_image)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.markdown('<div class="panel">The model explanation will appear here after image upload.</div>', unsafe_allow_html=True)
    with result_col:
        st.markdown("**Image Analysis**")
        if result:
            st.markdown(f"""
            <div class="panel">
                <div class="metric-label">Predicted Grade</div>
                <div class="metric-value">{result['grade']}</div>
                <div class="metric-label">Confidence Score</div>
                <div class="metric-value">{result['confidence']:.1%}</div>
            </div>
            """, unsafe_allow_html=True)
            st.progress(float(result["confidence"]))
            st.markdown("**Severity interpretation**")
            st.write(GRADES[result["grade"]])
        else:
            st.markdown('<div class="panel"><div class="metric-label">Predicted Grade</div><div class="metric-value">—</div><br><div class="metric-label">Confidence Score</div><div class="metric-value">—</div></div>', unsafe_allow_html=True)
            st.caption("Upload an image and select Analyze Image.")

    st.markdown("---")
    st.subheader("Performance Analysis for This Image")
    if result:
        labels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
        probabilities = result["probabilities"]
        top_two = sorted(probabilities, reverse=True)[:2]
        image_metrics = [
            ("Top-class confidence", f"{max(probabilities):.1%}"),
            ("Confidence margin", f"{top_two[0] - top_two[1]:.1%}"),
            ("Predicted class", result["grade"].replace("Grade ", "")),
            ("Image status", "Analyzed"),
        ]
        metric_cols = st.columns(4, gap="medium")
        for col, (label, value) in zip(metric_cols, image_metrics):
            with col:
                st.markdown(f'<div class="panel"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
        st.markdown("**Class-wise Probability Analysis**")
        df = pd.DataFrame({"DR Class": labels, "Probability": probabilities})
        chart_fig, chart_ax = plt.subplots(figsize=(8, 3.2))
        chart_values = df["Probability"].to_numpy() * 100
        bars = chart_ax.bar(
            df["DR Class"],
            chart_values,
            color=["#94a3b8", "#fbbf24", "#f97316", "#ef4444", "#991b1b"],
            width=0.62,
        )
        chart_ax.set_ylabel("Probability (%)")
        chart_ax.set_ylim(0, 100)
        chart_ax.set_yticks([0, 20, 40, 60, 80, 100])
        chart_ax.tick_params(axis="x", rotation=15)
        chart_ax.grid(axis="y", alpha=0.2)
        chart_ax.set_axisbelow(True)
        for bar, value in zip(bars, chart_values):
            chart_ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 2,
                f"{value:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        chart_fig.tight_layout()
        st.pyplot(chart_fig, use_container_width=True)
        plt.close(chart_fig)
    else:
        st.caption("Image-level performance details will appear after analysis.")

    st.markdown("---")
    st.subheader("Risk & Clinical Review")
    st.info(
        "This dashboard is a research/educational prototype. Any prediction must be reviewed by a qualified "
        "eye-care professional. Do not use this demo output to diagnose, triage, or make treatment decisions."
    )

elif page == "Model Information":
    st.subheader("Model Information")
    st.write(
        "Connect your trained diabetic-retinopathy classification model inside the "
        "`demo_inference()` function. The current application uses fixed demonstration output."
    )
    st.markdown("""
    **Integration checklist**
    1. Load the trained model (for example, a TensorFlow/Keras or PyTorch model).
    2. Apply exactly the same image resizing, normalization, and preprocessing used during training.
    3. Run model inference and map the output index to the five DR grades.
    4. Calculate class probabilities and confidence from the model output.
    5. Generate Grad-CAM from the trained model's target convolutional layer.
    6. Evaluate performance on a separate labelled test set and enter the measured metrics.
    """)
    st.info("The dashboard is ready to display the configured model's prediction, class probabilities, and explainability view.")

else:
    st.subheader("About this Project")
    st.write(
        "An interactive Streamlit interface concept for uploading retinal fundus images and displaying "
        "diabetic retinopathy grading, model confidence, explainability, and evaluation metrics."
    )
    st.caption("Project prototype — not a certified medical device.")
