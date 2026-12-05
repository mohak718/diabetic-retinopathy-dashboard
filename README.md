# Integrated DR Grading & Explainability Dashboard

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Start the app:
   `streamlit run app.py`

## Important
This is a frontend prototype. The current `demo_inference()` function returns fixed demonstration values,
and the Grad-CAM panel displays a generated explainability view. Connect a trained and validated model
before presenting clinical results.
