# ==========================================================
# FINAL STREAMLIT APP
# PHISHING URL DETECTION SYSTEM
# Uses:
# final_phishing_model.pkl
# final_vectorizer.pkl
# ==========================================================

import streamlit as st
import joblib
import re
from urllib.parse import urlparse

# ----------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------
st.set_page_config(
    page_title="Phishing URL Detector",
    page_icon="🛡️",
    layout="centered"
)

# ----------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------
model = joblib.load("final_phishing_model.pkl")
vectorizer = joblib.load("final_vectorizer.pkl")

# ----------------------------------------------------------
# URL NORMALIZATION
# ----------------------------------------------------------

def is_ip(host):
    return re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host) is not None

def clean_url(url):
    url = str(url).strip().lower()

    # add protocol if missing
    if not url.startswith("http://") and not url.startswith("https://"):
        url = "https://" + url

    parsed = urlparse(url)
    host = parsed.hostname if parsed.hostname else ""

    # add www only for normal domains, not IPs
    if host and not is_ip(host) and not host.startswith("www."):
        new_host = "www." + host

        # rebuild URL
        port = f":{parsed.port}" if parsed.port else ""
        path = parsed.path if parsed.path else ""
        query = f"?{parsed.query}" if parsed.query else ""

        url = f"{parsed.scheme}://{new_host}{port}{path}{query}"

    # remove trailing slash
    url = re.sub(r'/$', '', url)

    return url

# ----------------------------------------------------------
# PREDICTION FUNCTION
# ----------------------------------------------------------
def predict_url(url):
    url = clean_url(url)

    sample = vectorizer.transform([url])

    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0][1]

    # IMPORTANT:
    # In your model:
    # 1 = Legitimate
    # 0 = Phishing

    if pred == 1:
        result = "Phishing ⚠️"
        confidence = prob
    else:
        result = "Legitimate ✅"
        confidence = 1 - prob

    return url, result, confidence

# ----------------------------------------------------------
# UI
# ----------------------------------------------------------
st.title("🛡️ Phishing URL Detection System")
st.markdown("Check whether a URL is **Legitimate** or **Phishing** using Machine Learning.")

st.write("")

url_input = st.text_input("🔗 Enter URL")

if st.button("Analyze URL"):

    if url_input.strip() == "":
        st.warning("Please enter a URL")
    else:
        with st.spinner("Analyzing..."):
            url, result, confidence = predict_url(url_input)

        st.markdown("---")

        st.write("### Normalized URL")
        st.code(url)

        st.write("### Prediction")

        if "Legitimate" in result:
            st.success(result)
        else:
            st.error(result)

        st.write("### Confidence Score")
        st.progress(int(confidence * 100))
        st.write(f"{round(confidence * 100,2)} %")

# ----------------------------------------------------------
# FOOTER
# ----------------------------------------------------------
st.markdown("---")
st.caption("Developed using TF-IDF + Machine Learning")