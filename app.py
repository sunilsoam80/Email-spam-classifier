import html
import pickle
import string

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# 👇 Set your name here (or change it live from the sidebar)
AUTHOR_NAME = "Sunil Thakur"
if "author_name" not in st.session_state:
    st.session_state.author_name = AUTHOR_NAME

SPAM_SAMPLE = "Congratulations!! You have won a FREE £1000 cash prize. Click here to claim your reward now!"
HAM_SAMPLE = "Hey, are we still on for lunch tomorrow? I'll book the table around 1 PM."

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.5rem; max-width: 680px; }
    div.stButton > button { border-radius: 10px; font-weight: 600; }
    div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        border: none;
    }
    .mini-note {
        text-align: center;
        color: #94a3b8;
        font-size: 0.82rem;
        margin-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def ensure_nltk_data():
    for package, path in [
        ("stopwords", "corpora/stopwords"),
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_data()
ps = PorterStemmer()


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words("english") and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


@st.cache_resource
def load_assets():
    tfidf = pickle.load(open("vectorizer.pkl", "rb"))
    model = pickle.load(open("model.pkl", "rb"))

    # vectorizer.pkl was saved with scikit-learn 0.24.x, which stored the fitted
    # IDF weights in _tfidf._idf_diag. Newer scikit-learn expects _tfidf.idf_,
    # otherwise tfidf.transform() raises NotFittedError even though it is fitted.
    if not hasattr(tfidf._tfidf, "idf_") and hasattr(tfidf._tfidf, "_idf_diag"):
        try:
            tfidf._tfidf.idf_ = tfidf._tfidf._idf_diag.diagonal()
        except AttributeError:
            pass

    return tfidf, model


tfidf, model = load_assets()
author_display = html.escape(st.session_state.author_name.strip() or AUTHOR_NAME)

st.title("🛡️ Email / SMS Spam Classifier")
st.caption("Enter a message below to check whether it is spam or not.")

input_sms = st.text_area(
    "Enter the message",
    key="sms_input",
    height=140,
    placeholder="Type or paste your message here...",
)

c1, c2, c3 = st.columns([1, 1, 1.4])
with c1:
    if st.button("📩 Spam sample", use_container_width=True):
        st.session_state.sms_input = SPAM_SAMPLE
        st.rerun()
with c2:
    if st.button("💬 Normal sample", use_container_width=True):
        st.session_state.sms_input = HAM_SAMPLE
        st.rerun()
with c3:
    predict = st.button("🔍 Predict", type="primary", use_container_width=True)

if predict:
    if not input_sms.strip():
        st.warning("Please enter a message or click one of the sample buttons above.")
    else:
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = int(model.predict(vector_input)[0])
        is_spam = result == 1

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vector_input)[0]
            spam_prob = float(probs[list(model.classes_).index(1)]) * 100 if 1 in model.classes_ else (100.0 if is_spam else 0.0)
            confidence = spam_prob if is_spam else 100.0 - spam_prob
        else:
            spam_prob = 100.0 if is_spam else 0.0
            confidence = None

        if is_spam:
            st.error("🚨 **Spam** — This message looks suspicious. Avoid clicking links or sharing OTPs.")
        else:
            st.success("✅ **Not Spam** — This message looks genuine.")

        if confidence is not None:
            st.caption(f"Confidence: **{confidence:.1f}%** · Spam risk: **{spam_prob:.1f}%**")
            st.progress(spam_prob / 100)

st.markdown(
    f'<div class="mini-note">Built by {author_display} · TF-IDF + Naive Bayes</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.text_input("✍️ Enter your name", key="author_name", placeholder="Your name")
