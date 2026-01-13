
import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os

# -------------------- Page Config --------------------
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📩",
    layout="centered"
)

# -------------------- Load Resources --------------------
@st.cache_resource
def load_nltk():
    nltk.download('punkt')
    nltk.download('stopwords')

load_nltk()

STOP_WORDS = set(stopwords.words('english'))
ps = PorterStemmer()

# -------------------- Text Preprocessing --------------------
def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)

    tokens = [word for word in tokens if word.isalnum()]
    tokens = [word for word in tokens if word not in STOP_WORDS]
    tokens = [ps.stem(word) for word in tokens]

    return " ".join(tokens)

# -------------------- Load Model & Vectorizer --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

tfidf = pickle.load(open(os.path.join(BASE_DIR, 'vectorizer.pkl'), 'rb'))
model = pickle.load(open(os.path.join(BASE_DIR, 'model.pkl'), 'rb'))

# -------------------- UI --------------------
st.markdown(
    """
    <h1 style='text-align: center;'>📩 Email / SMS Spam Classifier</h1>
    <p style='text-align: center; color: gray;'>
    Enter a message below to check whether it is <b>Spam</b> or <b>Not Spam</b>.
    </p>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

input_sms = st.text_area(
    "✍️ Enter your message here:",
    height=150,
    placeholder="Congratulations! You have won a free prize..."
)

# -------------------- Prediction --------------------
if st.button("🔍 Predict", use_container_width=True):

    if input_sms.strip() == "":
        st.warning("⚠️ Please enter a message first.")
    else:
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])

        result = model.predict(vector_input)[0]
        prob = model.predict_proba(vector_input)[0]

        st.markdown("---")

        if result == 1:
            st.error("🚨 **This message is SPAM!**")
            st.progress(int(prob[1] * 100))
            st.caption(f"Spam confidence: **{prob[1]*100:.2f}%**")
        else:
            st.success("✅ **This message is NOT Spam**")
            st.progress(int(prob[0] * 100))
            st.caption(f"Not-Spam confidence: **{prob[0]*100:.2f}%**")

# -------------------- Footer --------------------
st.markdown(
    """
    <hr>
    <p style='text-align: center; font-size: 12px; color: gray;'>
    Built with ❤️ using Streamlit & Machine Learning
    BY KANIKA JAIN
    </p>
    """,
    unsafe_allow_html=True
)
