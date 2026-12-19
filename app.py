
from pathlib import Path
import string

import joblib
import nltk
import streamlit as st

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Spam Detector",
    page_icon="📩",
    layout="centered"
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
NLTK_PATH = BASE_DIR / "nltk_data"


# --------------------------------------------------
# NLTK RESOURCE MANAGEMENT
# --------------------------------------------------

@st.cache_resource
def setup_nltk():

    NLTK_PATH.mkdir(exist_ok=True)

    nltk.data.path.insert(0, str(NLTK_PATH))

    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords"
    }

    for resource_path, package in resources.items():

        try:
            nltk.data.find(resource_path)

        except LookupError:
            success = nltk.download(
                package,
                download_dir=str(NLTK_PATH),
                quiet=True
            )

            if not success:
                raise RuntimeError(
                    f"Unable to download NLTK resource: {package}"
                )

    return set(stopwords.words("english"))


# --------------------------------------------------
# LOAD MACHINE LEARNING FILES
# --------------------------------------------------

@st.cache_resource
def load_ml_files():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.pkl is missing.")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError("vectorizer.pkl is missing.")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

stemmer = PorterStemmer()


def transform_text(text, stop_words):

    text = text.lower()

    tokens = nltk.word_tokenize(text)

    cleaned_tokens = []

    for word in tokens:

        if word.isalnum() and word not in stop_words:
            cleaned_tokens.append(stemmer.stem(word))

    return " ".join(cleaned_tokens)


# --------------------------------------------------
# SPAM PREDICTION
# --------------------------------------------------

def predict_message(message, model, vectorizer, stop_words):

    transformed_message = transform_text(
        message,
        stop_words
    )

    vector_input = vectorizer.transform(
        [transformed_message]
    )

    prediction = model.predict(vector_input)[0]

    # Support both numeric and text-based class labels
    is_spam = str(prediction).strip().lower() in (
        "1", "spam", "true"
    )

    confidence = None

    # Display confidence when the model supports probabilities
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(vector_input)[0]

        classes = list(model.classes_)
        predicted_index = classes.index(prediction)

        confidence = float(probabilities[predicted_index]) * 100

    return is_spam, confidence


# --------------------------------------------------
# LOAD RESOURCES
# --------------------------------------------------

try:
    stop_words = setup_nltk()
    model, tfidf = load_ml_files()

except Exception as error:

    st.error(f"Application initialization failed: {error}")

    st.info(
        "Check that model.pkl and vectorizer.pkl are "
        "present in the project folder and that the "
        "required dependencies are installed."
    )

    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📩 Smart Email & SMS Spam Detector")

st.write(
    "An intelligent machine-learning application that "
    "identifies whether a message is Spam or Not Spam."
)

st.divider()


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

st.subheader("Analyze Your Message")

with st.form("spam_detection_form"):

    input_sms = st.text_area(
        "Enter your email or SMS message:",
        placeholder="Example: Congratulations! You have won a free prize...",
        height=150
    )

    submitted = st.form_submit_button(
        "🔍 Analyze Message",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION RESULT
# --------------------------------------------------

if submitted:

    if not input_sms.strip():

        st.warning("Please enter a message before analyzing.")

    else:

        try:

            is_spam, confidence = predict_message(
                input_sms,
                model,
                tfidf,
                stop_words
            )

            if is_spam:

                st.error("🚨 Spam Message Detected")

                result = "Spam"

            else:

                st.success("✅ This Message Is Not Spam")

                result = "Not Spam"

            if confidence is not None:

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                st.progress(confidence / 100)

            st.session_state.prediction_history.insert(
                0,
                {
                    "message": input_sms,
                    "result": result,
                    "confidence": (
                        f"{confidence:.2f}%"
                        if confidence is not None
                        else "Not available"
                    )
                }
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

st.divider()

st.subheader("📊 Recent Prediction History")

if st.session_state.prediction_history:

    for index, item in enumerate(
        st.session_state.prediction_history[:10],
        start=1
    ):

        with st.expander(
            f"{index}. {item['result']} — {item['confidence']}"
        ):

            st.write("**Message:**")

            st.write(item["message"])

            st.write("**Prediction:**", item["result"])

            st.write(
                "**Confidence:**",
                item["confidence"]
            )

    if st.button("🗑️ Clear Prediction History"):

        st.session_state.prediction_history = []

        st.rerun()

else:

    st.info("Your prediction history will appear here.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Smart Spam Detector | Machine Learning | "
    "Python | Streamlit | NLTK | Scikit-learn"
)
