import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences



st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="📝",
    layout="centered"
)


MODEL_PATH = "sentiment_model.keras"  
TOKENIZER_PATH = "tokenizer2.pkl"

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"❌ فشل تحميل الموديل: {e}")
    st.stop()

try:
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
except Exception as e:
    st.error(f"❌ فشل تحميل Tokenizer: {e}")
    st.stop()

MAX_SEQUENCE_LENGTH = 100


label_map = {
    0: "Negative 😡",
    1: "Positive 😊",
    2: "Neutral 😐",
    3: "Irrelevant 🤔"
}

st.markdown("<h1 style='text-align: center;'>📝 Sentiment Analysis App</h1>", unsafe_allow_html=True)
st.write("أدخل نصًا لمعرفة المشاعر المتوقعة")
 

text = st.text_area("✏️ اكتب النص هنا:")



if st.button("🔍 تحليل المشاعر"):
    if text.strip():
        
        seq = tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH)

        
        prediction = model.predict(padded)
        predicted_class = np.argmax(prediction, axis=1)[0]
        confidence = prediction[0][predicted_class] * 100

        
        st.success(f"**التصنيف:** {label_map[predicted_class]}")
        st.info(f"📊 نسبة الثقة: {confidence:.2f}%")
    else:
        st.warning("⚠ من فضلك أدخل نص أولاً")




st.markdown("<hr>", unsafe_allow_html=True)
st.caption("تم التطوير بواسطة 💻 | Dyiaa Essam")
