if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
import nltk
nltk.download('stopwords')

# -------------------- Load Models --------------------
lr = pickle.load(open("model.pkl", "rb"))
nb = pickle.load(open("nb_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))

# -------------------- Clean Function --------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# -------------------- Page Config --------------------
st.set_page_config(page_title="TruthLens AI", page_icon="📰")

# -------------------- Styling --------------------
st.markdown("""
    <style>
    .main {
        background-color: #f4f6f7;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------- Title --------------------
st.markdown(
    "<h1 style='text-align: center; color: #ff4b4b;'>📰 TruthLens AI</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Fake News Detection using Machine Learning</p>",
    unsafe_allow_html=True
)

st.write("---")

# -------------------- Sidebar --------------------
st.sidebar.title("📌 About")
st.sidebar.info(
    """
    This project detects whether news is Fake or Real using:
    
    ✔ Logistic Regression  
    ✔ Naive Bayes  
    
    Logistic Regression is selected as final model based on higher accuracy.
    """
)

# -------------------- Input --------------------
st.subheader("✍️ Enter News Text")

user_input = st.text_area("Type or paste news here:", height=150)

# -------------------- File Upload --------------------
uploaded_file = st.file_uploader("📂 Or upload a text file")

if uploaded_file:
    user_input = uploaded_file.read().decode("utf-8")
    st.write("📄 File Content:")
    st.write(user_input)

# -------------------- Prediction --------------------
if st.button("🔍 Analyze News"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])

        lr_pred = lr.predict(vector)[0]
        nb_pred = nb.predict(vector)[0]

        lr_prob = lr.predict_proba(vector)[0]
        nb_prob = nb.predict_proba(vector)[0]

        st.write("---")
        st.subheader("📊 Model Predictions")

        col1, col2 = st.columns(2)

        # Logistic Regression
        with col1:
            st.markdown("### 🤖 Logistic Regression")
            if lr_pred == 1:
                st.success("Real News ✅")
            else:
                st.error("Fake News ❌")
            st.progress(int(max(lr_prob) * 100))
            st.write(f"Confidence: {max(lr_prob)*100:.2f}%")

        # Naive Bayes
        with col2:
            st.markdown("### 🤖 Naive Bayes")
            if nb_pred == 1:
                st.success("Real News ✅")
            else:
                st.error("Fake News ❌")
            st.progress(int(max(nb_prob) * 100))
            st.write(f"Confidence: {max(nb_prob)*100:.2f}%")

        # -------------------- Final Decision --------------------
        st.write("---")
        st.subheader("⭐ Final Decision")

        final = lr_pred

        if final == 1:
            st.success("🟢 Final Verdict: Real News")
        else:
            st.error("🔴 Final Verdict: Fake News")

        # -------------------- Agreement --------------------
        if lr_pred == nb_pred:
            st.info("✅ Both models agree")
        else:
            st.warning("⚠️ Models disagree — result may be uncertain")

        # -------------------- Chart --------------------
        st.write("---")
        st.subheader("📊 Prediction Distribution")

        labels = ['Fake', 'Real']
        fig, ax = plt.subplots()
        ax.pie(lr_prob, labels=labels, autopct='%1.1f%%')
        st.pyplot(fig)

# -------------------- Limitations --------------------
st.write("---")
st.warning(
    "⚠️ This model predicts based on text patterns and may not verify factual correctness."
)

# -------------------- Footer --------------------
st.markdown(
    "<p style='text-align:center;'>Built with ❤️ using Machine Learning</p>",
    unsafe_allow_html=True
)