import streamlit as st
from transformers import pipeline
import re

# -------------------------------
# Load model (Flan-T5 used here)
# -------------------------------
@st.cache_resource
def load_model():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",  # Change to Granite if needed
        device_map="auto"
    )

generator = load_model()

# -------------------------------
# Utility: Split text into clauses
# -------------------------------
def split_into_clauses(text):
    # Combine multiple patterns
    pattern = r'(?=\n\d+\.\s|Section\s+\d+|Clause\s+\d+|Article\s+\d+|[\.\n]{2,})'
    raw_clauses = re.split(pattern, text)
    cleaned_clauses = [c.strip() for c in raw_clauses if len(c.strip()) > 40]
    return cleaned_clauses

# -------------------------------
# Analyze a single clause
# -------------------------------
@st.cache_data(show_spinner=False)
def analyze_clause(clause):
    prompt = (
        "You are a legal AI assistant.\n"
        "Analyze the following contract clause and provide:\n"
        "1. A plain-English summary\n"
        "2. Potential legal risks\n"
        "3. Parties affected\n\n"
        f"Clause:\n{clause}"
    )
    response = generator(prompt, max_new_tokens=150, temperature=0.3)
    return response[0]['generated_text']

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Legal Clause Analyzer", layout="wide")
st.title("📜 Legal Document Clause Analyzer")
st.markdown("Upload a **.txt** legal document and get AI-driven clause-by-clause analysis using a language model.")

uploaded_file = st.file_uploader("Upload a legal document (.txt)", type=["txt"])

if uploaded_file is not None:
    text = uploaded_file.read().decode("utf-8")
    clauses = split_into_clauses(text)

    if not clauses:
        st.warning("No clauses detected. Please check your document formatting.")
    else:
        st.subheader(f"📑 Detected Clauses: {len(clauses)} found")
        for i, clause in enumerate(clauses, start=1):
            with st.expander(f"Clause {i}", expanded=False):
                st.markdown(f"**Text:**\n\n{clause}")

                if st.button(f"🔍 Analyze Clause {i}", key=f"btn_{i}"):
                    with st.spinner("Analyzing clause..."):
                        analysis = analyze_clause(clause)
                    st.success("✅ Analysis Complete")
                    st.markdown("**AI Analysis:**")
                    st.write(analysis)
