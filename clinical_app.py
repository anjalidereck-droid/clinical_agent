print(">>> clinical_app.py loaded successfully")


import sys, os
sys.path.append(os.path.dirname(__file__))

import streamlit as st
st.title("Clinical Trial RAG Assistant – Diagnostic Check")
st.write("Streamlit app started, Python imports complete.")

from QA_RAG import ClinicalAgent
import streamlit as st
import tempfile
# Title displayed at the top of the web interface
st.title("Clinical Trial RAG Assistant")
# File uploader allows users to provide a PDF protocol
uploaded = st.file_uploader("Upload a clinical trial PDF", type=["pdf"])
# When a file is uploaded, it is temporarily written to disk and processed
if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.read())
        pdf_path = tmp.name
    st.success(f"File uploaded successfully: {uploaded.name}")
    # Initialize the ClinicalAgent with the uploaded PDF
    agent = ClinicalAgent(pdf_path)
    agent.build_index()
    st.session_state["agent"] = agent
    st.success("Protocol has been processed and indexed for queries.")
# Text input for the user's clinical question
query = st.text_input("Enter your clinical question:")
# When the search button is pressed, run the query against the model
if st.button("Search"):
    if "agent" not in st.session_state:
        st.warning("Please upload a protocol PDF before running a query.")
    elif not query.strip():
        st.warning("Please enter a valid clinical question.")
    else:
        # Retrieve relevant sections and display the results
        answer = st.session_state["agent"].answer(query)
        st.text_area("Search Results", answer, height=400)
