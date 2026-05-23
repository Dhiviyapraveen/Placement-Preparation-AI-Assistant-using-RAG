import streamlit as st
from utils.rag import answer_question

st.set_page_config(page_title="Placement Preparation AI")

st.title("Placement Preparation AI Assistant")

question = st.text_input("Ask placement-related questions")

if question:
    response = answer_question(question)
    st.subheader("AI Response")
    st.write(response)
