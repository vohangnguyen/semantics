import streamlit as st
from semantics import run_semantics

st.title("Semantic Similarity")

query = st.text_input("Query", value="zucker")

if st.button("Run"):
    if query.strip():
        results = run_semantics(query)
        st.code("\n".join(results))
