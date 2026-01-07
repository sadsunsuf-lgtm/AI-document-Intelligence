import streamlit as st

st.title("🤖 AI Document Intelligence Platform")
st.write("TEST MODE: If you can see this, Streamlit works!")
st.write("Backend API: ✅ Running on http://localhost:8000")

if st.button("Click to Test"):
    st.success("🎉 Everything is working!")
    st.balloons()