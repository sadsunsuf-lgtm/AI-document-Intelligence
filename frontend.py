import streamlit as st
import requests

# Simple page config
st.set_page_config(page_title="AI Document Intelligence", layout="wide")

st.title("🤖 AI Document Intelligence Platform")
st.markdown("### Enterprise Document Analysis with AI")

# Check backend
try:
    response = requests.get("http://localhost:8000/health")
    if response.status_code == 200:
        st.success("✅ Backend API: Connected")
    else:
        st.error("❌ Backend API: Not responding")
except:
    st.error("❌ Backend API: Cannot connect")

# Simple file upload
st.header("📁 Upload Document")
uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
api_key = st.text_input("Groq API Key", type="password")

if uploaded_file and api_key:
    if st.button("Process Document"):
        with st.spinner("Processing..."):
            try:
                files = {"file": uploaded_file.getvalue()}
                response = requests.post("http://localhost:8000/process-document", files=files)
                if response.status_code == 200:
                    st.success("✅ Document processed successfully!")
                else:
                    st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")
            except Exception as e:
                st.error(f"❌ Connection error: {e}")

# Simple chat
st.header("💬 Ask Questions")
question = st.text_input("Enter your question:")

if question and st.button("Get Answer"):
    with st.spinner("Thinking..."):
        try:
            response = requests.post("http://localhost:8000/query", json={"question": question})
            if response.status_code == 200:
                result = response.json()
                st.write("**Answer:**")
                st.write(result["answer"])
            else:
                st.error(f"Error: {response.json().get('detail', 'Unknown error')}")
        except Exception as e:
            st.error(f"Connection error: {e}")

st.markdown("---")
st.markdown("Built with ❤️ by AI Engineer")
