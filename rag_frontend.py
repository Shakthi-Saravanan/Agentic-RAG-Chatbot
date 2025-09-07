import streamlit as st
import requests

API_URL = "http://localhost:8000/chat"
UPLOAD_URL = "http://localhost:8000/upload"
ADD_LINK_URL = "http://localhost:8000/add_link"

st.set_page_config(page_title="Agentic RAG Chatbot", page_icon="🤖")

def send_message(session_id, message):
    response = requests.post(API_URL, json={"session_id": session_id, "message": message})
    return response.json()

def upload_file(file):
    files = {"file": (file.name, file, file.type)}
    response = requests.post(UPLOAD_URL, files=files)
    return response.json()

def add_link(url):
    response = requests.post(ADD_LINK_URL, data={"url": url})
    return response.json()

# Theme toggle
if "theme" not in st.session_state:
    st.session_state.theme = "light"

def toggle_theme():
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"

st.sidebar.title("Settings")
st.sidebar.button("Toggle Theme", on_click=toggle_theme)

if st.session_state.theme == "dark":
    st.markdown(
        """
        <style>
        body { background-color: #0E1117; color: #FAFAFA; }
        </style>
        """,
        unsafe_allow_html=True,
    )

st.title("LeoGPT")

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# Upload files
uploaded_file = st.file_uploader("Upload Documents (PDF, TXT)", type=["pdf", "txt", "md"])
if uploaded_file is not None:
    result = upload_file(uploaded_file)
    if "message" in result:
        st.success(result["message"])
    else:
        st.error(result.get("error", "Upload failed"))

# Add link input
link = st.text_input("Or add a web link to ingest:")
if st.button("Add Link") and link.strip():
    result = add_link(link)
    if "message" in result:
        st.success(result["message"])
    else:
        st.error(result.get("error", "Failed to add link"))

# Chat input
user_input = st.text_input("You:", key="chat_input")

if st.button("Send") and user_input.strip():
    response = send_message(st.session_state.session_id, user_input)
    st.session_state.session_id = response["session_id"]
    st.session_state.messages = response["messages"]
    st.experimental_rerun()

# Display chat history
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]
    if role == "user":
        st.markdown(f"**You:** {content}")
    else:
        st.markdown(f"**Bot:** {content}")
