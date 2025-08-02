import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import base64
import re

# ---------------------------- Initialize Session State ----------------------------
if "is_logged_in" not in st.session_state:
    st.session_state.is_logged_in = False
if "users" not in st.session_state:
    st.session_state.users = {}
if "current_user" not in st.session_state:
    st.session_state.current_user = ""

# ---------------------------- Page Config ----------------------------
st.set_page_config(
    page_title="StudyMate",
    page_icon="https://raw.githubusercontent.com/nirupama-sanjana/logo/refs/heads/main/logo.jpg",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------- Set Background Image ----------------------------
def set_background(image_path):
    with open(image_path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode()
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        </style>
    """, unsafe_allow_html=True)

set_background("background.png")

# ---------------------------- Custom CSS ----------------------------
st.markdown("""
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        .stTextInput > div > div > input,
        .stTextArea textarea,
        .stButton button {
            font-family: 'Poppins', sans-serif !important;
        }
    </style>
""", unsafe_allow_html=True)

# ---------------------------- Heading ----------------------------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@600&display=swap');
    .header-container {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 15px;
        margin-bottom: 25px;
    }
    .header-title {
        font-family: 'Poppins', sans-serif;
        font-size: 2.5em;
        color: #333;
        margin: 0;
    }
    .header-logo {
        width: 60px;
        height: 60px;
        object-fit: contain;
    }
    </style>
    <div class="header-container">
        <img class="header-logo" src="https://raw.githubusercontent.com/nirupama-sanjana/logo/refs/heads/main/logo.jpg" />
        <h1 class="header-title">StudyMate - Your Smart PDF Buddy</h1>
    </div>
    <hr/>
""", unsafe_allow_html=True)

# ---------------------------- Sidebar (Only After Login) ----------------------------
def show_sidebar():
    with st.sidebar:
        st.title("📘 StudyMate")
        st.markdown(f"👋 Welcome, **{st.session_state.get('current_user', 'User')}**")
        st.markdown("---")
        st.header("How it works?")
        st.markdown("""
        1. 📤 Upload a PDF  
        2. 📑 Preview content  
        3. ❓ Ask questions  
        4. 🤖 Get answers instantly
        """)
        st.markdown("---")
        st.success("You're logged in!")

        if st.button("🚪 Logout"):
            st.session_state.is_logged_in = False
            st.session_state.current_user = ""
            st.rerun()

# ---------------------------- Validation Functions ----------------------------
def is_valid_username(username):
    pattern = r'^[A-Za-z][A-Za-z0-9_$]*$'
    return re.match(pattern, username) is not None

def is_valid_password(password):
    if len(password) < 6:
        return False
    if not re.search(r'[A-Z]', password):
        return False
    if not re.search(r'[a-z]', password):
        return False
    if not re.search(r'[0-9]', password):
        return False
    if not re.search(r'[@#$%^&+=!]', password):
        return False
    return True

# ---------------------------- Login Page ----------------------------
def login_signup_page():
    st.subheader("🔐 Login or Signup to continue")
    tab1, tab2 = st.tabs(["Login", "Signup"])

    with tab1:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login"):
            if username in st.session_state.users and st.session_state.users[username] == password:
                st.session_state.is_logged_in = True
                st.session_state.current_user = username
                st.success("✅ Login successful!")
                st.rerun()
            else:
                st.error("❌ Invalid credentials. Please sign up.")

    with tab2:
        new_user = st.text_input("New Username", key="signup_user")
        new_pass = st.text_input("New Password", type="password", key="signup_pass")
        if st.button("Signup"):
            if not new_user or not new_pass:
                st.warning("Please enter both username and password!")
            elif not is_valid_username(new_user):
                st.warning("⚠️ Username must start with a letter and contain only letters, digits, '_' or '$'.")
            elif not is_valid_password(new_pass):
                st.warning("⚠️ Password must be at least 6 characters long, include uppercase, lowercase, digit, and special character.")
            elif new_user in st.session_state.users:
                st.warning("⚠️ Username already exists!")
            else:
                st.session_state.users[new_user] = new_pass
                st.success("🎉 Signup successful! Please log in.")

# ---------------------------- PDF App Logic ----------------------------
@st.cache_data(show_spinner=False)
def extract_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    return " ".join([page.get_text() for page in doc])

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def split_into_chunks(text, max_length=1000):
    paragraphs = text.split("\n")
    chunks, chunk = [], ""
    for para in paragraphs:
        if len(chunk) + len(para) < max_length:
            chunk += para + " "
        else:
            chunks.append(chunk.strip())
            chunk = para + " "
    if chunk:
        chunks.append(chunk.strip())
    return chunks

def build_faiss_index(chunks, model):
    embeddings = model.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, embeddings

def get_answer(query, chunks, model, index, embeddings, top_k=3):
    query_embedding = model.encode([query])
    _, indices = index.search(np.array(query_embedding), top_k)
    return "\n\n".join([chunks[i] for i in indices[0]])

# ---------------------------- Main App ----------------------------
def main_app():
    show_sidebar()

    # Layout using columns: Left = Sidebar content, Right = Main content
    col1, col2 = st.columns([1, 3])  # Adjust width ratio here if needed

    with col1:
        st.markdown("""
            <style>
            .how-it-works-box {
                background-color: white;
                padding: 20px;
                border-radius: 12px;
                box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
                font-family: 'Poppins', sans-serif;
                color: #333;
            }
            </style>
            <div class="how-it-works-box">
                <h3>🔧 How it works</h3>
                <ul>
                    <li>📤 Upload a PDF</li>
                    <li>📑 Preview content</li>
                    <li>❓ Ask questions</li>
                    <li>🤖 Get answers instantly</li>
                </ul>
            </div>
        """, unsafe_allow_html=True)


    with col2:
        # Animated welcome banner
        

        st.subheader("📚 Ask Your PDF Anything")

        uploaded_file = st.file_uploader("📤 Upload a PDF file", type=["pdf"])
        if uploaded_file:
            if uploaded_file.size > 200 * 1024 * 1024:
                st.warning("File too large! Please upload under 200MB.")
                return

            with st.spinner("🔍 Extracting text..."):
                raw_text = extract_text_from_pdf(uploaded_file)

            st.success("✅ Text extracted!")
            st.subheader("📄 Preview:")
            st.text_area("Raw PDF Text", raw_text[:2000] + "...", height=300)

            with st.spinner("⚙️ Processing..."):
                chunks = split_into_chunks(raw_text)
                model = load_model()
                index, embeddings = build_faiss_index(chunks, model)

            st.success("✅ Ask your question below:")
            user_question = st.text_input("❓ Ask something from your PDF:")
            if user_question:
                with st.spinner("🤖 Finding answers..."):
                    answer = get_answer(user_question, chunks, model, index, embeddings)

                st.markdown("""
                    <style>
                    .answer-box {
                        background-color: white;
                        padding: 20px;
                        border-radius: 10px;
                        box-shadow: 0px 4px 15px rgba(0, 0, 0, 0.1);
                        margin-top: 20px;
                        font-size: 16px;
                        color: #333;
                        font-family: 'Poppins', sans-serif;
                    }
                    </style>
                """, unsafe_allow_html=True)

                st.markdown("#### 📌 Answer:")
                st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)


# ---------------------------- App Run ----------------------------
if st.session_state.is_logged_in:
    placeholder = st.empty()
    with placeholder.container():
        main_app()
    
else:
    login_signup_page()
