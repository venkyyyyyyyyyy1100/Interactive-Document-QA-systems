import streamlit as st
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os, json, re
from collections import Counter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# ---------------- CONFIG ----------------
EMBEDDING_MODEL = "models/text-embedding-004"
LLM_MODEL = "gemini-2.5-flash"
USER_DATA_FILE = "user_data.json"
VECTOR_DIR = "vector_stores"

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
os.makedirs(VECTOR_DIR, exist_ok=True)


# ---------------- AUTH HELPERS ----------------
def load_user_data():
    if not os.path.exists(USER_DATA_FILE):
        return {}
    with open(USER_DATA_FILE, "r") as f:
        return json.load(f)

def save_user_data(data):
    with open(USER_DATA_FILE, "w") as f:
        json.dump(data, f, indent=4)

def create_user(username, password):
    users = load_user_data()
    if username in users:
        return False
    users[username] = {"password": password}
    save_user_data(users)
    os.makedirs(os.path.join(VECTOR_DIR, username), exist_ok=True)
    return True

def check_login(username, password):
    users = load_user_data()
    return username in users and users[username]["password"] == password


# ---------------- PDF HELPERS ----------------
def get_pdf_text_with_metadata(pdf_docs):
    pages_with_meta = []
    total_words = 0
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        filename = pdf.name
        for page_num, page in enumerate(pdf_reader.pages, start=1):
            text = page.extract_text()
            if text:
                total_words += len(text.split())
                pages_with_meta.append({
                    "content": text,
                    "metadata": {"source": filename, "page": page_num}
                })
    return pages_with_meta, total_words

def get_text_chunks_with_metadata(pages_with_meta):
    splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks, metas = [], []
    for page in pages_with_meta:
        splits = splitter.split_text(page["content"])
        chunks.extend(splits)
        metas.extend([page["metadata"]] * len(splits))
    return chunks, metas

def get_vector_store(text_chunks, metadatas, username, project_name):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings, metadatas=metadatas)
    save_path = os.path.join(VECTOR_DIR, username, project_name)
    os.makedirs(save_path, exist_ok=True)
    vector_store.save_local(save_path)

def get_conversational_chain():
    prompt_template = """
    Answer the question as detailed as possible from the provided context. 
    If the answer is not available, say "answer is not available in the context".
    
    Context:
    {context}
    Question: {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return load_qa_chain(model, chain_type="stuff", prompt=prompt)


# ---------------- CHAT LOGIC ----------------
def init_chat_history():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

def add_to_chat(user, message):
    st.session_state.chat_history.append((user, message))

def display_chat_history():
    with st.sidebar.expander("💬 Chat History"):
        for role, msg in st.session_state.chat_history:
            st.markdown(f"**{role}:** {msg}")
        if st.button("🧹 Clear Chat"):
            st.session_state.chat_history = []
            st.toast("Chat cleared.", icon="🧽")


# ---------------- SUMMARIZATION ----------------
def summarize_project(username, project_name):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    project_path = os.path.join(VECTOR_DIR, username, project_name)

    if not os.path.exists(project_path):
        st.warning("Project not found.")
        return

    new_db = FAISS.load_local(project_path, embeddings, allow_dangerous_deserialization=True)
    docs = new_db.similarity_search("Summarize this document", k=6)

    model = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.5)
    prompt = """
    Provide a clear, structured summary of the following content in about 200 words.
    If there are multiple files, summarize the key points from all.
    """
    context = "\n".join([d.page_content for d in docs])
    response = model.invoke(f"{prompt}\n\n{context}")

    st.subheader("🧠 Summary")
    st.write(response.content)

    st.download_button("⬇️ Download Summary", response.content, file_name=f"{project_name}_summary.txt")


# ---------------- MAIN LOGIC ----------------
def user_input(user_question, username, project_name):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    chain = get_conversational_chain()

    user_folder = os.path.join(VECTOR_DIR, username)

    if project_name == "Search All":
        docs = []
        for project in os.listdir(user_folder):
            path = os.path.join(user_folder, project)
            new_db = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
            docs.extend(new_db.similarity_search(user_question, k=2))
    else:
        project_path = os.path.join(user_folder, project_name)
        if not os.path.exists(project_path):
            st.warning("Project not found.")
            return
        new_db = FAISS.load_local(project_path, embeddings, allow_dangerous_deserialization=True)
        docs = new_db.similarity_search(user_question)

    with st.spinner("Generating response..."):
        response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)

    st.markdown(f"### 🧠 Answer\n{response['output_text']}")
    add_to_chat("You", user_question)
    add_to_chat("Bot", response['output_text'])
    st.markdown("---")

    st.markdown("### 📄 Sources")
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata
        src = meta.get("source", "Unknown")
        pg = meta.get("page", "N/A")
        snippet = doc.page_content[:300].replace("\n", " ") + "..."
        st.markdown(f"**{i}.** `{src}` — *Page {pg}*")
        st.caption(snippet)


def main_app():
    username = st.session_state.username
    init_chat_history()

    st.set_page_config(page_title="Chat with PDFs", layout="wide")
    st.header(f"Chat with PDF using Gemini (Logged in as {username})")

    with st.sidebar:
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.toast("Logged out!", icon="👋")
            st.rerun()

    display_chat_history()

    st.sidebar.title("📂 Manage Projects")
    project_name = st.text_input("Enter new Project Name")
    pdf_docs = st.file_uploader("Upload PDF files", accept_multiple_files=True)

    if st.button("Submit & Process"):
        if not project_name:
            st.error("Please enter a project name.")
        elif not pdf_docs:
            st.error("Please upload at least one PDF.")
        else:
            with st.spinner(f"Processing '{project_name}'..."):
                try:
                    pages, total_words = get_pdf_text_with_metadata(pdf_docs)
                    total_pages = sum([1 for p in pages])
                    chunks, metas = get_text_chunks_with_metadata(pages)
                    if not chunks:
                        st.error("No readable text found. Try another PDF.")
                        return
                    get_vector_store(chunks, metas, username, project_name)

                    # Document Insights
                    st.success(f"✅ Project '{project_name}' added for '{username}'.")
                    st.subheader("📊 Document Insights")
                    st.write(f"**Total PDFs:** {len(pdf_docs)}")
                    st.write(f"**Total Pages:** {total_pages}")
                    st.write(f"**Word Count:** {total_words}")

                    all_text = " ".join([p["content"] for p in pages])
                    words = re.findall(r'\b\w+\b', all_text.lower())
                    common = Counter(words).most_common(10)
                    st.write("**Top 10 Keywords:**")
                    for word, count in common:
                        st.write(f"- {word} ({count})")

                except Exception as e:
                    st.error(f"Error: {e}")

    user_folder = os.path.join(VECTOR_DIR, username)
    os.makedirs(user_folder, exist_ok=True)
    available_projects = ["Search All"] + os.listdir(user_folder)
    selected_project = st.selectbox("Select Project", available_projects)

    if selected_project != "Search All":
        if st.button("🧠 Summarize this Project"):
            summarize_project(username, selected_project)

    question = st.text_input("Ask a Question:")
    if question:
        user_input(question, username, selected_project)


# ---------------- LOGIN/SIGNUP ----------------
def login_signup_page():
    st.set_page_config(page_title="Login or Sign Up", layout="centered")
    st.markdown("<h2 style='text-align:center;'>PDF QA System 🔐</h2>", unsafe_allow_html=True)

    tab_login, tab_signup = st.tabs(["🔑 Login", "📝 Sign Up"])

    with tab_login:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login"):
            if check_login(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.toast(f"Welcome back, {username}!", icon="✅")
                st.rerun()
            else:
                st.error("Invalid credentials!")

    with tab_signup:
        new_user = st.text_input("Create Username", key="signup_user")
        new_pass = st.text_input("Create Password", type="password", key="signup_pass")
        if st.button("Sign Up"):
            if not new_user or not new_pass:
                st.error("Please enter username and password.")
            elif create_user(new_user, new_pass):
                st.success("Account created! You can now log in.")
            else:
                st.warning("Username already exists!")


# ---------------- ENTRY POINT ----------------
if __name__ == "__main__":
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "username" not in st.session_state:
        st.session_state.username = ""

    if st.session_state.logged_in:
        main_app()
    else:
        login_signup_page()
