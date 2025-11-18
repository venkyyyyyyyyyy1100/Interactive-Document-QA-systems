📘 Interactive Document Q&A System
Chat with Your PDFs using Gemini + Streamlit

This project is an interactive PDF Question-Answering system built with Streamlit, LangChain, FAISS, and Google Gemini models.
Users can upload PDF documents, process them into vector embeddings, and then ask natural-language questions to get accurate answers only from the document’s content.

It also includes a login system, error handling, and local vector storage.

🚀 Features
🔐 Secure Login System

Simple login page

Username & password validation

Prevents unauthorized access

📄 PDF Processing

Extracts text from uploaded PDF files

Splits long text into manageable chunks using LangChain

Generates high-quality embeddings using Google Embedding Model: text-embedding-004

🤖 AI-Powered Question Answering

Uses Gemini 2.5 Flash to answer questions based on the uploaded PDFs

If the answer is not present in the document, it clearly says so

No hallucinations

⚡ Vector Search with FAISS

Stores embeddings locally using FAISS

Fast similarity search to find the most relevant document chunks

You don't need to reprocess PDFs unless you upload new ones

📂 Sidebar Features

Upload multiple PDFs

Process & store vector index

Logout button

Notifies when FAISS index already exists

🧰 Robust Error Handling

Handles PDF extraction issues

Detects missing FAISS index

Manages Google API quota errors (429)

Gives user-friendly messages

🏗️ Tech Stack
Component	Technology
Frontend UI	Streamlit
LLM	Gemini 2.5 Flash
Embeddings	text-embedding-004 (Google)
Vector Search	FAISS
Document Processing	PyPDF
Chain Pipeline	LangChain
Authentication	Custom logic
Environment Management	python-dotenv
📦 Installation
1️⃣ Clone the Repository
git clone https://github.com/venkyyyyyyyyyy1100/Interactive-Document-QA-systems
cd yourrepo

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Add Your Google API Key

Create a .env file:

GOOGLE_API_KEY=your_api_key_here

4️⃣ Run the App
streamlit run app.py

🧪 How It Works
1. User Logs In

Using default credentials:

Username: user
Password: pass123

2. Upload PDFs

From the sidebar → Upload PDF files.

3. Process & Vectorize

PDF → Text

Text → Chunks

Chunks → Embeddings

Embeddings → FAISS index

4. Ask Questions

Type any question related to the PDF content.

📷 Screenshots

(Add later if you want; not included here.)

🛠️ Project Structure
📦 project/
 ┣ 📄 app.py
 ┣ 📄 .env
 ┣ 📄 requirements.txt
 ┣ 📁 faiss_index/ (auto-created)
 ┗ 📄 README.md

🔮 Future Enhancements

Here are some official future-scope points you can tell your guide:

1. 🎙️ Voice Input for Asking Questions

Users can speak instead of typing.

2. 🧠 Automatic Question Suggestions

AI suggests possible questions based on the document content.

3. 📊 PDF Summary & Key Points Extraction

Generate chapter-wise summaries.

4. 🌐 Multi-User Login System

Role-based access and personalized dashboards.

📚 References

LangChain documentation

Google Gemini API docs

FAISS official documentation

Streamlit documentation

PyPDF library

Python dotenv docs
