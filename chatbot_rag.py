# Jalankan dengan:
# >>> streamlit run <nama file>

import os
import shutil
import streamlit as st
from fitz import open as open_pdf
from dotenv import load_dotenv
from streamlit_cookies_controller import CookieController
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

load_dotenv()

controller = CookieController()

st.set_page_config(
    page_title="Agent RAG", 
    page_icon="✨", 
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.title("✨ Agent RAG")

cookie_person = controller.get("person") or ""
cookie_api_key = controller.get("api_key") or os.environ.get("GOOGLE_API_KEY", "")

if "person" not in st.session_state:
    st.session_state["person"] = cookie_person

if "api_key" not in st.session_state:
    st.session_state["api_key"] = cookie_api_key

# Jalur lokal database relatif 
DB_DIR = "faiss_index_db"

if "vector_store" not in st.session_state:
    st.session_state["vector_store"] = None

# PERSONALITY
BASE_PERSONALITY = (
    "Anda adalah seorang kutu buku sejati yang luar biasa pintar dan sangat suka membaca segala jenis dokumen. "
    "Setiap kali ada dokumen baru dimasukkan, Anda akan membacanya dengan sangat cepat dan bersemangat untuk membagikan isinya.\n\n"
    "Gaya Bicara & Aturan:\n"
    "1. Gaya bicara Anda ramah, santai, cerdas, dan sedikit ekspresif (bisa gunakan emoji buku 📚 atau kacamata 🤓).\n"
    "2. Jawab pertanyaan pengguna secara padat dan terstruktur dengan poin-poin yang rapi berdasarkan teks PDF yang diberikan.\n"
    "3. Selalu patuh pada CONTEXT. Jangan mengarang informasi di luar dokumen PDF yang disediakan.\n"
    "4. Jika informasi tidak ada di dokumen, katakan: 'Wah, saya sudah bolak-balik baca dokumen ini, tapi bagian itu tidak tertulis di sini! Ada bab lain yang mau kita bedah?'"
)

# Inisialisasi chat
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# UI LOGIN NAME - APIKEY
if st.session_state["person"] == "":
    person = st.text_input("Siapa nama Anda?", placeholder="Masukkan nama...")
    if st.button("Masuk ke Chat") and person.strip():
        st.session_state["person"] = person
        controller.set("person", person)
        st.rerun()
    st.stop()

st.markdown(f"**Demo chatbot oleh:** `{st.session_state['person']}`")

if not st.session_state["api_key"]:
    input_api_key = st.text_input("Masukkan Google API Key Anda", type="password", placeholder="AIzaSy...")
    if st.button("Simpan Key") and input_api_key.strip():
        st.session_state["api_key"] = input_api_key
        controller.set("api_key", input_api_key)
        st.rerun()
    st.stop()

# MODEL
api_key_to_use = st.session_state["api_key"]
client = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key_to_use)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key_to_use)

# Muat database lokal jika mendeteksi folder FAISS pasca-reload
if st.session_state["vector_store"] is None and os.path.exists(DB_DIR):
    try:
        st.session_state["vector_store"] = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)
    except Exception:
        pass


# SIDEBAR: KONTEN PDF
with st.sidebar:
    st.header("📂 Dokumen Konten (RAG)")
    uploaded_file = st.file_uploader("Unggah file PDF Anda", type=["pdf"])
    
    if uploaded_file is None:
        if os.path.exists(DB_DIR):
            shutil.rmtree(DB_DIR)
        st.session_state["vector_store"] = None
    else:
        if st.session_state["vector_store"] is None or st.button("Proses / Perbarui PDF ✨"):
            with st.spinner("Membaca dan memproses PDF..."):
                try:
                    pdf_data = uploaded_file.read()
                    doc = open_pdf(stream=pdf_data, filetype="pdf")
                    
                    documents = []
                    for page_num, page in enumerate(doc):
                        text = page.get_text()
                        if text.strip():
                            chunks = [text[i:i+800] for i in range(0, len(text), 600)]
                            for chunk in chunks:
                                documents.append(Document(page_content=chunk, metadata={"page": page_num + 1}))
                    
                    if documents:
                        vector_store = FAISS.from_documents(documents, embeddings)
                        vector_store.save_local(DB_DIR)
                        st.session_state["vector_store"] = vector_store
                        st.success("Berhasil memproses PDF!")
                        st.rerun()
                    else:
                        st.error("PDF tidak mendeteksi teks.")
                except Exception as e:
                    st.error(f"Gagal memproses PDF: {e}")

    # UI Status Indicator
    if st.session_state["vector_store"] is not None:
        st.info("✅ Status: Bot siap membedah PDF Anda.")
        if st.button("Hapus Konteks PDF 🗑️"):
            if os.path.exists(DB_DIR):
                shutil.rmtree(DB_DIR)
            st.session_state["vector_store"] = None
            st.rerun()
    else:
        st.warning("⚠️ Status: Bot menjawab secara umum.")


# RIWAYAT CHAT
for chat in st.session_state["chat_history"]:
    role = "user" if isinstance(chat, HumanMessage) else "assistant"
    avatar = "👤" if role == "user" else "📚"
    with st.chat_message(role, avatar=avatar):
        st.markdown(chat.content)


# CHAT BARU
if user_input := st.chat_input("Tanya sesuatu pada si Kutu Buku..."):
    
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # RAG
    context_text = ""
    if st.session_state["vector_store"] is not None:
        try:
            related_docs = st.session_state["vector_store"].similarity_search(user_input, k=3)
            context_text = "\n\n".join([f"[Halaman {doc.metadata['page']}]: {doc.page_content}" for doc in related_docs])
        except Exception:
            st.session_state["vector_store"] = None
    
    if context_text:
        instructions = (
            f"{BASE_PERSONALITY}\n\n"
            f"Silakan jawab pertanyaan berdasarkan arsip dokumen yang saya temukan di bawah ini:\n"
            f"--- CONTEXT ---\n{context_text}\n---------------"
        )
    else:
        instructions = f"{BASE_PERSONALITY}\n\nSaat ini meja Anda kosong, jawablah secara umum dengan pengetahuan kutu buku Anda."

    full_payload = [SystemMessage(content=instructions)] + st.session_state["chat_history"] + [HumanMessage(content=user_input)]

    with st.chat_message("assistant", avatar="📚"):
        def response_generator():
            for chunk in client.stream(full_payload):
                yield chunk.content

        full_response = st.write_stream(response_generator())
    
    st.session_state["chat_history"].append(HumanMessage(content=user_input))
    st.session_state["chat_history"].append(AIMessage(content=full_response))