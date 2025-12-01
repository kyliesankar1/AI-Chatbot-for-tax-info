!pip install langchain langchain-google-genai langchain-community pypdf faiss-cpu python-dotenv

# --- IFRS 17 Agentic Chatbot with Folder Creation & Gradio UI ---
import re
import os
import glob
from collections import deque
from dotenv import load_dotenv
from google.colab import userdata
import gradio as gr

# LangChain
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Configuration
PDF_KNOWLEDGE_BASE_DIR = "/content/pdf_documents"
GEMINI_LLM_MODEL_NAME = "gemini-2.5-flash-preview-05-20"
GEMINI_EMBEDDING_MODEL_NAME = "models/embedding-001"
TEXT_CHUNK_SIZE = 3000
TEXT_CHUNK_OVERLAP = 1500

# Chat history
chat_history = deque(maxlen=3)

def initialize_google_api_key():
    load_dotenv()
    google_api_key = userdata.get("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY not found.")
    return google_api_key

def find_pdf_document(directory: str):
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"📁 Created '{directory}' - Please upload your IFRS 17 PDF there and re-run.")
        return None
    pdfs = glob.glob(os.path.join(directory, "*.pdf"))
    if not pdfs:
        print(f"❗ No PDF found in {directory}. Please upload a file to this path and re-run.")
        return None
    print(f"📄 Using: {pdfs[0]}")
    return pdfs[0]

def load_and_split_pdf_text(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    for doc in documents:
        page_number = doc.metadata.get("page", "?")
        page_content = doc.page_content
        match_footer = re.search(r"A\d{3,4}", page_content)
        footer = match_footer.group(0) if match_footer else f"Page {page_number}"
        match_paragraphs = re.findall(r"(B\d{2,3})", page_content)
        paragraph = match_paragraphs[0] if match_paragraphs else "Unknown paragraph"
        doc.metadata["source"] = f"{paragraph} on {footer}"
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=TEXT_CHUNK_SIZE,
        chunk_overlap=TEXT_CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)

def create_vector_database(doc_splits, google_api_key):
    embeddings = GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL_NAME,
        google_api_key=google_api_key
    )
    return FAISS.from_documents(doc_splits, embedding=embeddings)

def setup_rag_chain(llm, retriever):
    def build_prompt(inputs):
        context_docs = inputs["context"]
        question = inputs["question"]

        context_text = "\n\n".join(
            f"Quoted from {doc.metadata.get('source', '')}:\n{doc.page_content.strip()}"
            for doc in context_docs
        )

        history_text = "\n".join(
            [f"Previous Q: {q}\nPrevious A: {a}" for q, a in chat_history]
        )

        return f"""
You are an AI assistant specialized in IFRS 17. The first part of your answer should only be a summary based on the context from the document
together with the page number (the one with A) and paragraph number (the one with B). Then, you can provide a quote of where it is from.
If not, say: "I'm sorry, but I cannot find that specific information in the provided document."

After quoting relevant content, provide a helpful analysis *only if* appropriate. This analysis should not be
verbatim but can rely on external knowledge. Give the user helpful grounded insights based on the context as well as
external knowledge.

Context:
{context_text}

{history_text}

Question: {question}

Helpful Answer:"""

    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | RunnableLambda(build_prompt)
        | llm
        | StrOutputParser()
    )

def launch_ifrs_ui(rag_chain):
    def chatbot_interface(user_input, history=[]):
        if not user_input.strip():
            return "", history
        answer = rag_chain.invoke(user_input)
        chat_history.append((user_input, answer))
        history.append((user_input, answer))
        return "", history

    with gr.Blocks() as demo:
        gr.Markdown("# 🤖 IFRS 17 Agentic Chatbot with Page and Paragraph Quotes")
        chatbot = gr.Chatbot(label="IFRS 17 Q&A Assistant")
        with gr.Row():
            msg = gr.Textbox(label="Your Question", placeholder="Ask something about IFRS 17...")
            submit = gr.Button("Submit")
        clear = gr.Button("Clear Chat")

        history_state = gr.State([])

        submit.click(fn=chatbot_interface, inputs=[msg, history_state], outputs=[msg, chatbot], show_progress=False)
        clear.click(lambda: ("", []), inputs=[], outputs=[msg, chatbot])

    demo.launch(share=True, inline = False)

def main():
    print("🚀 Starting IFRS 17 Agentic RAG Chatbot with Gradio UI")
    api_key = initialize_google_api_key()
    pdf_path = find_pdf_document(PDF_KNOWLEDGE_BASE_DIR)
    if not pdf_path:
        return

    doc_splits = load_and_split_pdf_text(pdf_path)
    vector_store = create_vector_database(doc_splits, api_key)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_LLM_MODEL_NAME,
        google_api_key=api_key,
        temperature=0.3,
        convert_system_message_to_human=True
    )

    rag_chain = setup_rag_chain(llm, retriever)
    launch_ifrs_ui(rag_chain)

if __name__ == "__main__":
    main()
