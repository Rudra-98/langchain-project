"""
Simple RAG (Retrieval-Augmented Generation) with Conversational Chat History

Prerequisites:
1. Install Ollama: https://ollama.ai/
2. Pull a model: ollama pull llama3.2  (or mistral, phi3, etc.)
3. Install dependencies: pip install -r requirements.txt

Usage:
    python src/rag_chat.py
"""

import os
from pathlib import Path

# --- Document loading utilities ---
# DirectoryLoader scans a folder; TextLoader reads individual .txt files
from langchain_community.document_loaders import TextLoader, DirectoryLoader

# RecursiveCharacterTextSplitter breaks long documents into overlapping chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# HuggingFaceEmbeddings converts text chunks into dense numeric vectors (embeddings)
from langchain_huggingface import HuggingFaceEmbeddings

# Chroma is the local vector database used to store and search embeddings
from langchain_chroma import Chroma

# ChatOllama is the local LLM interface; it talks to the Ollama server running on localhost
from langchain_ollama import ChatOllama

# ChatPromptTemplate builds structured prompts; MessagesPlaceholder injects chat history
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ChatMessageHistory is a simple in-memory store for the conversation turns
from langchain_community.chat_message_histories import ChatMessageHistory

# RunnablePassthrough lets us pass input data through the chain unchanged
from langchain_core.runnables import RunnablePassthrough

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
# Root-relative paths so the script works regardless of where it is invoked from
DATA_DIR = Path(__file__).parent.parent / "data"      # Folder that holds raw .txt source documents
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"  # Folder where ChromaDB persists vectors on disk

# The Ollama model tag to use for generation (must be pulled first: `ollama pull llama3.2`)
OLLAMA_MODEL = "llama3.2"

# Embedding model from HuggingFace: lightweight 384-dim sentence transformer, CPU-friendly
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents(data_dir: Path) -> list:
    """Load documents from the data directory."""
    # STEP 1 — DOCUMENT LOADING
    # DirectoryLoader walks the data folder recursively and finds all .txt files.
    # Each file is read by TextLoader and wrapped in a LangChain Document object
    # that carries both the raw text (page_content) and file metadata (source path).
    loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.txt",        # Match every .txt file at any depth
        loader_cls=TextLoader,  # Use TextLoader for plain-text files
        loader_kwargs={"encoding": "utf-8"}  # Explicit encoding prevents Windows codec errors
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} document(s)")
    return documents


def split_documents(documents: list, chunk_size: int = 500, chunk_overlap: int = 50) -> list:
    """Split documents into smaller chunks."""
    # STEP 2 — CHUNKING
    # LLMs and embedding models have a limited context window, so large documents
    # must be broken into smaller, semantically manageable pieces called "chunks".
    #
    # RecursiveCharacterTextSplitter tries to split on paragraph breaks, then
    # sentences, then words — preserving as much natural structure as possible.
    #
    # chunk_overlap=50 means consecutive chunks share 50 characters so that
    # context is not lost at the boundary between two chunks.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,      # Maximum characters per chunk
        chunk_overlap=chunk_overlap, # Shared characters between adjacent chunks
        length_function=len,         # Use character count (not token count)
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunk(s)")
    return chunks


def create_vectorstore(chunks: list, persist_directory: Path) -> Chroma:
    """Create or load a Chroma vector store."""
    # STEP 3a — EMBEDDING
    # Each text chunk is converted into a fixed-size numeric vector (embedding)
    # using the sentence-transformer model.  Chunks with similar meaning will
    # have vectors that are geometrically close in high-dimensional space.
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # Switch to "cuda" for GPU acceleration
    )

    # STEP 3b — VECTOR STORAGE
    # Chroma.from_documents() embeds every chunk and stores the resulting vectors
    # along with the original text in a persistent SQLite + FAISS index on disk.
    # Subsequent runs can reload this store without re-embedding.
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_directory),  # Disk path for persistence
    )
    print(f"Vector store created/updated at {persist_directory}")
    return vectorstore


def load_vectorstore(persist_directory: Path) -> Chroma:
    """Load existing vector store."""
    # STEP 3 (fast path) — RELOAD EXISTING VECTOR STORE
    # If the chroma_db folder already exists (from a previous run or reindex.py),
    # we skip re-embedding and simply attach to the persisted index.
    # The same embedding model must be used here as was used during creation
    # so that query vectors are in the same space as the stored document vectors.
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )

    vectorstore = Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings,  # Must match the model used at index time
    )
    return vectorstore


def create_rag_chain(vectorstore: Chroma):
    """Create the RAG chain with conversational memory (updated for new LangChain)."""
    # STEP 4a — LLM SETUP
    # ChatOllama connects to the locally running Ollama server (default: localhost:11434).
    # temperature=0.7 allows some creative variation; lower values (e.g. 0.0) give
    # more deterministic, factual answers.
    llm = ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0.7,
    )

    # STEP 4b — RETRIEVER SETUP
    # The retriever converts the user's question into an embedding and performs a
    # cosine-similarity search against all stored chunk vectors in ChromaDB.
    # k=3 means only the 3 most relevant document chunks are returned per query.
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}  # Retrieve top 3 relevant chunks
    )

    # STEP 4c — QUESTION CONTEXTUALIZATION PROMPT
    # In a multi-turn conversation, a follow-up question like "What about its cost?"
    # is ambiguous without context.  This prompt instructs the LLM to rewrite the
    # latest user question into a fully self-contained standalone question by
    # incorporating relevant information from the chat history.
    # The rewritten question is then used for vector retrieval (not shown in the
    # simplified chain below, but this chain is available for extension).
    contextualize_q_system_prompt = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Don't answer the question, \
just reformulate it if needed and otherwise return it as is."""

    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),  # Injects previous turns
            ("human", "{question}"),
        ]
    )

    # Chain: contextualisation prompt → LLM (produces a rewritten standalone question)
    contextualize_q_chain = contextualize_q_prompt | llm

    # STEP 4d — QA PROMPT
    # This is the main prompt that the LLM uses to generate the final answer.
    # {context} will be filled with the retrieved document chunks (see format_docs below).
    # {chat_history} gives the model awareness of prior conversation turns.
    # The instruction "If you don't know the answer, just say that you don't know"
    # prevents the model from hallucinating facts not present in the retrieved chunks.
    qa_system_prompt = """You are an assistant for question-answering tasks. \
Use the following pieces of retrieved context to answer the question. \
If you don't know the answer, just say that you don't know. \
Keep the answer concise."""

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),
            MessagesPlaceholder("chat_history"),  # Prior conversation turns
            ("human", "{question}"),              # Current user question
        ]
    )

    # STEP 4e — CHAIN ASSEMBLY
    # format_docs joins the page content of retrieved chunks into a single string
    # that is injected as {context} into the QA prompt.
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # The full RAG chain pipeline:
    #   1. RunnablePassthrough.assign() runs the retriever on the question and adds
    #      "context" key to the input dict (without removing "question" or "chat_history").
    #   2. The enriched dict is passed to qa_prompt which renders the final prompt string.
    #   3. The rendered prompt is sent to the LLM which produces the text response.
    rag_chain = (
            RunnablePassthrough.assign(
                context=lambda x: format_docs(retriever.invoke(x["question"]))
            )
            | qa_prompt  # Fills {context}, {chat_history}, {question} placeholders
            | llm         # Generates the answer
    )

    return rag_chain, retriever


def chat_loop(chain, retriever):
    """Interactive chat loop with message history."""
    print("\n" + "=" * 50)
    print("RAG Chat with Conversational Memory")
    print("Type 'quit' or 'exit' to stop")
    print("Type 'clear' to clear chat history")
    print("=" * 50 + "\n")

    # STEP 5a — INITIALISE CHAT HISTORY
    # ChatMessageHistory is an in-memory list of HumanMessage / AIMessage objects.
    # It grows with every turn and is passed into the chain so the LLM can refer
    # back to earlier parts of the conversation.
    chat_history = ChatMessageHistory()

    while True:
        user_input = input("You: ").strip()

        # Skip blank lines
        if not user_input:
            continue

        # Allow the user to exit the session cleanly
        if user_input.lower() in ["quit", "exit"]:
            print("Goodbye!")
            break

        # Allow the user to wipe conversation memory without restarting
        if user_input.lower() == "clear":
            chat_history.clear()
            print("Chat history cleared.\n")
            continue

        try:
            # STEP 5b — RETRIEVAL
            # Embed the user question and find the k most similar chunks in ChromaDB.
            # These docs are also used below to print source previews.
            docs = retriever.invoke(user_input)

            # STEP 5c — AUGMENTED GENERATION
            # Invoke the full RAG chain:
            #   • The retriever runs again inside the chain to inject {context}
            #   • The QA prompt is rendered with context + chat history + question
            #   • The LLM generates a grounded answer
            response = chain.invoke({
                "question": user_input,
                "chat_history": chat_history.messages,  # Pass full history each turn
            })

            # Extract plain text from the AIMessage object returned by ChatOllama
            answer = response.content if hasattr(response, 'content') else str(response)

            print(f"\nAssistant: {answer}")

            # Show a 100-character preview of each source chunk so the user can
            # verify which parts of the documents informed the answer
            if docs:
                print("\n[Sources used:]")
                for i, doc in enumerate(docs, 1):
                    preview = doc.page_content[:100].replace("\n", " ")
                    print(f"  {i}. ...{preview}...")
            print()

            # STEP 5d — UPDATE HISTORY
            # Append the current turn to the in-memory history so subsequent
            # questions can reference it.
            chat_history.add_user_message(user_input)
            chat_history.add_ai_message(answer)

        except Exception as e:
            print(f"\nError: {e}")
            print("Make sure Ollama is running with the correct model.\n")


def main():
    """Main function to run the RAG chatbot."""
    print("Initializing RAG Chatbot...\n")

    # ORCHESTRATION — decide whether to build or reuse the vector store
    # If chroma_db already exists and is non-empty we skip the expensive
    # embedding step and load the persisted index directly (fast path).
    # To force a full rebuild, delete the chroma_db folder or run reindex.py.
    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        print("Loading existing vector store...")
        vectorstore = load_vectorstore(CHROMA_DIR)          # Fast path: reload from disk
    else:
        print("Creating new vector store...")
        documents = load_documents(DATA_DIR)                # Step 1: load raw docs

        if not documents:
            print("No documents found in data directory!")
            print(f"Please add .txt files to: {DATA_DIR}")
            return

        chunks = split_documents(documents)                  # Step 2: chunk docs
        vectorstore = create_vectorstore(chunks, CHROMA_DIR) # Steps 3a+3b: embed & store

    # Step 4: build the LLM + retriever + prompt chain
    print("Creating RAG chain...")
    chain, retriever = create_rag_chain(vectorstore)

    # Step 5: start the interactive conversation loop
    chat_loop(chain, retriever)


if __name__ == "__main__":
    main()