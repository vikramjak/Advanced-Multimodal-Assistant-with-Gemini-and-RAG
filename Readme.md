# Advanced Domain-Specific Chatbot with RAG

This project implements an advanced conversational AI that uses Retrieval-Augmented Generation (RAG) to provide answers based on a dedicated knowledge base. This is a significant step up from a simple conversational loop, as the chatbot's knowledge is extensible and grounded in facts.

## Core Technical Concepts:

*   **Retrieval-Augmented Generation (RAG):** The chatbot's primary mechanism. Instead of relying solely on its pre-trained knowledge, it retrieves relevant information from a custom vector store (`knowledge_base.py`) before generating an answer. This makes the chatbot an "expert" in the provided domain and reduces hallucinations.
*   **Vector Store for Knowledge:** The content of `knowledge_source.txt` is ingested, chunked, embedded, and stored in a FAISS vector store for fast retrieval.
*   **Conversational Memory:** The system maintains conversation history (`ConversationBufferWindowMemory`) and uses it to rephrase a follow-up question into a standalone query, improving retrieval accuracy.
*   **Customizable Prompts & Configuration:** A `config.yaml` file controls the model, prompts, and retriever settings, making the system highly adaptable.
*   **LCEL-Powered Chain:** Uses LangChain Expression Language to build a sophisticated chain (`create_retrieval_chain`) that elegantly handles history, retrieval, and generation.

## Setup

1.  **Clone & Setup Environment:**
    ```
    git clone <your-repo-url>
    cd advanced_chatbot_rag
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **API Keys:**
    Create a `.env` file with your OpenAI API key:
    ```
    OPENAI_API_KEY="your_openai_api_key_here"
    ```

3.  **Create Knowledge Source:**
    Populate `knowledge_source.txt` with the information you want the chatbot to know. For example, paste the content of a technical manual, a company's policies, or detailed project documentation.

## How to Run

Start the chatbot from your terminal:
