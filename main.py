import yaml
import logging
from dotenv import load_dotenv

from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferWindowMemory

from knowledge_base import KnowledgeBase

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config(config_path="config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    load_dotenv()
    config = load_config()

    # 1. Build the Knowledge Base
    kb_builder = KnowledgeBase(config)
    vector_store = kb_builder.build()
    if not vector_store:
        logging.error("Failed to build knowledge base. Exiting.")
        return
    
    retriever = vector_store.as_retriever(search_kwargs={"k": config['retriever']['k_value']})
    llm = ChatOpenAI(model=config['llm']['model_name'], temperature=config['llm']['temperature'])
    
    # 2. Create History-Aware Retriever
    contextualize_q_system_prompt = """Given a chat history and the latest user question \
which might reference context in the chat history, formulate a standalone question \
which can be understood without the chat history. Do NOT answer the question, \
just reformulate it if needed and otherwise return it as is."""
    
    contextualize_q_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # 3. Create the Main Conversational RAG Chain
    system_prompt = config['conversational_prompt']['template']
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    # 4. Set up memory and start the conversation
    memory = ConversationBufferWindowMemory(k=5, return_messages=True)
    
    print("--- Domain-Specific Chatbot is Ready ---")
    print("Ask me anything about the content in 'knowledge_source.txt'.")

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['exit', 'quit']:
            break

        chat_history = memory.load_memory_variables({}).get("history", [])
        
        response = rag_chain.invoke({"input": user_input, "chat_history": chat_history})
        
        print(f"\nBot: {response['answer']}")
        
        memory.save_context({"input": user_input}, {"output": response['answer']})

if __name__ == "__main__":
    main()
