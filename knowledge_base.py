import logging
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class KnowledgeBase:
    def __init__(self, config):
        self.config = config['knowledge_base']
        self.embedding_config = config['embedding_model']
        self.embedding_model = OpenAIEmbeddings(model=self.embedding_config['name'])

    def build(self):
        """Builds a FAISS vector store from the source text file."""
        try:
            logging.info(f"Loading knowledge source from {self.config['source_file']}...")
            loader = TextLoader(self.config['source_file'])
            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.config['chunk_size'],
                chunk_overlap=self.config['chunk_overlap']
            )
            chunks = text_splitter.split_documents(documents)
            logging.info(f"Knowledge source split into {len(chunks)} chunks.")

            logging.info("Building FAISS vector store for the knowledge base...")
            vector_store = FAISS.from_documents(chunks, self.embedding_model)
            logging.info("Knowledge base vector store built successfully.")
            return vector_store

        except FileNotFoundError:
            logging.error(f"Error: Knowledge source file not found at '{self.config['source_file']}'.")
            return None
        except Exception as e:
            logging.error(f"An error occurred while building the knowledge base: {e}")
            return None
