import logging
import json
from PIL import Image
import os
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import TextLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MultimodalAnalyzer:
    def __init__(self, config):
        self.config = config
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        self.vision_model = genai.GenerativeModel(config['llm']['vision_model'])
        self.text_model = genai.GenerativeModel(config['llm']['text_model'])
        self.vector_store = self._build_vector_store()

    def _build_vector_store(self):
        """Builds a text-based vector store for RAG."""
        try:
            logging.info("Building text vector store...")
            vs_config = self.config['vector_store']
            loader = TextLoader(vs_config['source_file'])
            documents = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=vs_config['chunk_size'],
                chunk_overlap=vs_config['chunk_overlap']
            )
            chunks = text_splitter.split_documents(documents)
            
            embeddings = GoogleGenerativeAIEmbeddings(model=vs_config['embedding_model'])
            vector_store = FAISS.from_documents(chunks, embeddings)
            logging.info("Text vector store built successfully.")
            return vector_store
        except Exception as e:
            logging.error(f"Failed to build vector store: {e}")
            return None

    def analyze_image(self, image_path):
        """Uses Gemini Vision to get a structured analysis of the image."""
        try:
            logging.info(f"Analyzing image {image_path} with Gemini Vision...")
            image = Image.open(image_path)
            prompt = self.config['prompts']['image_analysis_prompt']
            
            response = self.vision_model.generate_content([prompt, image])
            
            json_text = response.text.strip().replace("``````", "")
            analysis = json.loads(json_text)
            logging.info(f"Image analysis successful: {analysis}")
            return analysis
        except Exception as e:
            logging.error(f"Failed to analyze image: {e}")
            return None

    def retrieve_text_context(self, query, k=3):
        """Retrieves relevant text chunks from the vector store."""
        if not self.vector_store:
            return ""
        logging.info(f"Retrieving text context for query: '{query}'")
        results = self.vector_store.similarity_search(query, k=k)
        return "\n---\n".join([doc.page_content for doc in results])

    def generate_final_response(self, user_question, image_analysis, retrieved_context):
        """Synthesizes all information to generate the final answer."""
        logging.info("Generating final synthesized response...")
        prompt_template = self.config['prompts']['final_synthesis_prompt']
        
        prompt = prompt_template.format(
            image_analysis=json.dumps(image_analysis, indent=2),
            retrieved_context=retrieved_context,
            user_question=user_question
        )
        
        response = self.text_model.generate_content(prompt)
        return response.text

    def run_pipeline(self, image_path, user_question):
        """Executes the full multimodal RAG pipeline."""
        image_analysis = self.analyze_image(image_path)
        if not image_analysis:
            return "Sorry, I was unable to analyze the image."

        retrieval_query = f"{image_analysis.get('style', '')} {image_analysis.get('object_type', '')} made of {image_analysis.get('material', '')}"
        retrieved_context = self.retrieve_text_context(retrieval_query)

        final_answer = self.generate_final_response(
            user_question, image_analysis, retrieved_context
        )
        return final_answer
