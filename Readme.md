# Advanced Multimodal Assistant with Gemini Vision and RAG

This project showcases a sophisticated multimodal AI system that understands both images and text to answer user queries. It combines the power of a native multimodal model (Google's Gemini Pro Vision) with a text-based Retrieval-Augmented Generation (RAG) system for comprehensive understanding.

## Core Technical Architecture:

*   **Native Multimodal Input:** The system directly feeds the image data along with a text prompt to the **Gemini 1.0 Pro Vision** model. This allows the LLM to "see" the image and perform complex reasoning based on its visual content.
*   **Hybrid RAG System:**
    1.  **Visual Analysis:** The Gemini model first generates a detailed, structured description of the image content (e.g., item type, style, material).
    2.  **Textual Retrieval:** This generated description is then used as a query to a **text-only vector store** (built from `product_descriptions.txt`). This retrieves related textual information, such as product specs, care instructions, or marketing copy.
    3.  **Final Synthesis:** The LLM receives the original query, the image, and the retrieved text context to synthesize a final, highly informed answer.
*   **Object-Oriented & Config-Driven:** The logic is encapsulated in a `MultimodalAnalyzer` class and driven by a `config.yaml` file for clean, maintainable code.
*   **Structured Output:** Demonstrates prompting the LLM to return a structured JSON object for the initial image analysis, a key technique for reliable AI pipelines.

This architecture represents a cutting-edge approach to building assistants that can reason about and discuss physical objects or scenes.

## Setup

1.  **Clone & Setup Environment:**
    ```
    git clone <your-repo-url>
    cd advanced_multimodal_assistant
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **API Keys & Auth:**
    *   Create a `.env` file and add your Google AI API Key:
        ```
        GOOGLE_API_KEY="your_google_ai_api_key_here"
        ```

3.  **Add Sample Content:**
    *   Place an image of a product in the directory (e.g., `sample_image.jpg`).
    *   Add relevant text descriptions to `product_descriptions.txt`. For example, if your image is of a leather jacket, add details about different jacket styles, materials, and care tips.

## How to Run

Execute the main script from your terminal:
