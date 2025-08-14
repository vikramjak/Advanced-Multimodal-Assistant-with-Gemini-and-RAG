import yaml
import logging
from dotenv import load_dotenv

from multimodal_analyzer import MultimodalAnalyzer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_config(config_path="config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    load_dotenv()
    config = load_config()

    image_file = "sample_image.jpg"
    question = "What kind of events would this be suitable for, and how should I care for it?"

    analyzer = MultimodalAnalyzer(config)
    final_answer = analyzer.run_pipeline(image_path=image_file, user_question=question)

    print("\n" + "="*50)
    print(f"USER QUESTION: {question}")
    print(f"IMAGE: {image_file}")
    print("="*50)
    print("\nFINAL ASSISTANT ANSWER:\n")
    print(final_answer)
    print("\n" + "="*50)

if __name__ == "__main__":
    main()
