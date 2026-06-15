import pandas as pd
import evaluate
from datasets import Dataset

data = {
    "user_input": [
        "What is LangChain?",
        "Who developed ChromaDB?"
    ],
    "response": [
        "LangChain is a framework for developing applications using LLMs.",
        "ChromaDB was developed by Chroma, an open-source company."
    ],
    "reference": [
        "LangChain is an open-source framework for building applications using large language models.",
        "ChromaDB was built by the Chroma team as an open-source vector database."
    ]
}

dataset = Dataset.from_dict(data)

bertscore = evaluate.load("bertscore")

results = bertscore.compute(
    predictions=dataset["response"],
    references=dataset["reference"],
    lang="en",
    model_type="roberta-large"
)

print("\n=== BERTScore Results ===")
print("Precision:", results["precision"])
print("Recall:", results["recall"])
print("F1:", results["f1"])

print("\n=== Average Scores ===")
print("Average Precision:", sum(results["precision"]) / len(results["precision"]))
print("Average Recall:", sum(results["recall"]) / len(results["recall"]))
print("Average F1:", sum(results["f1"]) / len(results["f1"]))