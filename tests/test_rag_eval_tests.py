import json 
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    HallucinationMetric,
)

# DATASET_PATH = "datasets/multi_agent_rag_eval_traces_with_expected_output.jsonl"

metrics = [
    # AnswerRelevancyMetric(threshold=0.7),
    # FaithfulnessMetric(threshold=0.7),
    # ContextualPrecisionMetric(threshold=0.7),
    ContextualRecallMetric(threshold=0.7),
    # HallucinationMetric(threshold=0.3),
]

test_cases = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for line in file:
        trace = json.loads(line)

        test_case = LLMTestCase(
            input=trace["user_input"],

            actual_output=json.dumps(
                trace["llm_response"]["final_response"],
                indent=2
            ),

            expected_output=json.dumps(
                trace["expected_output"],
                indent=2
            ),

            retrieval_context=[
                chunk["text"]
                for chunk in trace["retrieved_context"]
            ],

            context=[
                chunk["text"]
                for chunk in trace["retrieved_context"]
            ],
        )

        test_cases.append(test_case)

evaluate(
    test_cases=test_cases,
    metrics=metrics
)