from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
    HallucinationMetric
)

# ============================================================
# Test Case
# ============================================================

test_case = LLMTestCase(
    input="Create a completed cash bike booking",
    actual_output="Booking created successfully.BookingID is F12345, payment type is cash, driver is bike, state is completed",
    expected_output=" Booking Id is returned",
    context=[
        "Cash bike bookings can be created through App.",
        "BookingID start with T.",
        "Payment type should be cash.",
        "The booking state must be completed."
    ],
    retrieval_context=[
        "Cash bike bookings can be created through App.",
        "BookingID start with T.",
        "Payment type should be cash.",
        "The booking state must be completed."
        "Country supported is SG and INDO"
    ]
)

# ============================================================
# Metrics Configuration
# ============================================================

metrics = [
    ("1. Answer Relevancy Metric", AnswerRelevancyMetric(threshold=0.8)),
    # ("2. Faithfulness Metric", FaithfulnessMetric(threshold=0.8)),
    # ("3. Hallucination Metric", HallucinationMetric(threshold=0.05))
]

# ============================================================
# Execute Metrics
# ============================================================

for metric_name, metric in metrics:
    print("\n" + "=" * 80)
    print(metric_name)
    print("=" * 80)

    metric.measure(test_case)

    print(f"Score  : {metric.score}")
    print(f"Reason : {metric.reason}")