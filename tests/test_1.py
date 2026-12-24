from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.metrics import FaithfulnessMetric
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.metrics import ContextualRecallMetric
from deepeval.metrics import HallucinationMetric

test_case = LLMTestCase(
    input="Create a completed cash bike booking",
    actual_output="Booking created successfully. Booking id is T123456, payment type is cash, driver is car, state is completed",
    expected_output="Booking Id is returned",
    context=[
    "Cash bike bookings can be created through TDaaS.",
    "Booking IDs start with T.",
    "Payment type should be cash.",
    "The booking state must be completed."

    ],
    retrieval_context=[
     "Cash bike bookings can be created through TDaaS.",
    "Booking IDs start with T.",
    "Payment type should be cash.",
    # "The booking state must be completed."
    "Country supported is SG and INDO"
        
    ]
)
metrics = [AnswerRelevancyMetric(threshold=0.7),
ContextualPrecisionMetric(threshold=0.7),
ContextualRecallMetric(threshold=0.7),
HallucinationMetric(threshold=0.05),
FaithfulnessMetric(threshold=0.7)]

for metric in metrics:
    metric.measure(test_case)
    print(f"{metric.__class__.__name__}:")
    print(metric.score)
    print(metric.reason)
    print("-" * 50)