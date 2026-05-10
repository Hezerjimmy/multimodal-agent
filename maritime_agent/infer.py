from models.reasoning_agent import ReasoningAgent
from models.decision_agent import DecisionAgent


reasoning_agent = ReasoningAgent()
decision_agent = DecisionAgent()

visual_result = {
    'ship_type': 'cargo',
    'speed_estimation': 55
}

ais_result = {
    'ship_type': 'fishing'
}

hallucination_score = 0.82

reasoning_log = reasoning_agent.reasoning(
    visual_result,
    ais_result,
    hallucination_score
)

report = decision_agent.decision(
    reasoning_log,
    hallucination_score
)

print(report)
