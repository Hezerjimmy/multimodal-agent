class DecisionAgent:

    def __init__(self):
        pass

    def decision(self,
                 reasoning_log,
                 hallucination_score):

        level = 'LOW'

        if hallucination_score > 0.65:
            level = 'MEDIUM'

        if len(reasoning_log) >= 2:
            level = 'HIGH'

        report = {
            'risk_level': level,
            'reasoning': reasoning_log,
            'status': 'warning issued' if level != 'LOW' else 'normal'
        }

        return report
