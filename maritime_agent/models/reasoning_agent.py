class ReasoningAgent:

    def __init__(self):
        pass

    def reasoning(self,
                  visual_result,
                  ais_result,
                  hallucination_score):

        reasoning_log = []

        if hallucination_score > 0.65:
            reasoning_log.append(
                '视觉模态与AIS存在明显语义冲突'
            )

        if visual_result['ship_type'] != ais_result['ship_type']:
            reasoning_log.append(
                '船舶类型不一致'
            )

        if visual_result['speed_estimation'] > 50:
            reasoning_log.append(
                '疑似异常高速行为'
            )

        if len(reasoning_log) == 0:
            reasoning_log.append('未发现明显异常')

        return reasoning_log
