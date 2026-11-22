"""Expand the visible native action prefix while retaining the round77 critic."""
from power_agent.semantic_repair_sampling_round77 import SemanticRepairLLM, SemanticRepairTB21Agent


class ExpandedSemanticRepairLLM(SemanticRepairLLM):
    REPAIR_PREFIX_TOKENS = 2048


class ExpandedSemanticRepairTB21Agent(SemanticRepairTB21Agent):
    LLM_CLASS = ExpandedSemanticRepairLLM

    def __init__(self, *args, experiment_arm='semantic_repair_q0mh2048', **kwargs):
        if experiment_arm != 'semantic_repair_q0mh2048':
            raise ValueError(experiment_arm)
        super().__init__(*args, experiment_arm='semantic_repair_q0mh', **kwargs)
        self.experiment_arm = experiment_arm

    def version(self):
        return '2026.10.13-round81-semantic-q0-MH-prefix2048'
