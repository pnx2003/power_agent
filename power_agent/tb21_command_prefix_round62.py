"""Apply the registered local power update to native command suffixes."""
from power_agent.action_prefill_reference_agent import ActionPrefillTokenizer
from power_agent.tb21_local_sampling_round61 import TB21LocalSamplingAgent


class CommandPrefixPowerAgent(TB21LocalSamplingAgent):
    def __init__(self, *args, **kwargs):
        kwargs.pop('experiment_arm', None)
        super().__init__(*args, experiment_arm='mh128', **kwargs)
        self.experiment_arm = 'prefill_mh128'
        self._llm.tokenizer = ActionPrefillTokenizer(self._llm.tokenizer)
        self._llm.action_prefill_mode = True

    @classmethod
    def name(cls):
        return 'tb21-command-prefix-power-round62'

    def version(self):
        return '2026.10.13-round62-input-command-prefix-local-MH'
