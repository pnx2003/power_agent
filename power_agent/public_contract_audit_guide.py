"""Frozen experience policy with public contract checks and observed completion."""
from power_agent.practical_experience_mh import PracticalExperienceMH


PUBLIC_CONTRACT_AUDIT='''

Before the final empty-command confirmation, run a compact executable check
derived only from the ORIGINAL task and actual public environment. Compare exact
requested output contents, paths, interfaces and numerical constraints against
the current deliverables. Prefer explicit assertions and actual output over
file existence, plausible formatting, or a statement that everything is done.
For explicitly supplied text or code, check the requested content rather than
adding wrappers or silently relaxing it. Check running services with a fresh
client and leave the required service available. Do not inspect hidden grader
files. Read the check output in the next response. Repair a concrete mismatch
using the original task, then recheck the affected behavior. Keep this final
check small; preserve already working parts. If no commands are needed because
the complete contract is already observed to hold, use an empty commands list.
'''


class PublicContractAuditGuide(PracticalExperienceMH):
    def __init__(self,*args,**kwargs):
        # DiagnosticExperiencePower disables MH after parent validation.
        kwargs.update(sampling_mode='guide',experience_use_guide=True)
        super().__init__(*args,**kwargs)

    def version(self):return '2026.10.11-research-public-contract-audit-guide1'

    def _sampling_target(self):
        return 'frozen experience-guided actor with executable public completion audit and observed final command feedback; adaptive feedback policy, no Gibbs or MH sample claim'

    def _get_completion_confirmation_message(self,terminal_output):
        return super()._get_completion_confirmation_message(terminal_output)+PUBLIC_CONTRACT_AUDIT

    def _transition_after_turn(self,turn,terminal_output,pending_completion):
        prompt,pending,terminal=super()._transition_after_turn(turn,terminal_output,pending_completion)
        if terminal and any(command.keystrokes.strip() for command in turn.commands):
            # The commands already executed. Their output must be available to
            # the next actor decision before the final empty confirmation.
            self._event('completion_commands_require_observation',sample_id=turn.sample_id,
                terminal_output=terminal_output,commands_already_executed=True,
                hidden_reward_used_online=False)
            return self._get_completion_confirmation_message(terminal_output),True,False
        return prompt,pending,terminal
