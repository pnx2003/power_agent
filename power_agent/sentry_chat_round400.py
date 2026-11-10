"""Sentry adapter for OpenAI tool histories; transport remains harness-owned."""
import json

from power_agent.sentry_paper_round400 import Cycle, Sentry
from power_agent.paper_history_round455 import PublicHistory


def cycles_from_messages(messages):
    cycles = []
    for i, message in enumerate(messages):
        if message.get('role') != 'assistant':
            continue
        following = []
        for next_message in messages[i + 1:]:
            if next_message.get('role') == 'assistant':
                break
            if next_message.get('role') in ('tool', 'user'):
                following.append(next_message)
        if not following:
            continue
        cycles.append(Cycle(
            reasoning=str(message.get('reasoning_content') or message.get('content') or ''),
            action=message.get('tool_calls') or message.get('content'),
            observation=following))
    return cycles


def validate_tool_calls(message, tools):
    """Validate before execution, using the benchmark-supplied tool schemas."""
    from jsonschema import ValidationError, validate
    functions = {tool['function']['name']: tool['function'] for tool in tools}
    for call in message.get('tool_calls') or []:
        function = call.get('function', {})
        if function.get('name') not in functions:
            return 'Unsupported tool: ' + str(function.get('name'))
        try:
            arguments = json.loads(function.get('arguments', ''))
            validate(arguments, functions[function['name']].get('parameters', {}))
        except (ValueError, ValidationError) as error:
            return str(error)
    return None


class SentryChat:
    def __init__(self, objective, schema, playbook, call, emit):
        self.engine = Sentry(objective, schema, playbook, call, emit)
        self.observed = 0
        self.interventions = []
        self.history = PublicHistory()

    async def prepare(self, messages):
        messages,branch = self.history.reconcile(messages)
        if branch:
            old=self.engine
            await old.finalize()
            self.engine=Sentry(old.objective,old.schema,old.playbook,old.call,old.emit)
            self.observed=0;self.interventions=[]
        cycles = cycles_from_messages(messages)
        if len(cycles) < self.observed:
            raise RuntimeError('Sentry needs unabridged public cycles; history was compacted')
        guidance = None
        for cycle in cycles[self.observed:]:
            guidance = await self.engine.observe(cycle)
            self.observed += 1
        if guidance:
            self.interventions.append((len(messages), guidance))
        return guidance

    def actor_messages(self, messages):
        messages=self.history.messages or messages
        result = []
        for index in range(len(messages) + 1):
            for boundary, guidance in self.interventions:
                if boundary == index:
                    result.append(dict(role='user', content=guidance))
            if index < len(messages):
                result.append(messages[index])
        return result
