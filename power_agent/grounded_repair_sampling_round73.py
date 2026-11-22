"""Transfer observed edit operations attached to public error entities."""
import json
from pathlib import Path
import re

from power_agent.public_repair_memory_round71 import PublicRepairMemory, error_entities
from power_agent.bounded_repair_sampling_round72 import BoundedRepairLLM, BoundedRepairTB21Agent


def grounded_error_entities(text):
    entities = set(error_entities(text))
    patterns = (
        r'(?:^|\n)[^\n:]+:(?: line \d+:)?\s+([^:\s]+): (?:command not found|Permission denied|No such file or directory)',
        r'(?:fatal error:|cannot statx? [\x27\x22])\s*([^:\s\x27\x22]+)(?:[\x27\x22])?: No such file or directory',
    )
    for pattern in patterns:
        entities.update(re.findall(pattern, text))
    return sorted(entities)


EDIT_PATTERNS = {
    'create_directory': r'\bmkdir\s+(?:-[\w-]+\s+)*',
    'install_package': r'\b(?:pip(?:3)?|apt(?:-get)?|npm|conda)\s+install\b',
    'change_permission': r'\b(?:chmod|chown)\s+',
    'set_environment': r'\bexport\s+\w+=',
    'edit_text': r'\bsed\s+(?:-[\w]+\s+)*-i\b|\b(?:perl|sed)\s+-[\w]*i[\w]*\b',
    'write_file': r'(?<![>\d])>{1,2}\s*[^&\s]|\.write_text\s*\(|\.write_bytes\s*\(|open\s*\([^\n]*[\x27\x22][wa][b+]?[\x27\x22]',
    'copy_file': r'\b(?:cp|mv|ln|touch)\s+',
}


def entity_edits(action, entities):
    """Conservative lexical relation within a shell/code statement, no execution."""
    # Prefixes can be incomplete JSON and contain literal escaped newlines.
    text = action.replace('\\n', '\n').replace('\\"', '"')
    edits = set()
    def attached_to(target):
        return any(re.search(r'(?<![\w.-])' + re.escape(entity.rstrip('/'))
                             + r'(?![\w.-])', target)
                   for entity in entities if entity.rstrip('/'))
    for statement in re.split(r'\n|&&|\|\||;', text):
        if not attached_to(statement):
            continue
        for operation, pattern in EDIT_PATTERNS.items():
            if operation == 'write_file':
                targets = re.findall(r'(?<![>\d])>{1,2}\s*([^&\s<>]+)', statement)
                targets += re.findall(r'open\s*\(([^,\n]+),\s*[\x27\x22][wa][b+]?[\x27\x22]', statement)
                targets += re.findall(r'Path\s*\(([^\n]+?)\)\.(?:write_text|write_bytes)\s*\(', statement)
                if any(attached_to(target) for target in targets):
                    edits.add(operation)
            elif re.search(pattern, statement):
                edits.add(operation)
    return edits


class GroundedRepairMemory(PublicRepairMemory):
    def __init__(self, index_path):
        data = json.loads(Path(index_path).read_text())
        if data.get('scope') == 'full_success_grounded_recovery':
            self.records = []
            self.cases = data['cases']
            self.unfiltered_case_count = data['resolved_error_transitions']
            return
        super().__init__(index_path)
        self.unfiltered_case_count = len(self.cases)
        retained = []
        for case in self.cases:
            edits = entity_edits(case['action'], grounded_error_entities(case['before']))
            if edits:
                retained.append(dict(case, edit_operations=sorted(edits)))
        self.cases = retained

    @staticmethod
    def compatibility(cases, action_text, feedback=''):
        edits = entity_edits(action_text, grounded_error_entities(feedback))
        if not cases or not edits:
            return 0.
        return sum(len(edits.intersection(case['edit_operations']))
                   / len(case['edit_operations']) for case in cases) / len(cases)


class GroundedRepairLLM(BoundedRepairLLM):
    REPAIR_MEMORY_CLASS = GroundedRepairMemory
    ERROR_ENTITIES = staticmethod(grounded_error_entities)


class GroundedRepairTB21Agent(BoundedRepairTB21Agent):
    LLM_CLASS = GroundedRepairLLM
    REPAIR_MEMORY_CLASS = GroundedRepairMemory

    def version(self):
        return '2026.10.13-round73-grounded-edit-bounded-thought-prefix-MH'
