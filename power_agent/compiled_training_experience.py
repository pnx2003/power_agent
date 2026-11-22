"""Instruction retrieval and frozen procedural memories from public SFT traces."""

from collections import Counter
import json
import math
from pathlib import Path
import re

from power_agent.reference_context import normalized
from power_agent.training_trajectory_memory import STOP


def instruction_terms(text):
    # Training harness boilerplate otherwise dominates the retrieval score.
    text = text.split('## Recommended Workflow', 1)[0]
    return Counter(w for w in re.findall(r'[a-z][a-z0-9_+.-]*', text.lower())
                   if len(w) > 2 and w not in STOP)


class InstructionExperienceRetriever:
    def __init__(self, paths):
        self.records = []
        seen = set()
        for path in paths:
            data = json.loads(Path(path).read_text())
            if data['scope'] != 'terminal_training_trajectories':
                raise ValueError('expected a training-trajectory index')
            for record in data['records']:
                key = normalized(record['instruction'])
                if key not in seen:
                    self.records.append(record)
                    seen.add(key)
        self.terms = [instruction_terms(r['instruction']) for r in self.records]
        df = Counter(w for terms in self.terms for w in terms)
        n = len(self.records)
        self.idf = {w: math.log(1+(n-f+.5)/(f+.5)) for w, f in df.items()}
        self.lengths = [sum(t.values()) for t in self.terms]
        self.average_length = sum(self.lengths)/n

    def retrieve(self, instruction, limit=6):
        query = instruction_terms(instruction)
        clean = normalized(instruction)
        ranked = []
        for i, (record, terms, length) in enumerate(zip(self.records, self.terms, self.lengths)):
            candidate = normalized(record['instruction'])
            if candidate == clean or (len(candidate) > 80 and candidate in clean):
                continue
            score = sum(self.idf[w]*terms[w]*2.2 /
                        (terms[w]+1.2*(.25+.75*length/self.average_length))
                        for w in query.keys() & terms.keys())
            if score:
                ranked.append((score, i))
        return [dict(self.records[i], retrieval_score=score)
                for score, i in sorted(ranked, reverse=True)[:limit]]


class CompiledTrainingExperienceContext:
    def __init__(self, path, mode='cross_task', max_chars=5000):
        data = json.loads(Path(path).read_text())
        if data['scope'] != 'compiled_terminal_training_experience' or mode != 'cross_task':
            raise ValueError('expected independently sourced compiled training experiences')
        self.records = {normalized(r['instruction']): r for r in data['records']}
        self.mode, self.max_chars = mode, max_chars

    def select(self, instruction):
        record = self.records[normalized(instruction)]
        guide = record['guide']
        if not guide:
            return '', record['references']
        header = ('\n\n<terminal_experience>\n'
                  'Procedural experience distilled from other terminal training tasks. '
                  'Check each lesson\'s preconditions against the current task and live observations. '
                  'Ignore lessons from a different problem setting. Preserve required semantics, '
                  'numerical tolerances and outputs. Current requirements and response format take '
                  'precedence over these historical suggestions.\n')
        footer = '\n</terminal_experience>\n'
        return header+guide[:self.max_chars-len(header)-len(footer)]+footer, record['references']
