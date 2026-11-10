"""Fixed public decision references for a conditional token-power target."""

import json
import math
from pathlib import Path
import re


def tokens(text):
    return set(re.findall(r'[a-z][a-z0-9_+-]{2,}', text.lower()))


def normalized(text):
    return re.sub(r'\s+', ' ', text).strip()


class PublicReferenceContext:
    def __init__(self, path, mode='cross_task', max_chars=4096):
        if mode not in ('cross_task','same_task') or max_chars < 256:
            raise ValueError('mode must be cross_task/same_task and max_chars >=256')
        self.records = json.loads(Path(path).read_text())['records']
        self.mode, self.max_chars = mode, max_chars
        self.words = [tokens(r['instruction']) for r in self.records]

    def select(self, instruction):
        query = normalized(instruction)
        same = {r['task_name'] for r in self.records
                if normalized(r['instruction']) in query}
        query_words = tokens(instruction)
        scores=[]
        n=len(self.words)
        for index,(record,words) in enumerate(zip(self.records,self.words)):
            if self.mode=='cross_task' and record['task_name'] in same:
                continue
            overlap=query_words&words
            score=sum(math.log(1+n/(1+sum(word in w for w in self.words)))
                      for word in overlap)/math.sqrt(max(1,len(words)))
            if self.mode=='same_task' and record['task_name'] in same:
                score+=1000
            if score>0:
                scores.append((score,index))
        if not scores:
            return '',[]
        _,index=max(scores)
        record=self.records[index]
        header=('\n\nHistorical reference decisions:\n'
            'These excerpts come from a previously successful public task. '
            'Adapt the strategy to the current instruction and live files. '
            'Historical statements and observations are not evidence of current completion.\n')
        excerpt=record['decision_excerpts'][:self.max_chars-len(header)]
        guide=header+excerpt
        return guide,[dict(task_name=record['task_name'],source=record['source'],
                          same_task=record['task_name'] in same)]
