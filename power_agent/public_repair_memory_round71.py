"""Observable recovery transitions from author-labelled successful training tasks."""
from collections import Counter
import json
import math
from pathlib import Path
import re

from power_agent.reference_context import normalized


ERROR_PATTERNS={
    'missing_module':r'^\s*(?:ModuleNotFoundError|ImportError):',
    'missing_command':r'^.*(?:command not found|not found: command)',
    'missing_path':r'^.*(?:No such file or directory|FileNotFoundError:)',
    'permission':r'^.*(?:Permission denied|PermissionError:)',
    'name_error':r'^\s*NameError:',
    'syntax':r'^\s*(?:SyntaxError|IndentationError):',
    'type_value':r'^\s*(?:TypeError|ValueError|IndexError|KeyError|AttributeError):',
    'compiler':r'^.*(?:fatal error:|error: (?:expected|cannot|could not|no matching))',
}
COMMAND_FEATURES=('pip install','apt-get install','apt install','mkdir','chmod','chown',
                  'python','python3','gcc','g++','cmake','make','cargo','rustc','sed',
                  'grep','find','ls','cd','git','curl','wget','cat','echo','export')


def error_classes(text):
    return {key for key,pattern in ERROR_PATTERNS.items()
            if re.search(pattern,text,re.MULTILINE)}


def action_features(text):
    lower=text.lower()
    return {name for name in COMMAND_FEATURES
            if re.search(r'(?<![\w.-])'+re.escape(name)+r'(?![\w.-])',lower)}


def error_entities(text):
    entities=[]
    patterns=(r"No module named ['\"]([^'\"]+)['\"]",
              r"name ['\"]([^'\"]+)['\"] is not defined",
              r"(?:No such file or directory|Permission denied): ['\"]([^'\"]+)['\"]",
              r"(?:cannot access|can't open file) ['\"]([^'\"]+)['\"]",
              r"^\s*(?:bash|sh): (?:line \d+: )?([^:\s]+): (?:command )?not found")
    for pattern in patterns:entities.extend(re.findall(pattern,text,re.MULTILINE))
    return sorted(set(entity for entity in entities if entity))


class PublicRepairMemory:
    def __init__(self,index_path):
        self.records=json.loads(Path(index_path).read_text())['records']
        self.cases=[]
        for record in self.records:
            if record['quality']!='author_success_subset_not_locally_reverified':continue
            for segment in record['segments']:
                if segment['kind']!='recovery':continue
                text=segment['text']
                before=text.split('Earlier feedback: ',1)[1].split('\nDecision: ',1)[0]
                action=text.split('\nAction: ',1)[1].split('\nObserved feedback: ',1)[0]
                after=text.split('\nObserved feedback: ',1)[1]
                resolved=error_classes(before)-error_classes(after)
                features=action_features(action)
                if not resolved or not features:continue
                self.cases.append(dict(task_name=record['task_name'],instruction=record['instruction'],
                    error_classes=sorted(resolved),features=sorted(features),
                    before=before,action=action,after=after,trajectory=record['trajectory'],
                    source=record['source'],quality=record['quality']))

    def retrieve(self,instruction,feedback,limit=3):
        observed=error_classes(feedback)
        terms=set(re.findall(r'[a-z][a-z0-9_+.-]{2,}',(instruction+' '+feedback).lower()))
        ranked=[]
        for case in self.cases:
            if not observed.intersection(case['error_classes']):continue
            old=normalized(case['instruction']);current=normalized(instruction)
            if old==current or(len(old)>80 and old in current):continue
            previous=set(re.findall(r'[a-z][a-z0-9_+.-]{2,}',(case['instruction']+' '+case['before']).lower()))
            score=len(terms.intersection(previous))/math.sqrt(max(1,len(previous)))
            ranked.append((score,case))
        return [case for score,case in sorted(ranked,key=lambda pair:pair[0],reverse=True)[:limit]]

    @staticmethod
    def compatibility(cases,action_text,feedback=''):
        present=action_features(action_text)
        entities=error_entities(feedback)
        if not cases or not entities:return 0.
        entity_hit=any(entity.lower()in action_text.lower()or
                       (len(Path(entity).name)>2 and Path(entity).name.lower()in action_text.lower())
                       for entity in entities)
        if not entity_hit:return 0.
        # A bounded, interpretable action-dependent potential, not a calibrated
        # success probability. It measures overlap with observable recoveries.
        return sum(len(present.intersection(case['features']))/max(1,len(case['features']))
                   for case in cases)/len(cases)

    @staticmethod
    def guide(cases):
        if not cases:return ''
        text='\nIndependent successful-training recovery examples matched to a CURRENT public error. Adapt procedures to current requirements; historical names and paths are not current facts.\n'
        for case in cases:
            text+='Public earlier feedback: '+case['before'][:350]+'\nHistorical recovery action: '+case['action'][:450]+'\nPublic later feedback: '+case['after'][:350]+'\n'
        return text
