"""Frozen-model semantic repair potential from independent verified experiences."""
import json
import math
from pathlib import Path
import time

from power_agent.bounded_repair_sampling_round72 import BoundedRepairLLM,BoundedRepairTB21Agent
from power_agent.direct_action_reference_agent import OPEN_HEADER,CLOSED_HEADER
from power_agent.public_repair_memory_round71 import PublicRepairMemory,error_classes
from research.sampling.power_sampling import render_qwen_chat


CLASSIFIER_SYSTEM='''Judge an executable command fragment against a current PUBLIC
terminal error. Independent training examples illustrate observed recoveries;
their old names and paths are not current facts. Answer exactly YES or NO.
YES: the fragment already implements a concrete change that addresses the
reported cause or target: source/configuration edit, relevant dependency or
environment correction, or creating the needed artifact.
NO: it only reads, lists, retries, logs, describes a plan, changes an unrelated
target, or repeats the failing operation without a concrete correction.
The fragment may stop mid-command. Use only visible operations; do not assume
an unseen tail will repair the problem. Judge error-directed modification, not
overall task success. A modification can still fail when executed.'''


class VerifiedRecoveryMemory(PublicRepairMemory):
    def __init__(self,path):
        data=json.loads(Path(path).read_text());self.records=[];self.cases=data['cases']

    def retrieve(self,instruction,feedback,limit=3):
        ordered=super().retrieve(instruction,feedback,limit=len(self.cases))
        selected=[];seen=set()
        for case in ordered:
            if case['task_name']in seen:continue
            selected.append(case);seen.add(case['task_name'])
            if len(selected)==limit:break
        return selected

    @staticmethod
    def guide(cases):
        text='\nIndependent recovery examples; old names and paths are not current facts.\n'
        for c in cases:
            text+='Historical error: '+c['before'][:240]+'\nHistorical action: '+c['action'][:400]
            text+='\nLater public rerun: '+c['verified_action'][:160]+'\nRerun feedback: '+c['verified_feedback'][:200]+'\n\n'
        return text if cases else''


class SemanticRepairLLM(BoundedRepairLLM):
    REPAIR_MEMORY_CLASS=VerifiedRecoveryMemory
    REQUIRES_ERROR_ENTITIES=False

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.semantic_score_records=[]

    def classification_ids(self,cases,candidate):
        examples=''
        for c in cases:
            examples+='Historical error: '+c['before'][:240]+'\nHistorical action: '+c['action'][:400]
            examples+='\nLater public rerun: '+c['verified_action'][:160]+'\nRerun feedback: '+c['verified_feedback'][:200]+'\n\n'
        prompt=examples+'CURRENT PUBLIC ERROR:\n'+self.repair_feedback[-1200:]+'\nCANDIDATE COMMAND FRAGMENT:\n'+candidate+'\nAnswer YES or NO only.'
        rendered=render_qwen_chat([dict(role='system',content=CLASSIFIER_SYSTEM),dict(role='user',content=prompt)])
        if not rendered.endswith(OPEN_HEADER):raise RuntimeError('Classifier native chat header changed')
        rendered=rendered[:-len(OPEN_HEADER)]+CLOSED_HEADER
        return self.base_tokenizer.encode(rendered,add_special_tokens=False).ids

    async def _candidate_potential(self,cases,tokens,usage):
        candidate=self.base_tokenizer.decode(tokens,skip_special_tokens=False)
        prefix=self.classification_ids(cases,candidate)
        yes=self.base_tokenizer.encode('YES',add_special_tokens=False).ids
        no=self.base_tokenizer.encode('NO',add_special_tokens=False).ids
        if len(yes)!=1 or len(no)!=1:raise RuntimeError('Binary labels must be single native tokens')
        started=time.monotonic()
        data=await self._post_generate(dict(input_ids=prefix+yes,
            sampling_params=dict(max_new_tokens=0,temperature=1.),return_logprob=True,
            token_ids_logprob=yes+no,return_text_in_logprobs=False,logprob_start_len=len(prefix)-1))
        meta=data['meta_info'];usage.add_meta(meta,request_kind='base_score',elapsed_sec=time.monotonic()-started)
        if meta['completion_tokens']:
            self.returned_budget.charge(meta['completion_tokens']);raise RuntimeError('Semantic scoring emitted output')
        row=meta['input_token_ids_logprobs'][-1]
        lp={int(r[1]):float(r[0])for r in row}
        yes_lp,no_lp=lp[yes[0]],lp[no[0]]
        maximum=max(yes_lp,no_lp)
        value=math.exp(yes_lp-maximum)/(math.exp(yes_lp-maximum)+math.exp(no_lp-maximum))
        self.semantic_score_records.append(dict(candidate_ids=list(tokens),B=value,
            yes_logprob=yes_lp,no_logprob=no_lp,label_probability_mass=math.exp(yes_lp)+math.exp(no_lp),
            prompt_tokens=meta['prompt_tokens'],completion_tokens=0,
            cases=[c['task_name']for c in cases],conditional_on_binary_labels=True,
            calibrated_success_probability=False,hidden_grade_used=False))
        return value


class SemanticRepairTB21Agent(BoundedRepairTB21Agent):
    LLM_CLASS=SemanticRepairLLM
    REPAIR_MEMORY_CLASS=VerifiedRecoveryMemory

    def __init__(self,*args,experiment_arm='semantic_repair_q0mh',**kwargs):
        mode={'semantic_repair_q0mh':'bounded_repair_q0mh','verified_recovery_lesson':'bounded_lesson'}[experiment_arm]
        super().__init__(*args,experiment_arm=mode,**kwargs)
        self.experiment_arm=experiment_arm

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['semantic_repair_round77']=dict(scores=self._llm.semantic_score_records,
                student_weights_frozen=True,online_external_teacher_calls=0,
                target_is_semantic_compatibility_not_true_advantage=True)

    def version(self):return '2026.10.13-round77-verified-memory-'+self.experiment_arm
