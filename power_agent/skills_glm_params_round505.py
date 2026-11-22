"""Calibrate the frozen public-feedback controller around GLM's Base anchor."""
class Adapter:
    def __init__(self,controller,config):self.controller=controller;self.config=config
    def plan(self,messages):
        p=self.controller.plan(messages);c=self.config;s=p['state']
        thought=dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20);action=dict(thought)
        stage='glm_base_anchor505'
        if s.get('active'):
            if s.get('active_error_kind')=='precision':
                action['temperature']=c['precision'];stage='glm_precision505'
            else:
                pressure=s.get('pressure',0.)
                thought['temperature']+=c['delta']*pressure
                thought['presence_penalty']=c['presence']*pressure
                stage='glm_explore505'
        p.update(thought_parameters=thought,action_parameters=action,thought_stage=stage,action_stage='glm_stable_action505',split=thought!=action)
        return p
