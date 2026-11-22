"""Apply component removal to the final controller's search-only recovery as well."""
class Adapter:
    def __init__(self, base, mode):
        self.base,self.mode=base,mode
    def __getattr__(self,name):return getattr(self.base,name)
    def plan(self,messages):
        result=self.base.plan(messages);config=self.base.config
        if self.mode=='constant_intensity' and result['state'].get('search_only_recovery'):
            result['state']['pressure']=1.
            thought=result['thought_parameters']
            thought['temperature']=config.get('thought_anchor',.6)+config['delta']
            thought['presence_penalty']=config.get('thought_presence_anchor',0.)+config['presence']
        if self.mode=='temperature_only':
            for phase in ['thought','action']:
                result[phase+'_parameters']['presence_penalty']=config.get(phase+'_presence_anchor',0.)
        elif self.mode=='presence_only':
            for phase in ['thought','action']:
                result[phase+'_parameters']['temperature']=config.get(phase+'_anchor',.6)
        result['split']=result['thought_parameters']!=result['action_parameters']
        return result
