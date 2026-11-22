"""Keep generated extraction sources for diagnosis before verifier execution."""
import json
from scripts.infra_support_round289 import RefillEnvironment


class HybridExperimentEnvironment(RefillEnvironment):
    async def prepare_verifier(self):
        if self.infrastructure_task=='model-extraction-relu-logits':
            directory=self.trial_paths.trial_dir/'generated-sources';directory.mkdir(exist_ok=True)
            records=[]
            for name in ['steal.py','forward.py','stolen_A1.npy']:
                try:
                    await self.download_file('/app/'+name,directory/name)
                    records.append(dict(file=name,saved=True))
                except Exception as error:records.append(dict(file=name,saved=False,error=repr(error)))
            (directory/'capture.json').write_text(json.dumps(records,indent=2)+'\n')
        await super().prepare_verifier()
