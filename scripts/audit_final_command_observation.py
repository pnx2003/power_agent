"""Read-only final-command visibility audit; surface errors are not Q labels."""
import json
import re
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

from harbor.agents.terminus_2.terminus_2 import TerminusJSONPlainParser

from scripts.run_research_expanded_boundary import ROOT,MANIFEST


def main():
    m=json.loads(MANIFEST.read_text());records=[];parser=TerminusJSONPlainParser()
    for c in m['cells']:
        if c['arm'] not in ['guide','original_no_search','original_completion_hard','reasoned_original_hard','reasoned_guided_hard']:continue
        paths=list(Path(c['job']).glob('*/agent/cumulative_mcmc_events.jsonl'))
        if not paths:continue
        rows=[json.loads(x) for x in paths[-1].read_text().splitlines()]
        for row in rows:
            if row['event']!='sample' or not row['terminal']:continue
            body=parser.parse_response(row['response']);assert not body.error
            meaningful=any(x.keystrokes.strip() for x in body.commands)
            output=row['terminal_output']
            signals=re.findall(r'AssertionError|Traceback \(most recent call last\)|FAILED|\b[1-9][0-9]* failed\b|ModuleNotFoundError',output)
            records.append(dict(arm=c['arm'],host=c['host'],task=c['task'],seed=c['seed'],job=c['job'],
                result_reward=c.get('result',{}).get('reward'),sample_id=row['sample_id'],
                terminal_commands_executed=meaningful,terminal_output_chars=len(output),
                actor_observed_final_command_output_before_close=not meaningful,
                surface_error_strings=signals,public_output_tail=output[-1800:] if signals else None))
    summary={}
    for arm in sorted({x['arm'] for x in records}):
        rs=[x for x in records if x['arm']==arm]
        summary[arm]=dict(terminal_trajectories=len(rs),final_commands_not_followed_by_actor_observation=sum(x['terminal_commands_executed'] for x in rs),
            unread_final_output_with_surface_error_strings=sum(bool(x['surface_error_strings']) for x in rs))
    out=dict(at=datetime.now(timezone.utc).isoformat(),records=records,summary=summary,
        scope='Protocol visibility only. Surface error strings can be expected negative tests or demonstrations; not verified task failures or counterfactual Q. Nonterminal attempts omitted.')
    p=ROOT/'artifacts/final_command_observation_audit_20261011.json';p.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(at=out['at'],summary=summary,surface_signal_cases=[{k:r[k] for k in ['arm','host','task','seed','surface_error_strings','public_output_tail']} for r in records if r['surface_error_strings']])))


if __name__=='__main__':main()
