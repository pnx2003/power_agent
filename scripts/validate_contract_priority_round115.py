"""Change only comparator objective: binding requirements precede style.

Retrospective prompt adaptation after inspecting a failure, not an untouched test.
"""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import validate_historical_trajectory_selection_round108 as experiment
SOURCE=experiment.OUT
DEST=ROOT/'artifacts/contract_priority_selection_round115_20261015'
ADDITION='''
Treat every explicit original-task constraint as binding. Do not prefer a candidate
that violates the allowed modification scope merely because its engineering style
seems cleaner, and do not speculate that an evaluator will ignore that constraint.
Conversely, do not invent an unstated ban on workarounds. Evaluate the FINAL state:
later edits can invalidate earlier successful tests. If evidence cannot distinguish
the attempts, say so rather than manufacture a preference.
'''


async def main():
    DEST.mkdir(exist_ok=False)
    for name in ['public_index.json','public_pairs.json','analysis_labels.json','analysis_pairs.json']:
        (DEST/name).write_bytes((SOURCE/name).read_bytes())
    (DEST/'public_candidates').symlink_to(SOURCE/'public_candidates',target_is_directory=True)
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    system=experiment.PAIR_SYSTEM+ADDITION
    protocol.update(registered_at=datetime.now(timezone.utc).isoformat(),
        method='Binding original task requirements before engineering/style preferences; final-state evidence.',
        source_public_records=str(SOURCE),prompts=dict(pair=system),
        planned_variants=['pair_reasoned'],change='Only the comparator system instruction.',
        adaptation_trigger='The original comparator acknowledged a forbidden main.o edit but still preferred it.',
        hypothesis='Does making the binding constraints explicit improve within-task selection?',
        analysis_scope='Retrospective adaptation; task labels are not inference inputs. No fresh-policy improvement claim.',
        paired_order='Reuse the same randomized A/B order as the existing comparator.',
        reverse_order_confirmation_required_before_positive_claim=True)
    experiment.save(DEST/'protocol.json',protocol)
    experiment.OUT=DEST;experiment.PAIR_SYSTEM=system
    await experiment.run(['pair_reasoned'])


if __name__=='__main__':asyncio.run(main())
