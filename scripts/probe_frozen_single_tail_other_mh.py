"""Exercise the paid two-head controller and actual frozen GPU scorer together."""
import asyncio
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from scripts import probe_round25_same_slot_single_tail_offline as offline
import power_agent

ROOT = Path('/cpfs01/pnx/power_agent')
power_agent.__path__.append(str(ROOT/'power_agent'))
from power_agent.frozen_initial_head_single_tail import FrozenInitialHeadSingleTail
from scripts.frozen_initial_head_potential_client import DEFAULT_SOCKET


class IntegrationOwner(offline.FakeOwner):
    _choose = FrozenInitialHeadSingleTail._choose
    _score_heads = FrozenInitialHeadSingleTail._score_heads
    _save_selector_record = FrozenInitialHeadSingleTail._save_selector_record


async def main():
    directory = ROOT/'artifacts/frozen_single_tail_other_mh_controller_probe_L8192_round26_20261012'
    directory.mkdir(exist_ok=False)
    records = []
    for seed in (17, 2026102601):
        actor = offline.make_owner('mh_kappa1', None, seconds=10.)
        actor.returned_budget = offline.ReturnedTokenBudget(8192)
        actor._llm.returned_budget = actor.returned_budget
        actor.__class__ = IntegrationOwner
        actor._other_index_proposal = True
        actor._selection_rng = random.Random(seed)
        actor._selector_model = 'openai/Qwen/Qwen3.5-35B-A3B'
        actor._scorer_socket = DEFAULT_SOCKET
        actor._scorer_timeout_seconds = 30.
        actor.logs_dir = directory/str(seed)/'agent'
        actor.logs_dir.mkdir(parents=True)
        await offline.execute(actor)
        actor._save_selector_record()
        record = actor.prototype_record
        selection = record['selection']
        ledger = record['paid_ledger']
        chosen = record['selected_role']
        assert selection['proposal'] == 1-selection['initial']
        assert selection['kappa'] == 1
        assert set(actor.session.advances) == {chosen}
        assert ledger['heads'] == [2, 6]
        assert ledger['scorer'] == 0 and ledger['selected_tail'] == 3
        assert ledger['paid_total'] == actor.returned_budget.used == 11
        assert ledger['paid_total'] <= ledger['limit']
        assert record['frozen_scorer']['client_elapsed_seconds'] > 0
        assert actor._llm is actor.models[chosen]
        assert not actor._prototype_workers[1-chosen]._retained.turns
        records.append(dict(seed=seed, selection=selection, selected_role=chosen,
                            paid_ledger=ledger,
                            scorer_client_seconds=record['frozen_scorer']['client_elapsed_seconds'],
                            only_selected_native_tools=True,
                            chosen_raw_head_and_controller_adopted=True))
    result = dict(at=datetime.now(timezone.utc).isoformat(), passed=True,
                  cases=records, real_local_encoder_calls=len(records),
                  actor_endpoint_calls=0, VM_calls=0, labels_read=False,
                  scope='Fake generation and external environment with real frozen scorer; validates paid controller integration, not native VM or model accuracy')
    (directory/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, cases=len(records), real_local_encoder_calls=len(records), report=str(directory/'report.json'))))


if __name__ == '__main__':
    asyncio.run(main())
