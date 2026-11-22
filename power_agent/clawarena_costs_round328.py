"""Account for every physical call, including workers without a scenario label."""


def physical_costs(records):
    usage=[r.get('usage') or {} for r in records]
    return dict(requests=len(records),
        input_tokens=sum(u.get('prompt_tokens',0) for u in usage),
        cached_input_tokens=sum((u.get('prompt_tokens_details') or {}).get('cached_tokens',0) for u in usage),
        output_tokens=sum(u.get('completion_tokens',0) for u in usage),
        failed_requests=sum(r.get('status')!=200 for r in records),
        request_seconds=sum(r.get('seconds',0.) for r in records),
        unattributed_requests=sum(not r.get('scenario') for r in records),
        unattributed_input_tokens=sum((r.get('usage') or {}).get('prompt_tokens',0)
                                     for r in records if not r.get('scenario')),
        unattributed_output_tokens=sum((r.get('usage') or {}).get('completion_tokens',0)
                                      for r in records if not r.get('scenario')),
        accounting_revision='round328',
        scope='All calls in this run journal, including unlabelled workers and CLI probes; explicit preflight is separate.')
