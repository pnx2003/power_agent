"""Keep a Skills worker useful after an invalid infrastructure outcome."""


def reopen_worker_failures(rows, identifier):
    reopened = 0
    for row in rows:
        if (row.get('worker') == identifier and not row.get('valid')
                and row.get('phase') in ('terminal', 'infrastructure_error')):
            row.update(phase='queued', attempt_limit=len(row.get('attempts', [])) + 2)
            reopened += 1
    return reopened
