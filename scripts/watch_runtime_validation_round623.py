"""Publish the fixed paired runtime pilot as it completes, including failures."""
import time
from scripts import seed_expansion_round621 as queue


def main():
    protocol=queue.read(queue.D/'runtime_validation_round623.json')
    jobs=protocol['jobs']
    while True:
        result={}
        complete=True
        for domain in ['tb','skills']:
            selected=[j for j in jobs if j['domain']==domain]
            values={j['arm']:queue.score_rows(j) for j in selected}
            common=set.intersection(*(set(v) for v in values.values()))
            rows=[]
            for j in selected:
                v=values[j['arm']];done=len(v)==j['planned'];complete=complete and done
                rows.append(dict(arm=j['arm'],completed=len(v),planned=j['planned'],
                    score=100*sum(x[0] for x in v.values())/len(v) if v else None,
                    common_task_score=100*sum(v[t][0] for t in common)/len(common) if common else None,
                    folder=j['folder']))
            result[domain]=dict(common_tasks=len(common),arms=rows)
        queue.write(queue.D/'runtime_validation_results_round623.json',dict(at=time.time(),complete=complete,benchmarks=result,
            interpretation='Same twelve tasks and seed1718, unchanged Base/FCD policies. Shared background load is not isolated. A pilot diagnoses runtime effects; full benchmark efficacy is not established.'))
        if complete:return
        time.sleep(30)


if __name__=='__main__':main()
