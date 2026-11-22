"""Wait for the requested model before admitting another expensive VM rollout."""
import os
import time

def wait_for_model(job):
    import httpx
    headers={}
    if job['tag']=='glm':headers['Authorization']='Bearer '+os.environ['GLM145_API_KEY']
    with httpx.Client(trust_env=False,timeout=4,headers=headers) as client:
        while True:
            for endpoint in job['endpoints']:
                try:
                    response=client.get(endpoint+'/v1/models');response.raise_for_status()
                    if job['served_model'] in [row['id'] for row in response.json()['data']]:return
                except (httpx.HTTPError,ValueError):pass
            time.sleep(15)
