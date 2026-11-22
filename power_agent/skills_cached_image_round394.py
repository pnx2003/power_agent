"""Use cached task layers from the selected SkillsBench VM image."""
import json
import shlex
from power_agent.skills_image_round430 import selection, session_image

IMAGE_ID, TASKS = selection()


def install(base):
    if getattr(base, '_cached_image_round394', False):
        return
    base._cached_image_round394 = True
    original = base.run_task

    def run_task(session, row, attempt):
        image = 'local/skillsbench-' + row['task'] + ':latest'
        try:
            base.command(session, 'sudo docker image inspect ' + shlex.quote(image) + ' >/dev/null')
        except Exception:
            from pathlib import Path
            manifest=Path('/cpfs01/pnx/power_agent/artifacts/qwen36_finish_repair_round526_20261106/prepared_task_images.json')
            cached=json.loads(manifest.read_text()).get(row['task']) if manifest.exists() else None
            if cached is None:
                if row['task']!='multilingual-video-dubbing':return original(session, row, attempt)
                from power_agent.skills_image_restore_round607 import prepare_official
                image=prepare_official(base,session,row['task'])
            else:
                image=cached['image']
                try:base.command(session,'sudo docker image inspect '+shlex.quote(image)+' >/dev/null')
                except Exception:
                    from power_agent.skills_installer_registry_round418 import ensure_download_proxy
                    ensure_download_proxy(session,base.command,base.D)
                    base.ensure_runtime_space(session)
                    from power_agent.skills_image_restore_round607 import restore
                    restore(base,session,row['task'],cached)
        dockerfile = '/tmp/skillsbench-official/tasks/' + row['task'] + '/environment/Dockerfile'
        response = session.file_system.write_file(dockerfile, 'FROM ' + image + '\n')
        if not response.success:
            raise RuntimeError('Could not select cached task Dockerfile')
        proof = dict(image_id=session_image(session.session_id), selected_image_id=IMAGE_ID,
            session_id=session.session_id, task_image=image, original_worker_session=session.session_id,
            reused_prepared_worker=True, task_payload_and_tests='unchanged',
            dockerfile='Use prebuilt task layers, no remote base pull')
        destination = base.D / 'trials' / row['arm'] / row['task'] / f'attempt{attempt}'
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'cached_image_round394.json').write_text(json.dumps(proof, indent=2) + '\n')
        outcome = original(session, row, attempt)
        outcome['cached_image_round394'] = proof
        return outcome

    base.run_task = run_task
