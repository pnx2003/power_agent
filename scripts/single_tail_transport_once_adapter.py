"""Pre-model exact-EOF upload retry; no actor/scorer/verifier changes."""
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from scripts.cache_tmax_native_training_images import import_native_image as _base_import_native_image

SAVED_UPLOAD_EOF = 'Upload exception: [SSL: UNEXPECTED_EOF_WHILE_READING] unexpected eof while reading (_ssl.c:2580)'
PROXIES = ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY')


def sanitize(error):
    return re.sub(r'https?://[^\s\"\']+', '[redacted URL]', str(error))


def upload_exact_EOF_once(upload, local, remote, ledger, **kwargs):
    """Each SDK call opens local from zero and requests a fresh signed URL.

    SDK returns bytes_sent=0 on PUT exceptions regardless of bytes actually
    transmitted. Preserve that reported value, with physical bytes unknown.
    """
    local=Path(local)
    for attempt in (1,2):
        start=time.monotonic()
        with Path(ledger).open('a')as f:
            f.write(json.dumps(dict(event='upload_started',at=datetime.now(timezone.utc).isoformat(),
                attempt=attempt,monotonic_start=start,archive=str(local),archive_bytes=local.stat().st_size,
                physical_bytes_sent=None,TLS_verification_unchanged=True,six_proxies_unset=True))+'\n')
        try:
            result=upload(str(local),remote,**kwargs)
        except Exception as error:
            event=dict(event='upload_finished',at=datetime.now(timezone.utc).isoformat(),attempt=attempt,
                elapsed_seconds=time.monotonic()-start,archive=str(local),archive_bytes=local.stat().st_size,
                success=False,raised_type=type(error).__name__,sanitized_error=sanitize(error),
                reported_bytes_sent=None,physical_bytes_sent=None,retry_eligible=False)
            with Path(ledger).open('a')as f:f.write(json.dumps(event)+'\n')
            raise
        message=getattr(result,'error_message',None)
        eligible=getattr(result,'success',False) is False and message==SAVED_UPLOAD_EOF
        event=dict(event='upload_finished',at=datetime.now(timezone.utc).isoformat(),attempt=attempt,
            elapsed_seconds=time.monotonic()-start,archive=str(local),archive_bytes=local.stat().st_size,
            success=bool(result.success),http_status=getattr(result,'http_status',None),
            request_id_upload_url=getattr(result,'request_id_upload_url',None),
            request_id_sync=getattr(result,'request_id_sync',None),
            reported_bytes_sent=getattr(result,'bytes_sent',None),physical_bytes_sent=None,
            physical_bytes_caveat='Unknown on failure; SDK byte0 is not measured traffic.',
            sanitized_error=sanitize(message) if message else None,
            retry_eligible=eligible,retry_will_execute=eligible and attempt==1)
        with Path(ledger).open('a')as f:f.write(json.dumps(event)+'\n')
        if not eligible or attempt==2:return result
    raise AssertionError('Unreachable')


async def import_native_image_once(env,image,record,allow_exported_failed_setup=False):
    for key in PROXIES:os.environ.pop(key,None)
    fs=env._session.file_system
    original=fs.upload_file
    archive=Path(record['archive'])
    ledger=env.trial_paths.trial_dir/'native-image-upload-attempts.jsonl'
    # This instance belongs to one serial pre-model environment import. Preserve
    # the original importer checks/sync/dockerload and restore SDK method even
    # if import fails. No global SDK patch or shared/live-environment mutation.
    def wrapped(local,remote,**kwargs):
        if Path(local)!=archive:return original(local,remote,**kwargs)
        return upload_exact_EOF_once(original,local,remote,ledger,**kwargs)
    fs.upload_file=wrapped
    try:
        return await _base_import_native_image(env,image,record,allow_exported_failed_setup=allow_exported_failed_setup)
    finally:
        fs.upload_file=original
