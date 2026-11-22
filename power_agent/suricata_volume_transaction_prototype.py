"""Task-scoped original Suricata volume snapshots; no actor policy changes.

The native parent stays paused while its writable layer and four mounted trees
are snapshotted. Each existing sibling owns four restored local volumes. The
native live-container promotion/rollback contract is retained unchanged.
"""
from __future__ import annotations

import json
import shlex
import time
import uuid
from dataclasses import dataclass

from pnx.agentbay_env import AgentBayBranchSet
from power_agent.skillsbench_suricata_dnf_environment import SkillsBenchSuricataDNFArchiveEnvironment

DESTINATIONS = frozenset(('/etc/suricata', '/var/lib/suricata',
                          '/var/log/suricata', '/var/run/suricata'))
RESOURCE_FIELDS = ('Memory', 'MemorySwap', 'MemoryReservation', 'NanoCpus',
                   'CpuQuota', 'CpuPeriod', 'CpuShares', 'CpusetCpus', 'PidsLimit')

# Run on the original VM host, using actual inspected local-volume Mountpoints.
# Compare data directly, including metadata and hardlink topology; no hashes.
COMPARE_TREES = r'''
import json,os,stat,sys
from pathlib import Path
def tree(root):
    root=Path(root); rows={}; links={}
    for path in [root,*root.rglob('*')]:
        s=path.lstat(); name=str(path.relative_to(root))
        attrs={k:os.getxattr(path,k,follow_symlinks=False) for k in os.listxattr(path,follow_symlinks=False)}
        rows[name]=(s.st_mode,s.st_uid,s.st_gid,s.st_mtime_ns,
                    os.readlink(path) if stat.S_ISLNK(s.st_mode) else None,
                    s.st_rdev if stat.S_ISCHR(s.st_mode) or stat.S_ISBLK(s.st_mode) else None,attrs)
        if stat.S_ISREG(s.st_mode): links.setdefault((s.st_dev,s.st_ino),[]).append(name)
    topology=sorted(sorted(v) for v in links.values() if len(v)>1)
    return rows,topology
left,right=map(Path,sys.argv[1:3]); a,al=tree(left); b,bl=tree(right)
differences=[name for name in sorted(set(a)|set(b)) if a.get(name)!=b.get(name)]
files=0; byte_count=0
for name in sorted(set(a)&set(b)):
    if stat.S_ISREG(a[name][0]):
        files+=1; p=left/name; q=right/name; byte_count+=p.stat().st_size
        same=True
        with p.open('rb') as x,q.open('rb') as y:
            while True:
                xx=x.read(1048576); yy=y.read(1048576)
                if xx!=yy: same=False; break
                if not xx: break
        if not same: differences.append(name+':bytes')
if al!=bl: differences.append('hardlink_topology')
print(json.dumps(dict(equal=not differences,files=files,bytes=byte_count,
                     differences=differences[:12],metadata='mode/uid/gid/mtime_ns/symlink/device/xattrs/hardlinks')))
sys.exit(bool(differences))
'''


@dataclass
class VolumeTransaction:
    directory: str
    parents: tuple[dict, ...]
    children: tuple[tuple[str, ...], ...]


class SuricataVolumeTransactionPrototype(SkillsBenchSuricataDNFArchiveEnvironment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.task_env_config.docker_image != 'ghcr.io/pnx2003/skillsbench:suricata-custom-exfil-v1.1':
            raise ValueError('This prototype supports only the unchanged original Suricata task image')
        self._volume_transactions: dict[str, VolumeTransaction] = {}
        self._owned_volumes: set[str] = set()
        self.volume_events: list[dict] = []
        self._parent_volumes: tuple[dict, ...] = ()
        self._parent_profile: dict = {}

    async def _after_container_started(self):
        await super()._after_container_started()
        # Own original automatic volumes too, including when a later probe
        # fails before it reaches the first create_branch_set call.
        await self._inspect_branch_parent(self._container_name)

    async def _checked(self, command, timeout_sec=120):
        result = await self._vm_exec(command, timeout_sec=timeout_sec)
        if result.return_code:
            # Do not expose image IDs, credentials or full task file contents.
            raise RuntimeError('Suricata volume transaction command failed (rc='+str(result.return_code)+')')
        return result.stdout or ''

    async def _inspect_branch_parent(self, base):
        data = json.loads(await self._checked('sudo docker inspect '+shlex.quote(base), 30))[0]
        mounts = data['Mounts']; networks = data['NetworkSettings']['Networks']
        declared = set(data['Config'].get('Volumes') or {})
        if declared != DESTINATIONS or {m['Destination'] for m in mounts} != DESTINATIONS or len(mounts) != 4:
            raise RuntimeError('Original Suricata image declarations and four mounted destinations must match')
        if not data['State']['Running'] or data['State']['Paused']:
            raise RuntimeError('Branch parent must be running and unpaused before branching')
        if networks == {}:
            network_mode = 'none'
        elif set(networks) == {'bridge'}:
            network_mode = 'bridge'
        else:
            raise RuntimeError('Unsupported live network attachments')
        parents = []
        for mount in sorted(mounts, key=lambda m:m['Destination']):
            if mount['Type'] != 'volume' or mount.get('Driver') != 'local' or not mount['RW']:
                raise RuntimeError('Only original writable local Docker volumes are supported')
            name = mount['Name']
            volume = json.loads(await self._checked('sudo docker volume inspect '+shlex.quote(name),30))[0]
            if volume['Driver'] != 'local' or volume.get('Scope') != 'local' or volume.get('Options'):
                raise RuntimeError('Custom/remote local volume options are unsupported')
            users = (await self._checked('sudo docker ps -a --filter '+shlex.quote('volume='+name)+
                                        ' --format '+shlex.quote('{{.Names}}'),30)).splitlines()
            if users != [base] or volume['Mountpoint'] != mount['Source']:
                raise RuntimeError('Source volume must belong exclusively to the original parent')
            parents.append(dict(name=name, source=volume['Mountpoint'], destination=mount['Destination']))
            self._owned_volumes.add(name)
        self._parent_volumes = tuple(parents)
        self._parent_profile = {k:data['HostConfig'].get(k) for k in RESOURCE_FIELDS}
        return json.dumps(mounts), network_mode

    def _resource_flags(self):
        fields = {'Memory':'--memory','MemorySwap':'--memory-swap',
                  'MemoryReservation':'--memory-reservation','CpuQuota':'--cpu-quota',
                  'CpuPeriod':'--cpu-period','CpuShares':'--cpu-shares',
                  'CpusetCpus':'--cpuset-cpus','PidsLimit':'--pids-limit'}
        flags=[]
        for field, option in fields.items():
            value=self._parent_profile.get(field)
            if value: flags += [option,str(value)]
        if self._parent_profile.get('NanoCpus'):
            flags += ['--cpus',format(self._parent_profile['NanoCpus']/1_000_000_000,'.9f')]
        return ' '.join(shlex.quote(v) for v in flags)

    async def compare_volume_trees(self, left, right):
        return json.loads(await self._checked('sudo python3 -c '+shlex.quote(COMPARE_TREES)+
                         ' '+shlex.quote(left)+' '+shlex.quote(right),120))

    async def _restore_child_volumes(self, transaction, index):
        flags=[]; results=[]
        for position,(parent,name) in enumerate(zip(transaction.parents,transaction.children[index])):
            await self._checked('sudo docker volume create '+shlex.quote(name),30)
            data=json.loads(await self._checked('sudo docker volume inspect '+shlex.quote(name),30))[0]
            archive=transaction.directory+'/'+str(position)+'.tar'
            await self._checked('sudo tar --numeric-owner --same-owner --same-permissions --acls '
                "--xattrs --xattrs-include='*' --selinux --sparse -xpf "+shlex.quote(archive)+
                ' -C '+shlex.quote(data['Mountpoint']),120)
            results.append(await self.compare_volume_trees(parent['source'],data['Mountpoint']))
            flags += ['--mount', 'type=volume,src='+name+',dst='+parent['destination']+',volume-nocopy']
        self.volume_events.append(dict(event='four_child_volume_trees_equal',index=index,
            files=sum(r['files'] for r in results),bytes=sum(r['bytes'] for r in results),metadata_equal=True))
        return ' '.join(shlex.quote(v) for v in flags)

    async def create_branch_set(self, branch_count, *, idle_tmux_session=None):
        if branch_count != 2:
            raise ValueError('The original two sibling slots are required')
        if self._container_name is None:
            raise RuntimeError('Cannot branch before task startup')
        async with self._branch_lock:
            if self._active_branch_set is not None:
                raise RuntimeError('Another branch transaction is active')
            base=self._container_name
            mounts_json,network_mode=await self._inspect_branch_parent(base)
            hostname=await self._inspect_branch_parent_hostname(base)
            token=uuid.uuid4().hex[:16]
            shell=None
            if idle_tmux_session is not None:
                await self._wait_for_idle_tmux_tree(base,idle_tmux_session,timeout_sec=self._branch_idle_wait_timeout_sec)
                shell=await self._capture_idle_tmux_shell_state(base,idle_tmux_session,token)
            image='harbor-branch-snapshot-'+token+':latest'
            branches=tuple('harbor-branch-'+token+'-'+str(i) for i in range(2))
            child_names=tuple(tuple('suricata-vtx-'+token+'-'+str(i)+'-'+str(j)
                                    for j in range(4)) for i in range(2))
            tx=VolumeTransaction('/tmp/suricata-vtx-'+token,self._parent_volumes,child_names)
            self._volume_transactions[image]=tx
            self._owned_volumes.update(name for row in child_names for name in row)
            pause_attempted=False; started=time.monotonic()
            try:
                pause_attempted=True
                await self._pause_branch_parent(base)
                image_id=(await self._checked('sudo docker commit --pause=false '+shlex.quote(base)+
                                              ' '+shlex.quote(image),600)).strip().splitlines()[-1]
                await self._checked('sudo mkdir -p '+shlex.quote(tx.directory),30)
                for position,parent in enumerate(tx.parents):
                    await self._checked("sudo tar --format=pax --pax-option=delete=atime,delete=ctime "
                        "--numeric-owner --acls --xattrs --xattrs-include='*' --selinux --sparse -cpf "+
                        shlex.quote(tx.directory+'/'+str(position)+'.tar')+' -C '+shlex.quote(parent['source'])+' .',120)
                archive_bytes=int((await self._checked('sudo du -sb '+shlex.quote(tx.directory),30)).split()[0])
                for index,branch in enumerate(branches):
                    flags=await self._restore_child_volumes(tx,index)
                    await self._checked('sudo docker run -d --name '+shlex.quote(branch)+
                        ' --hostname '+shlex.quote(hostname)+' --network '+shlex.quote(network_mode)+
                        ' -it --restart no '+self._resource_flags()+' '+flags+' '+shlex.quote(image),120)
                    child=json.loads(await self._checked('sudo docker inspect '+shlex.quote(branch),30))[0]
                    profile={k:child['HostConfig'].get(k) for k in RESOURCE_FIELDS}
                    expected={p['destination']:name for p,name in zip(tx.parents,child_names[index])}
                    actual={m['Destination']:m.get('Name') for m in child['Mounts']}
                    if child['Image']!=image_id or not child['State']['Running'] or profile!=self._parent_profile or actual!=expected:
                        raise RuntimeError('Restored sibling must match snapshot, original resource profile and independent mounts')
                result=AgentBayBranchSet(token=token,base_container=base,snapshot_image=image,
                    snapshot_image_id=image_id,branch_containers=branches,network_mode=network_mode,
                    parent_mounts_json=mounts_json,canonical_shell_state=shell)
                self._active_branch_set=result
                self.volume_events.append(dict(event='mount_aware_branch_set_ready',seconds=time.monotonic()-started,
                    archive_bytes=archive_bytes,parent_paused=True,children=2,independent_volumes=8,
                    resources_preserved=True,network_mode=network_mode))
                return result
            except BaseException:
                if pause_attempted:
                    await self._complete_branch_cleanup(self._cleanup_branch_transaction(
                        base,branches,image,restore_parent=True))
                raise

    async def _gc_owned_volumes(self):
        removed=0
        for name in sorted(self._owned_volumes):
            exists=await self._vm_exec('sudo docker volume inspect '+shlex.quote(name)+' >/dev/null 2>&1',timeout_sec=30)
            if exists.return_code:
                self._owned_volumes.discard(name); continue
            refs=await self._checked('sudo docker ps -a --filter '+shlex.quote('volume='+name)+
                                     ' --format '+shlex.quote('{{.Names}}'),30)
            if not refs.strip():
                await self._checked('sudo docker volume rm '+shlex.quote(name),30)
                self._owned_volumes.discard(name); removed+=1
        return removed

    async def _cleanup_branch_transaction(self, base, branches, image, *, restore_parent):
        # Native cleanup handles verified live-container adoption and rollback.
        # Reference checks retain selected volumes even after its rename.
        try:
            await super()._cleanup_branch_transaction(base,branches,image,restore_parent=restore_parent)
        finally:
            removed=await self._gc_owned_volumes()
            tx=self._volume_transactions.get(image)
            if tx:
                await self._checked('sudo rm -rf -- '+shlex.quote(tx.directory),30)
                self._volume_transactions.pop(image,None)
            self.volume_events.append(dict(event='volume_transaction_cleanup',removed_owned_volumes=removed,
                retained_owned_volumes=len(self._owned_volumes),parent_restored=restore_parent))

    async def _cleanup_owned_before_stop(self):
        if self._active_branch_set is not None:
            await self.discard_branch_set(self._active_branch_set)
        if self._container_name:
            await self._checked('sudo docker rm -f '+shlex.quote(self._container_name),60)
        removed=await self._gc_owned_volumes()
        for tx in list(self._volume_transactions.values()):
            await self._checked('sudo rm -rf -- '+shlex.quote(tx.directory),30)
        self._volume_transactions.clear()
        self.volume_events.append(dict(event='final_owned_volume_cleanup',removed_owned_volumes=removed,
                                       retained_owned_volumes=len(self._owned_volumes)))

    async def stop(self, delete):
        try:
            if self._session:
                await self._complete_branch_cleanup(self._cleanup_owned_before_stop())
        finally:
            await super().stop(delete)
