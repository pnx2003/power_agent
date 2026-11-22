"""Retain per-task SkillsBench transport and add original resource readback."""
import shlex
from scripts.tb21_classic_store_recovery_round89 import ClassicStoreEnvironment
from power_agent.skillsbench_verifier_mapped_environment import SkillsBenchVerifierMappedArchiveEnvironment
from power_agent.skillsbench_interactive_lifetime_environment import SkillsBenchInteractiveLifetimeArchiveEnvironment
from power_agent.skillsbench_verifier_python_environment import SkillsBenchVerifierPythonArchiveEnvironment
from power_agent.skillsbench_prepared_network_environment import SkillsBenchPreparedNetworkArchiveEnvironment
from power_agent.skillsbench_archive_environment import SkillsBenchArchiveEnvironment
from power_agent.skillsbench_lean_installer_transport_environment import SkillsBenchLeanInstallerTransportArchiveEnvironment
from power_agent.skillsbench_suricata_dnf_environment import SkillsBenchSuricataDNFArchiveEnvironment
class SkillsResourceFlags:
    def _container_process_override(self):
        before,after=super()._container_process_override()
        if '--cpus ' not in before:
            before='--cpus '+shlex.quote(str(self.task_env_config.cpus))+' --memory '+shlex.quote(str(self.task_env_config.memory_mb)+'m')+' '+before
        return before,after

for base in [SkillsBenchVerifierMappedArchiveEnvironment,SkillsBenchInteractiveLifetimeArchiveEnvironment,SkillsBenchVerifierPythonArchiveEnvironment,SkillsBenchPreparedNetworkArchiveEnvironment,SkillsBenchArchiveEnvironment,SkillsBenchLeanInstallerTransportArchiveEnvironment,SkillsBenchSuricataDNFArchiveEnvironment]:
 name='Audited'+base.__name__
 globals()[name]=type(name,(SkillsResourceFlags,base,ClassicStoreEnvironment),{'__module__':__name__})
