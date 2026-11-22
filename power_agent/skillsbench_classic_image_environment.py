"""Classic Docker image store for a fresh SkillsBench infrastructure canary."""
from power_agent.skillsbench_environment import SkillsBenchEnvironment


class SkillsBenchClassicImageEnvironment(SkillsBenchEnvironment):
    def _docker_daemon_settings(self,mirrors):
        config=super()._docker_daemon_settings(mirrors)
        config.update(features={'containerd-snapshotter':False},**{'storage-driver':'overlay2'})
        return config
