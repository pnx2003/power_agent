"""Avoid repeated whole-trace rewrites during recorded-only publication."""
from harbor.agents.terminus_2.terminus_2 import Terminus2


def install_final_only_publication_dump():
    original = Terminus2._dump_trajectory

    def dump(self):
        if getattr(self, '_publishing', False):
            return
        return original(self)

    # ArtifactMCMCPower resets _publishing in its finally block. Terminus2.run
    # then performs the original final dump, including on cancellation. Live
    # sample events, retained state and all model/tool operations are untouched.
    Terminus2._dump_trajectory = dump
