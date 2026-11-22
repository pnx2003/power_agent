from pathlib import Path
from types import SimpleNamespace
import sys,tempfile,unittest
from unittest.mock import patch
from power_agent.skills_installer_registry_round418 import PATCH_CODE

class RegistryFixTests(unittest.TestCase):
    def test_preserves_pinned_package_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'registry.py'
            original='command="/opt/benchflow/node/bin/npm install -g --prefix /opt/benchflow/js-agents @agentclientprotocol/claude-agent-acp@0.40.0"\n'
            original+='def install(package_spec, package, agent_bin, binary):\n    install_guard = "" if package_spec == package else f"[ -x {agent_bin} ] || "\n'
            p.write_text(original)
            registry=SimpleNamespace(__file__=str(p))
            agents=SimpleNamespace(registry=registry)
            modules={'benchflow':SimpleNamespace(agents=agents),'benchflow.agents':agents,'benchflow.agents.registry':registry}
            with patch.dict(sys.modules,modules):
                exec(PATCH_CODE,{});first=p.read_text();exec(PATCH_CODE,{})
            self.assertEqual(first,p.read_text())
            self.assertIn('--registry=https://registry.npmmirror.com install -g',first)
            self.assertIn('requested_version = package.rsplit',first)
            compile(first,str(p),'exec')
            self.assertIn('@agentclientprotocol/claude-agent-acp@0.40.0',first)
