import json
from power_agent import qwen_two_node_round411 as routing


def test_revived_hosts_keep_direct_routes_and_other_retired_hosts_still_fall_back(tmp_path, monkeypatch):
    config = tmp_path / 'routing.json'
    config.write_text(json.dumps(dict(revived_hosts=['109.22.128.147', '109.22.128.168'])))
    monkeypatch.setattr(routing, 'ROUTE', config)
    endpoints = ['http://109.22.128.147:18600', 'http://109.22.128.168:18600',
                 'http://109.22.128.160:18600', 'http://109.22.128.169:18600']
    assert routing.endpoints(endpoints) == [endpoints[0], endpoints[1], routing.LOCAL, endpoints[3]]
