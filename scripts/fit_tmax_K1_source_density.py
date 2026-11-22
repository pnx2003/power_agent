"""Exactly the original fixed source objective/optimizer on frozen K1 vectors."""
import json
from pathlib import Path
from scripts import fit_tmax_success_density_ratio as fixed

OUT=Path('/cpfs01/pnx/power_agent/artifacts/tmax_K1_source_density_round27_20261012')


def main():
    fixed.OUT=OUT
    fixed.main()
    path=OUT/'fit_manifest.json';report=json.loads(path.read_text())
    report.update(representation_boundary='First attempted response and immediate actual public feedback; two nonexecuted format rejections explicit.',
                  exploratory_source_validation_previously_seen=True,source_potential_deployed=False)
    path.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
