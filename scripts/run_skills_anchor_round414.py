"""Use the unchanged Skills resume harness with separately registered anchors."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_skills_resume_round389 as resume
from power_agent import progress_sampling_round355 as sampling
from power_agent.skills_anchor_profiles_round414 import install,ANCHORS
install(sampling)
resume.runner.POLICIES=(*resume.runner.POLICIES,*ANCHORS)

if __name__=='__main__':resume.runner.main()
