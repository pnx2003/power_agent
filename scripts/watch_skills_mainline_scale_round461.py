"""Refresh frozen search selections and matched qualification gates."""
import time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.report_skills_mainline_scale_round461 import main
if __name__=='__main__':
    while True:
        main();time.sleep(60)
