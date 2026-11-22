"""Use the owned process tree for admission on the shared controller host."""
import os,runpy
os.environ['POWER_ADMISSION_ROOT_PID']=str(os.getpid())
runpy.run_path('/cpfs01/pnx/power_agent/scripts/run_completion_tb_round480.py',run_name='__main__')
