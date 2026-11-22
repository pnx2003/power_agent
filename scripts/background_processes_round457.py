"""Reap tracked helper processes while a benchmark's blocking runner executes."""
import threading
import time

_children=[]
_lock=threading.Lock()
_thread=None


def track(child):
    global _thread
    with _lock:
        _children.append(child)
        if _thread is None:
            _thread=threading.Thread(target=_reap,daemon=True,name='helper-process-reaper')
            _thread.start()
    return child


def _reap():
    while True:
        with _lock:
            _children[:]=[child for child in _children if child.poll() is None]
        time.sleep(1)
