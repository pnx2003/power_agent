"""Run a Python operation through the authenticated DLC container terminal."""
import argparse
import asyncio
import base64
import json
import re
from pathlib import Path
import shlex
import subprocess

import aiohttp


async def _run_python(job,source,timeout=45):
    pod=job+'-master-0'
    api=subprocess.run(['aliyun','pai-dlc','GET',f'/api/v1/jobs/{job}/pods/{pod}/webterminal','--IsShared','true'],capture_output=True,text=True,timeout=20)
    if api.returncode:raise RuntimeError('DLC terminal API failed: '+api.stderr[:400])
    url=json.loads(api.stdout)['WebTerminalUrl']
    encoded=base64.b64encode(source.encode()).decode()
    wrapper=('import base64,traceback\nprint("__DLC_OPERATION_BEGIN__",flush=True)\nresult=0\ntry:\n exec(compile(base64.b64decode('+repr(encoded)+'),"remote_operation","exec"),{"__name__":"__main__"})\n'
        'except BaseException:\n traceback.print_exc();result=1\nprint("__DLC_OPERATION_COMPLETE__",result,flush=True)')
    command='python3 -u -c '+shlex.quote(wrapper)+'\n'
    async with aiohttp.ClientSession(trust_env=False) as session:
        async with session.ws_connect(url,timeout=aiohttp.ClientWSTimeout(ws_receive=timeout,ws_close=1)) as socket:
            await socket.receive(timeout=5)
            await socket.send_json(dict(operation='stdin',data='stty -echo\n'))
            await socket.receive(timeout=5)
            await socket.send_json(dict(operation='stdin',data=command))
            output='';deadline=asyncio.get_running_loop().time()+timeout
            end=None
            while end is None:
                message=await socket.receive(timeout=max(.1,deadline-asyncio.get_running_loop().time()))
                if message.type==aiohttp.WSMsgType.TEXT:
                    event=json.loads(message.data)
                    if event.get('operation')=='stdout':
                        output+=event.get('data','')
                        Path('/tmp/dlc_terminal_last_output_round134.txt').write_text(output)
                    end=re.search(r'\r?\n__DLC_OPERATION_COMPLETE__ ([01])\r?\n',output)
                elif message.type in (aiohttp.WSMsgType.CLOSE,aiohttp.WSMsgType.CLOSED,aiohttp.WSMsgType.ERROR):
                    raise RuntimeError('DLC terminal closed before operation completed')
            begin=re.search(r'\r?\n__DLC_OPERATION_BEGIN__\r?\n',output)
            body=output[begin.end():end.start()] if begin else output[:end.start()]
            if end.group(1)!='0':raise RuntimeError('Remote operation failed:\n'+body)
            return body.replace('\r\n','\n')


async def run_python(job,source,timeout=45):
    async with asyncio.timeout(timeout+10):
        return await _run_python(job,source,timeout)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);parser.add_argument('--python-file',type=Path,required=True)
    args=parser.parse_args();print(asyncio.run(run_python(args.job,args.python_file.read_text())))

if __name__=='__main__':main()
