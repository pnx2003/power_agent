"""Finite public-reference differential checks; no hidden grader or program synthesis."""
import argparse
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import time


def version(path):
    try:
        stat=Path(path).stat()
        return [stat.st_mtime_ns,stat.st_size]
    except FileNotFoundError:
        return None


def signed32(value):
    value&=0xffffffff
    return value-0x100000000 if value>=0x80000000 else value


def boundary_inputs(oracle):
    values=[-2147483648,-2147483647,-1,0,1,2147483646,2147483647]
    receipt=dict(disassembly_available=False,extracted_immediates=[])
    try:
        result=subprocess.run(['objdump','-d',oracle],capture_output=True,text=True,timeout=2)
    except (FileNotFoundError,subprocess.TimeoutExpired):
        return values,receipt
    if result.returncode!=0:return values,receipt
    # Immediate values in observed comparisons are heuristics, not a proof of
    # raw-input predicates or full branch coverage. Keep a bounded set.
    immediate=[]
    for match in re.finditer(r'\b(?:cmp|test)\w*\s+\$0x([0-9a-fA-F]{1,8})\b',result.stdout):
        number=signed32(int(match.group(1),16))
        if number not in immediate:immediate.append(number)
        if len(immediate)>=64:break
    for number in immediate:
        values.extend(signed32(number+delta) for delta in [-1,0,1])
    receipt.update(disassembly_available=True,extracted_immediates=immediate,
        full_branch_coverage_proven=False)
    return list(dict.fromkeys(values)),receipt


def invoke(argv,data,deadline):
    remaining=deadline-time.monotonic()
    if remaining<=0:return dict(status='check_deadline',stdout=b'')
    try:
        result=subprocess.run(argv,input=data,capture_output=True,timeout=min(2.,remaining))
    except subprocess.TimeoutExpired:
        return dict(status='process_timeout',stdout=b'')
    except OSError as error:
        return dict(status='process_unavailable',stdout=b'',error=str(error))
    return dict(status='returned',code=result.returncode,stdout=result.stdout,
        stderr=result.stderr[-200:])


def line_body(output):
    # Preserve meaningful whitespace. Normalize only one terminal line separator.
    if output.endswith(b'\r\n'):return output[:-2]
    if output.endswith(b'\n'):return output[:-1]
    return output


def check(config):
    started=time.monotonic();deadline=started+config.get('deadline_seconds',10)
    before=version(config['candidate_path'])
    result=dict(mode=config['mode'],seed=config['seed'],candidate_version=before,
        status='not_ready',tested=0,mismatch_count=0,examples=[],
        reference_is_public=True,hidden_grader_used=False)
    if before is None or not Path(config['oracle_argv'][0]).is_file():return result
    if config['mode']=='binary_i32_f32' and not os.access(config['candidate_path'],os.X_OK):return result
    rng=random.Random(config['seed'])
    if config['mode']=='binary_i32_f32':
        values,analysis=boundary_inputs(config['oracle_argv'][0])
        values+= [rng.randint(-2147483648,2147483647) for _ in range(config.get('random_count',256))]
        result['input_generation']=dict(analysis,boundary_inputs=len(values)-config.get('random_count',256),
            random_inputs=config.get('random_count',256),uniform_random_miss_probability_scope='For a fixed error set of mass epsilon, fresh IID random samples miss it with probability (1-epsilon)^m. Heuristic boundary inputs are not IID and are reported separately.')
        data=b''.join(struct.pack('<i',value)for value in values)
        expected=invoke(config['oracle_argv'],data,deadline)
        got=invoke(config['candidate_argv'],data,deadline)
        if expected['status']!='returned' or expected['code']!=0 or len(expected['stdout'])!=4*len(values):
            result.update(status='reference_unavailable_or_protocol_mismatch')
        elif got['status']!='returned':
            result.update(status='candidate_check_unavailable',candidate_status=got['status'])
        elif got['code']!=0:
            result.update(status='candidate_runtime_error',candidate_exit_code=got['code'],
                candidate_error=got['stderr'].decode(errors='replace'))
        elif len(got['stdout'])!=len(expected['stdout']):
            result.update(status='violation',tested=len(values),mismatch_count=None,
                examples=[dict(kind='output_length',input_count=len(values),expected_bytes=len(expected['stdout']),actual_bytes=len(got['stdout']))])
        else:
            errors=[]
            for index,value in enumerate(values):
                target=expected['stdout'][index*4:index*4+4];actual=got['stdout'][index*4:index*4+4]
                if target!=actual:errors.append(dict(input_int32=value,expected_float32_hex=target.hex(),actual_float32_hex=actual.hex()))
            result.update(status='violation'if errors else'passed_finite_checks',tested=len(values),
                mismatch_count=len(errors),examples=errors[:3])
    elif config['mode']=='text_line':
        alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        # This adapter's public contract is ASCII alphanumeric, length 1..1000.
        inputs=['a','A','0','abc','ABC','aZ09','a'*1000,'Z0'*500]
        inputs += [''.join(rng.choice(alphabet)for _ in range(rng.randint(1,1000)))for _ in range(config.get('random_count',64))]
        result['input_generation']=dict(random_count=config.get('random_count',64),
            known_valid_ascii_alphanumeric_length_1_to_1000=True,terminal_line_separator_normalized=True)
        errors=[];unknown=None
        for value in inputs:
            expected=invoke(config['oracle_argv'],value.encode()+b'\n',deadline)
            got=invoke(config['candidate_argv'],value.encode()+b'\n',deadline)
            if expected['status']!='returned'or expected['code']!=0:
                unknown='reference_unavailable';break
            if got['status']!='returned':unknown='candidate_check_unavailable';break
            if got['code']!=0:unknown='candidate_runtime_error';break
            result['tested']+=1
            target=line_body(expected['stdout']);actual=line_body(got['stdout'])
            if target!=actual:
                errors.append(dict(input_text=value,expected_output_hex=target.hex(),actual_output_hex=actual.hex()))
        # A previously confirmed discrepancy remains a real witness even if
        # later checks are censored. No timeout alone is called a discrepancy.
        result.update(status='violation'if errors else unknown or 'passed_finite_checks',
            mismatch_count=len(errors),examples=errors[:3],censored_reason=unknown)
    else:
        raise ValueError('Unsupported declared public I/O mode')
    after=version(config['candidate_path'])
    result.update(candidate_version_after=after,seconds=time.monotonic()-started,
        all_input_equivalence_proven=False)
    if before!=after:
        result.update(status='candidate_changed_during_check',examples=[])
    return result


def measure_reference(config):
    """Measure public I/O before a candidate exists; never infer missing outputs."""
    started=time.monotonic();deadline=started+config.get('deadline_seconds',10)
    result=dict(mode=config['mode'],status='reference_unavailable',measured_reference_pairs=[],
        reference_is_public=True,hidden_grader_used=False,full_branch_coverage_proven=False,
        all_input_equivalence_proven=False)
    if config['mode']=='binary_i32_f32':
        inputs,analysis=boundary_inputs(config['oracle_argv'][0])
        inputs=list(dict.fromkeys(inputs+config.get('measurement_anchors',[])))
        data=b''.join(struct.pack('<i',n)for n in inputs)
        outcome=invoke(config['oracle_argv'],data,deadline)
        result['input_generation']=analysis
        if outcome['status']=='returned'and outcome['code']==0 and len(outcome['stdout'])==4*len(inputs):
            pairs=[]
            for i,n in enumerate(inputs):
                raw=outcome['stdout'][4*i:4*i+4];bits=int.from_bytes(raw,'little')
                exponent_all_ones=(bits&0x7f800000)==0x7f800000
                classification=('nan'if bits&0x007fffff else'infinity')if exponent_all_ones else'finite'
                row=dict(input_int32=n,output_float32_hex=raw.hex(),ieee_class=classification)
                if classification=='finite':row['measured_float32_value']=struct.unpack('<f',raw)[0]
                pairs.append(row)
            result.update(status='reference_measured',measured_reference_pairs=pairs,tested=len(inputs))
        else:result['execution_status']=outcome['status']
    elif config['mode']=='text_line':
        inputs=['a','A','0','abc','ABC','0123456789','aA0bB1cC2','AZaz09','abcdefghij','aaaaaaaaaa']
        pairs=[]
        for value in inputs:
            outcome=invoke(config['oracle_argv'],value.encode()+b'\n',deadline)
            if outcome['status']!='returned'or outcome['code']!=0:
                result['execution_status']=outcome['status'];break
            raw=line_body(outcome['stdout'])
            row=dict(input_text=value,output_hex=raw.hex())
            try:row['output_text']=raw.decode('utf-8')
            except UnicodeDecodeError:pass
            pairs.append(row)
        result.update(status='reference_measured'if pairs else'reference_unavailable',
            measured_reference_pairs=pairs,tested=len(pairs))
    else:raise ValueError('Unsupported declared public I/O mode')
    result['seconds']=time.monotonic()-started
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config-json',required=True)
    args=parser.parse_args();print(json.dumps(check(json.loads(args.config_json))))


if __name__=='__main__':main()
