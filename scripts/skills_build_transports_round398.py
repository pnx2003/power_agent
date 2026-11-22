import pathlib,re,json,shutil,argparse

SETUP="""# reliable transports round398
ENV PIP_INDEX_URL=http://skillsbench-cache.local/pypi/simple PIP_TRUSTED_HOST="skillsbench-cache.local files.pythonhosted.org" UV_INDEX_URL=http://skillsbench-cache.local/pypi/simple PIP_DEFAULT_TIMEOUT=120 UV_HTTP_TIMEOUT=120
RUN printf 'Acquire::Retries "5";\\nAcquire::http::Timeout "60";\\nAcquire::https::Timeout "60";\\n' > /etc/apt/apt.conf.d/80-retry-round398 && find /etc/apt -type f \\( -name '*.list' -o -name '*.sources' \\) -exec sed -i -e 's|https://deb.debian.org/debian|http://deb.debian.org/debian|g' -e 's|https://security.debian.org|http://security.debian.org|g' -e 's|https://archive.ubuntu.com|http://archive.ubuntu.com|g' -e 's|https://security.ubuntu.com|http://security.ubuntu.com|g' {} +
"""

LEAN_ASSET_ROOT575='http://skillsbench-runtime.local/lean575/'
def repair_lean(source):
    if '# cached original Lean dependencies575' in source:return source
    start=source.index('RUN curl -L -o /tmp/elan-v3.1.1.zip')
    end=source.index('\nENV PATH=',start)
    original=source[start+4:end]
    fetch='RUN mkdir -p /opt/skills-public-elan/transport'
    for name in ('elan-v3.1.1.zip','elan-x86_64-unknown-linux-gnu.tar.gz','curl'):
        destination='/opt/skills-public-elan/'+('transport/' if name=='curl' else '')+name
        fetch+=' && curl -fLsS --proxy http://172.17.0.1:18831 '+LEAN_ASSET_ROOT575+name+' -o '+destination
    fetch+=' && chmod 755 /opt/skills-public-elan/transport/curl\n'
    cached='# cached original Lean dependencies575\n'+fetch+'RUN export PATH="/opt/skills-public-elan/transport:$PATH"; '+original+' && rm -rf /opt/skills-public-elan\n'
    source=source[:start]+cached+source[end:]
    name='lean-4.0.0-nightly-2023-06-20-linux.zip'
    destination='/root/.elan/toolchains/leanprover--lean4-nightly---nightly-2023-06-20'
    prepare=('RUN mkdir -p /root/.elan/toolchains /tmp/skills-lean-public575 && '
        'curl -fLsS --proxy http://172.17.0.1:18831 '+LEAN_ASSET_ROOT575+name+' -o /tmp/skills-lean-public575/toolchain.zip && '
        'unzip -q /tmp/skills-lean-public575/toolchain.zip -d /tmp/skills-lean-public575 && '
        'mv /tmp/skills-lean-public575/'+name.removesuffix('.zip')+' '+destination+' && rm -rf /tmp/skills-lean-public575\n')
    needle='RUN elan toolchain install $(cat /app/workspace/lean-toolchain)'
    assert needle in source
    return source.replace(needle,prepare+needle)


def repair(root,ca_file=pathlib.Path('/etc/ssl/certs/ca-certificates.crt')):
 changed=[]
 for p in pathlib.Path(root).glob('*/environment/Dockerfile'):
  s=p.read_text()
  # Retain the same packages and repositories. Bootstrap TLS trust before the
  # first apt download, using the worker host's installed certificate bundle.
  if 'apt-get' not in s:continue
  if p.parent.parent.name=='lean4-proof':s=repair_lean(s)
  if p.parent.parent.name=='pdf-excel-diff':
   for name in ('employees_current.xlsx','employees_backup.pdf'):
    s=re.sub(r'https://raw\.githubusercontent\.com/[^\s\\]+/'+re.escape(name),'http://skillsbench-runtime.local/'+name,s)
  if p.parent.parent.name=='fix-build-google-auto':
   s=re.sub(r'https://raw\.githubusercontent\.com/[^\s\\]+/jdk_switcher\.sh','http://skillsbench-runtime.local/jdk-switcher575.sh',s)
  if p.parent.parent.name=='python-scala-translation' and '# coursier transport round526' not in s:
   # Use the same Maven artifacts through the existing worker download channel.
   transport=('# coursier transport round526\n'
       'ENV COURSIER_REPOSITORIES=https://repo.maven.apache.org/maven2 '
       'JAVA_OPTS="-Dhttp.proxyHost=172.17.0.1 -Dhttp.proxyPort=18831 -Dhttps.proxyHost=172.17.0.1 -Dhttps.proxyPort=18831"\n')
   lines=s.splitlines(True);first=next(i for i,line in enumerate(lines) if line.strip().upper().startswith('FROM '));lines.insert(first+1,transport);s=''.join(lines)
  if p.parent.parent.name=='python-scala-translation':
   flags=' -J-Dhttp.proxyHost=172.17.0.1 -J-Dhttp.proxyPort=18831 -J-Dhttps.proxyHost=172.17.0.1 -J-Dhttps.proxyPort=18831'
   if '# explicit coursier transport round546' not in s:
    s=s.replace('./cs setup --yes','./cs'+flags+' setup --yes').replace('./cs install scala:2.13.12 scalac:2.13.12','./cs'+flags+' install scala:2.13.12 scalac:2.13.12')
    s+="\n# explicit coursier transport round546\n"
  if p.parent.parent.name=='organize-messy-files':
   s=s.replace('https://arxiv.org/pdf/','http://skillsbench-runtime.local/arxiv-papers526/')
  if not ca_file.is_file():raise RuntimeError('Worker CA bundle is missing')
  s=s.replace('PIP_TRUSTED_HOST=skillsbench-cache.local,files.pythonhosted.org','PIP_TRUSTED_HOST="skillsbench-cache.local files.pythonhosted.org"')
  for index in ['https://mirrors.huaweicloud.com/repository/pypi/simple','https://mirrors.aliyun.com/pypi/simple','https://pypi.tuna.tsinghua.edu.cn/simple']:
   s=s.replace(index,'http://skillsbench-cache.local/pypi/simple')
  s=s.replace('https://mirrors.aliyun.com/debian','http://deb.debian.org/debian')
  # Cache the same Apache archive bytes once on the controller, rather than
  # making every VM open a slow end-to-end download independently.
  for host in ('dlcdn.apache.org','archive.apache.org'):
   s=s.replace('https://'+host+'/', 'http://'+host+'/')
  # Replace old injected transport blocks and apply trust only to build
  # stages that actually run apt. BugSwarm source stages may lack /etc/apt.
  s=re.sub(r'(?m)^# TLS trust bootstrap round405\nCOPY \.skillsbench-ca-round405\.crt /etc/ssl/certs/ca-certificates\.crt\n','',s)
  s=re.sub(r'(?m)^# reliable transports round398\nENV [^\n]*\nRUN [^\n]*\n','',s)
  bundle='.skillsbench-ca-round405.crt'
  shutil.copyfile(ca_file,p.parent/bundle)
  trust='# TLS trust bootstrap round405\nCOPY '+bundle+' /etc/ssl/certs/ca-certificates.crt\n'
  lines=s.splitlines(True)
  stages=[i for i,line in enumerate(lines) if line.strip().upper().startswith('FROM ')]
  for index in reversed(range(len(stages))):
   first=stages[index];last=stages[index+1] if index+1<len(stages) else len(lines)
   if 'apt-get' in ''.join(lines[first:last]):lines.insert(first+1,trust+SETUP)
  ignore=p.parent/'.dockerignore'
  content=ignore.read_text() if ignore.exists() else ''
  if '!'+bundle not in content:ignore.write_text(content+'\n!'+bundle+'\n')
  # A Dockerfile-specific ignore takes precedence over .dockerignore.
  specific=p.with_name(p.name+'.dockerignore')
  if specific.exists() and '!'+bundle not in specific.read_text():
   specific.write_text(specific.read_text()+'\n!'+bundle+'\n')
  p.write_text(''.join(lines));changed.append(p.parent.parent.name)
 return dict(patched=len(changed),tasks=changed,certificate_verification=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=pathlib.Path,default=pathlib.Path('/tmp/skillsbench-official/tasks'))
 args=parser.parse_args();print(json.dumps(repair(args.root)))
