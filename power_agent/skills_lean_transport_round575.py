"""Supply the original public elan installer and pinned Lean release from cache."""
ROOT='http://skillsbench-runtime.local/lean575/'
WRAPPER='''#!/bin/bash
case "${!#}" in
  */leanprover/elan/archive/refs/tags/v3.1.1.zip)
    set -- "${@:1:$#-1}" 'file:///opt/skills-public-elan/elan-v3.1.1.zip';;
  https://github.com/leanprover/elan/releases/latest)
    printf '%s' 'https://github.com/leanprover/elan/releases/tag/v4.2.4';exit 0;;
  https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-unknown-linux-gnu.tar.gz)
    set -- "${@:1:$#-1}" 'file:///opt/skills-public-elan/elan-x86_64-unknown-linux-gnu.tar.gz';;
esac
exec /usr/bin/curl "$@"
'''


def repair(source):
    if '# cached original Lean dependencies575' in source:return source
    start=source.index('RUN curl -L -o /tmp/elan-v3.1.1.zip')
    end=source.index('\nENV PATH=',start)
    original=source[start+4:end]
    fetch='RUN mkdir -p /opt/skills-public-elan/transport'
    for name in ('elan-v3.1.1.zip','elan-x86_64-unknown-linux-gnu.tar.gz','curl'):
        destination='/opt/skills-public-elan/'+('transport/' if name=='curl' else '')+name
        fetch+=' && curl -fLsS --proxy http://172.17.0.1:18831 '+ROOT+name+' -o '+destination
    fetch+=' && chmod 755 /opt/skills-public-elan/transport/curl\n'
    cached='# cached original Lean dependencies575\n'+fetch+'RUN export PATH="/opt/skills-public-elan/transport:$PATH"; '+original+' && rm -rf /opt/skills-public-elan\n'
    source=source[:start]+cached+source[end:]
    name='lean-4.0.0-nightly-2023-06-20-linux.zip'
    destination='/root/.elan/toolchains/leanprover--lean4-nightly---nightly-2023-06-20'
    prepare=('RUN mkdir -p /root/.elan/toolchains /tmp/skills-lean-public575 && '
        'curl -fLsS --proxy http://172.17.0.1:18831 '+ROOT+name+' -o /tmp/skills-lean-public575/toolchain.zip && '
        'unzip -q /tmp/skills-lean-public575/toolchain.zip -d /tmp/skills-lean-public575 && '
        'mv /tmp/skills-lean-public575/'+name.removesuffix('.zip')+' '+destination+' && rm -rf /tmp/skills-lean-public575\n')
    needle='RUN elan toolchain install $(cat /app/workspace/lean-toolchain)'
    assert needle in source
    return source.replace(needle,prepare+needle)
