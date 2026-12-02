"""Isolated author-service pipelines using chroot, a non-root UID and seccomp.

No Docker daemon or user namespaces are needed. The runtime contains Python
libraries and the public database only, never API keys or reference answers.
Requires Linux root with chroot/setuid capability and libseccomp. No host fallback.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


class IsolatedPipelineExecutor:
    def __init__(self, upstream_root, runtime_root, *, timeout=20):
        self.source = Path(upstream_root).resolve()
        self.runtime = Path(runtime_root).resolve()
        self.timeout = timeout
        self.ready = False

    def prepare(self):
        import sysconfig
        from .service_runtime import AuthorServiceSession
        session = AuthorServiceSession(self.source)  # Verify original DB and code hashes.
        marker = self.runtime / 'READY'
        if marker.exists():
            return
        self.runtime.mkdir(parents=True, exist_ok=True)
        stdlib = Path(sysconfig.get_path('stdlib'))
        target = self.runtime / stdlib.relative_to('/')
        shutil.copytree(stdlib, target, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('site-packages', 'dist-packages', '__pycache__', 'test', 'tests', 'idlelib', 'tkinter', 'ensurepip'))
        site = Path(sysconfig.get_path('purelib'))
        for name in ('pandas', 'numpy', 'numpy.libs', 'pandas.libs', 'dateutil', 'pytz', 'tzdata', 'six.py'):
            source = site / name
            if not source.exists():
                continue
            dest = self.runtime / source.relative_to('/')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, dest, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns('__pycache__', 'tests', 'test'))
            else:
                shutil.copy2(source, dest)
        data = self.runtime / 'data'
        data.mkdir(exist_ok=True)
        shutil.copy2(session.database, data / 'human_resources.sqlite')
        for directory, dirs, files in os.walk(self.runtime):
            os.chmod(directory, 0o755)
            for name in files:
                os.chmod(Path(directory) / name, 0o444)
        (self.runtime / 'tmp').mkdir(exist_ok=True)
        os.chmod(self.runtime / 'tmp', 0o1777)
        marker.write_text('public service runtime v1\n')

    def preflight(self):
        if self.ready:
            return
        self.prepare()
        result = self._execute('def pipeline_function():\n    return [{"preflight": True}]', [])
        if result.get('status') != 'completed' or not all(result.get('isolation', {}).values()):
            raise RuntimeError(f'Isolated service execution unavailable: {result.get("error", result.get("isolation"))}')
        self.ready = True

    def __call__(self, code, catalog):
        self.preflight()
        return self._execute(code, [s['class_name'] for s in catalog])

    def _execute(self, code, allowed):
        request = {'source': str(self.source), 'runtime': str(self.runtime), 'code': code, 'allowed': allowed}
        # The child never inherits model credentials or caller-specific env vars.
        env = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1',
               'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
               'PYTHONPATH': str(Path(__file__).resolve().parents[1])}
        with tempfile.TemporaryFile() as output:
            try:
                process = subprocess.run([sys.executable, '-m', 'agentflow.service_sandbox', '--worker'],
                                         input=json.dumps(request).encode(), stdout=output, stderr=output,
                                         env=env, timeout=self.timeout, close_fds=True)
            except subprocess.TimeoutExpired:
                return {'status': 'error', 'error': 'pipeline_timeout', 'service_calls': []}
            output.seek(0)
            raw = output.read(2_100_000).decode(errors='replace')
        if process.returncode:
            return {'status': 'error', 'error': f'worker_exit_{process.returncode}',
                    'diagnostic': raw[-2000:], 'service_calls': []}
        try:
            return json.loads(raw)
        except ValueError:
            return {'status': 'error', 'error': 'invalid_worker_output', 'service_calls': []}


def _worker():
    import contextlib
    import ctypes
    import ctypes.util
    import errno
    import io
    import resource
    import socket
    import types
    import pandas as pd
    from .service_runtime import AuthorServiceSession, table_from_frame
    request = json.load(sys.stdin)
    session = AuthorServiceSession(request['source'], allowed_services=request['allowed'])
    # Load common pandas paths before changing roots, without reading any answers.
    pd.DataFrame({'x': [1]}).merge(pd.DataFrame({'x': [1]}), on='x')
    library = ctypes.util.find_library('seccomp')
    if not library:
        raise RuntimeError('libseccomp is required')
    seccomp = ctypes.CDLL(library, use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    filt = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not filt:
        raise RuntimeError('Could not initialize seccomp')
    for name in ('socket', 'socketpair', 'connect', 'bind', 'listen', 'accept', 'accept4',
                 'execve', 'execveat', 'fork', 'vfork', 'clone', 'clone3', 'ptrace',
                 'mount', 'umount2', 'pivot_root', 'chroot', 'setns', 'unshare',
                 'setuid', 'setgid', 'setresuid', 'setresgid', 'setgroups', 'capset'):
        number = seccomp.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and seccomp.seccomp_rule_add(filt, 0x50000 | errno.EPERM, number, 0):
            raise RuntimeError(f'Could not restrict syscall {name}')
    os.chdir(request['runtime'])
    os.chroot('.')
    os.chdir('/tmp')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    os.environ.clear()
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_AS, (1_500_000_000, 1_500_000_000))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000, 2_000_000))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    if seccomp.seccomp_load(filt):
        raise RuntimeError('Could not install syscall restrictions')
    seccomp.seccomp_release(filt)
    session.database = Path('/data/human_resources.sqlite')
    isolation = {'non_root': os.getuid() == 65534, 'host_files_not_visible': not Path('/host/agentflow-private-canary').exists()}
    try:
        socket.socket()
    except PermissionError:
        isolation['network_blocked'] = True
    else:
        isolation['network_blocked'] = False
    package = types.ModuleType('data_services')
    package.__path__ = []
    sys.modules['data_services'] = package

    def wrapped(service_id):
        class Service:
            def open_connection(self):
                pass

            def close_connection(self):
                pass

            def call(self, *args, **kwargs):
                if args:
                    raise TypeError('Use named arguments for data services')
                return session.call(service_id, kwargs)
        Service.__name__ = service_id
        return Service

    for row in session.catalog:
        if row['service_id'] not in session.allowed:
            continue
        module_name = 'data_services.' + row['module'].strip()
        module = types.ModuleType(module_name)
        setattr(module, row['class_name'], wrapped(row['service_id']))
        sys.modules[module_name] = module
        setattr(package, module_name.split('.')[-1], module)
    result = {'isolation': isolation, 'service_calls': session.calls}
    try:
        namespace = {}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(request['code'], '<generated-pipeline>', 'exec'), namespace)
            answer = namespace['pipeline_function']()
            if isinstance(answer, pd.DataFrame):
                table = table_from_frame(answer)
            elif isinstance(answer, list) and all(isinstance(x, dict) for x in answer):
                table = table_from_frame(pd.DataFrame(answer))
            else:
                raise ValueError('Pipeline must return a DataFrame or list of dictionaries')
        result.update(status='completed', table=table)
    except Exception as exc:
        result.update(status='error', error=f'{type(exc).__name__}: {exc}')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true', required=True)
    parser.parse_args()
    _worker()
