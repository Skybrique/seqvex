#!/usr/bin/env python3
import base64
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

PILOT_DIR = pathlib.Path(__file__).resolve().parents[1]
PILOT_PATH = PILOT_DIR / 'pilot.py'
LAUNCHER_PATH = PILOT_DIR / 'run-pilot.sh'
OPERATIONAL = ('run-pilot.sh', 'pilot.py', 'evidence.py', 'profile_parser.py')


def load_pilot():
    spec = importlib.util.spec_from_file_location(
        'seqvex_group_d_pilot_under_test', PILOT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_synthetic_elf(path, build_id_bytes, debug_info):
    if len(build_id_bytes) % 4:
        build_id_bytes = build_id_bytes + b'\x00' * (4 - len(build_id_bytes) % 4)
    note = struct.pack('<III', 4, len(build_id_bytes), 3) + b'GNU\x00' + \
        build_id_bytes
    note += b'\x00' * ((4 - len(note) % 4) % 4)
    note_off = 120
    shstr = b'\x00.shstrtab\x00.debug_info\x00'
    shstr_off = note_off + len(note)
    shoff = shstr_off + len(shstr)
    shnum = 3 if debug_info else 2
    ehdr = bytearray(64)
    ehdr[0:4] = b'\x7fELF'
    ehdr[4] = 2
    ehdr[5] = 1
    ehdr[6] = 1
    struct.pack_into('<HHIQQQIHHHHHH', ehdr, 16, 2, 62, 1, 0, 64, shoff, 0,
                     64, 56, 1, 64, shnum, 1)
    phdr = struct.pack('<IIQQQQQQ', 4, 4, note_off, 0, 0, len(note),
                       len(note), 4)
    shdr1 = struct.pack('<IIQQQQIIQQ', 1, 3, 0, 0, shstr_off, len(shstr),
                        0, 0, 1, 0)
    shdr2 = struct.pack('<IIQQQQIIQQ', 11, 1, 0, 0, 0, 0, 0, 0, 1, 0)
    data = bytes(ehdr) + phdr + b'\x00' * (note_off - 64 - 56) + note + shstr
    data += b'\x00' * 64
    data += shdr1
    if debug_info:
        data += shdr2
    pathlib.Path(path).write_bytes(data)


def write_synthetic_self_proc(root, *, threads='1', sig_ign='0', sig_cgt='0',
                              pid=None):
    root = pathlib.Path(root)
    pid = os.getpid() if pid is None else pid
    self_dir = root / 'self'
    self_dir.mkdir(parents=True, exist_ok=True)
    (self_dir / 'status').write_text(
        'Name:\tpython3\n'
        f'Pid:\t{pid}\n'
        f'Threads:\t{threads}\n'
        f'SigIgn:\t{int(sig_ign, 16):016x}\n'
        f'SigCgt:\t{int(sig_cgt, 16):016x}\n')
    fields = ['S', '1', '1', '1'] + ['0'] * 15 + ['0']
    (self_dir / 'stat').write_text(
        f'{pid} (python3) ' + ' '.join(fields) + '\n')


class FakeExternal:
    def __init__(self, base):
        self.base = pathlib.Path(base)
        self.faults = {}
        self.commands = []
        self.envs = []
        self.perf_header = None
        self.perf_script = None
        self.perf_raw = None
        self.perf_version = 'perf version synthetic 1.0'

    def run(self, argv, *, cwd=None, env=None, timeout=None):
        self.commands.append(list(argv))
        self.envs.append(dict(env) if env else {})
        argv = list(argv)
        exc = subprocess.CompletedProcess
        name = os.path.basename(argv[0]) if argv else ''
        if name == 'cargo' and '--version' in argv:
            return exc(argv, 0, 'cargo 1.90.0-synthetic\n', '')
        if name == 'rustc' and '-vV' in argv:
            return exc(argv, 0,
                       'rustc 1.90.0-synthetic\nbinary: rustc\n'
                       'commit-hash: synthetic\n', '')
        if name == 'cargo' and 'bench' in argv:
            target = env['CARGO_TARGET_DIR']
            label = 'symbolized' if env.get('CARGO_PROFILE_BENCH_DEBUG') == '2' else 'ordinary'
            if self.faults.get(label + '_build_rc', 0):
                return exc(argv, self.faults[label + '_build_rc'],
                           '', 'cargo synthetic failure\n')
            os.makedirs(os.path.join(target, 'debug'), exist_ok=True)
            exe = os.path.join(target, 'debug',
                               'gradient_boosting-' + label)
            bid = bytes.fromhex('11' * 20 if label == 'ordinary'
                                else '22' * 20)
            debug_elf = env.get('CARGO_PROFILE_BENCH_DEBUG') == '2'
            if label + '_elf_debug_override' in self.faults:
                debug_elf = self.faults[label + '_elf_debug_override']
            if not self.faults.get(label + '_missing_executable'):
                build_synthetic_elf(exe, bid, debug_elf)
                os.chmod(exe, 0o755)
            profile_debug = env.get('CARGO_PROFILE_BENCH_DEBUG') == '2'
            profile = {
                'opt_level': '3',
                'debuginfo': 2 if profile_debug else 0,
                'debug_assertions': False,
                'overflow_checks': False,
                'test': True,
            }
            for field in ('opt_level', 'debuginfo', 'debug_assertions',
                          'test', 'overflow_checks'):
                key = label + '_profile_' + field
                if key in self.faults:
                    profile[field] = self.faults[key]
            if self.faults.get(label + '_missing_profile_test'):
                profile.pop('test', None)
            target_obj = {
                'kind': ['bench'], 'name': 'gradient_boosting',
                'src_path': 'benches/gradient_boosting.rs',
                'test': False}
            if self.faults.get(label + '_wrong_target'):
                target_obj['name'] = 'other_bench'
            if label + '_target_test' in self.faults:
                target_obj['test'] = self.faults[label + '_target_test']
            if self.faults.get(label + '_missing_target_test'):
                target_obj.pop('test', None)
            out_exe = exe
            if self.faults.get(label + '_outside_target'):
                out_exe = str(self.base / ('outside-' + label))
                build_synthetic_elf(out_exe, bid, debug_elf)
                os.chmod(out_exe, 0o755)
            if self.faults.get(label + '_symlink_escape'):
                escape = self.base / ('escape-target-' + label)
                build_synthetic_elf(escape, bid, debug_elf)
                os.chmod(escape, 0o755)
                link = os.path.join(target, 'debug',
                                    'gradient_boosting-link-' + label)
                if os.path.lexists(link):
                    os.unlink(link)
                os.symlink(str(escape), link)
                out_exe = link
            obj = {
                'reason': 'compiler-artifact', 'target': target_obj,
                'executable': out_exe}
            if not self.faults.get(label + '_missing_profile'):
                obj['profile'] = profile
            lines = [json.dumps(obj)]
            if self.faults.get(label + '_duplicate_artifact'):
                lines.append(json.dumps(obj))
            return exc(argv, 0, '\n'.join(lines) + '\n',
                       self.faults.get(label + '_build_stderr', ''))
        if '--dry-run' in argv and len(argv) > 1 and argv[1] in (
                'fit', 'profile-validate'):
            label = 'ordinary' if argv[1] == 'fit' else 'symbolized'
            if self.faults.get(label + '_dry_run_rc', 0):
                return exc(argv, self.faults[label + '_dry_run_rc'], '',
                           'dry run failed\n')
            if self.faults.get(label + '_dry_run_missing_marker'):
                return exc(argv, 0, 'no marker\n', '')
            mode = argv[1]
            return exc(argv, 0,
                       f'gb_verify mode={mode} point=W1 rows=1536 '
                       f'profile=A fits=1 max_work=4294967296 dry_run=true\n',
                       '')
        if name in ('perf', 'fake-perf') and '--version' in argv:
            if self.faults.get('perf_version_fail'):
                return exc(argv, 1, '', 'perf missing\n')
            return exc(argv, 0, self.perf_version + '\n', '')
        if name in ('perf', 'fake-perf') and 'record' in argv and '--dry-run' in argv:
            rc = self.faults.get('host_dry_run_rc', 0)
            return exc(argv, rc, '', 'dry run fail\n' if rc else '')
        if name in ('perf', 'fake-perf') and 'script' in argv:
            if '--header-only' in argv:
                return exc(argv, 0, self.perf_header or '', '')
            if '--dump-raw-trace' in argv:
                return exc(argv, 0, self.perf_raw or '', '')
            return exc(argv, 0, self.perf_script or '', '')
        raise AssertionError('unexpected external command: ' + repr(argv))


class PilotTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = load_pilot()
        cls.pilot.load_operational_sources(str(PILOT_DIR))
        cls.ev = cls.pilot._EV
        cls.pp = cls.pilot._PP
        base = os.environ.get('TMPDIR') or tempfile.gettempdir()
        cls.root = pathlib.Path(tempfile.mkdtemp(prefix='pilot-tests-', dir=base))
        cls.project_root = cls.root / 'project'
        (cls.project_root / '.kilo' / 'plans').mkdir(parents=True)
        (cls.project_root / 'benches').mkdir(parents=True)
        for rel, data in {
            '.kilo/plans/1797083295535-gb-exact-split-scaling-assessment.md': b'design\n',
            '.kilo/plans/1797776945689-gb-scaling-rev4-implementation-plan.md': b'plan\n',
            'benches/gradient_boosting.rs': b'fn main() {}\n',
            'Cargo.toml': b'[package]\nname="synthetic"\n',
            'Cargo.lock': b'version = 3\n',
        }.items():
            p = cls.project_root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        cls.fake_home = cls.root / 'fake-home'
        (cls.fake_home / '.cargo' / 'bin').mkdir(parents=True)
        (cls.fake_home / '.rustup').mkdir(parents=True)
        rustup = cls.fake_home / '.cargo' / 'bin' / 'rustup'
        rustup.write_bytes(b'#!/bin/sh\nexit 0\n')
        os.chmod(rustup, 0o755)
        os.symlink('rustup', cls.fake_home / '.cargo' / 'bin' / 'cargo')
        os.symlink('rustup', cls.fake_home / '.cargo' / 'bin' / 'rustc')
        cls.fake_perf_build_id = '77' * 20
        cls.fake_sh_build_id = '88' * 20
        cls.fake_perf = cls.root / 'fake-perf'
        build_synthetic_elf(cls.fake_perf, bytes.fromhex(cls.fake_perf_build_id), False)
        os.chmod(cls.fake_perf, 0o755)
        cls.fake_sh = cls.root / 'fake-sh'
        build_synthetic_elf(cls.fake_sh, bytes.fromhex(cls.fake_sh_build_id), False)
        os.chmod(cls.fake_sh, 0o755)
        cls.empty_proc = cls.root / 'empty-proc'
        cls.empty_proc.mkdir()
        write_synthetic_self_proc(cls.empty_proc)
        cls.host_proc = cls.root / 'host-proc'
        (cls.host_proc / 'sys' / 'kernel').mkdir(parents=True)
        (cls.host_proc / 'sys' / 'kernel' / 'perf_event_paranoid').write_text('2\n')
        (cls.host_proc / 'sys' / 'kernel' / 'kptr_restrict').write_text('0\n')
        (cls.host_proc / 'sys' / 'kernel' / 'perf_event_max_sample_rate').write_text('4000\n')
        write_synthetic_self_proc(cls.host_proc)
        cls.exe_dir = cls.root / 'binaries'
        cls.exe_dir.mkdir()
        cls.exe_ord = cls.exe_dir / 'bench-ordinary'
        cls.exe_sym = cls.exe_dir / 'bench-symbolized'
        build_synthetic_elf(cls.exe_ord, bytes.fromhex('11' * 20), False)
        build_synthetic_elf(cls.exe_sym, bytes.fromhex('22' * 20), True)
        os.chmod(cls.exe_ord, 0o755)
        os.chmod(cls.exe_sym, 0o755)
        cls.ord_build_id = '11' * 20
        cls.sym_build_id = '22' * 20

    def setUp(self):
        type(self).ev = self.pilot._EV
        type(self).pp = self.pilot._PP
        self._original_stdout = sys.stdout
        sys.stdout = io.StringIO()

    def tearDown(self):
        sys.stdout = self._original_stdout

    def new_root(self, name):
        return str(pathlib.Path(tempfile.mkdtemp(
            prefix=name + '-', dir=self.root)))

    def copy_operational(self, dest, *, include_launcher=True):
        dest = pathlib.Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        names = OPERATIONAL if include_launcher else OPERATIONAL[1:]
        for name in names:
            shutil.copy2(PILOT_DIR / name, dest / name)
        os.chmod(dest / 'run-pilot.sh', 0o755)
        return dest

    def build_patches(self, external=None):
        ext = external or FakeExternal(self.root)
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(
            self.pilot.pwd, 'getpwuid',
            return_value=types.SimpleNamespace(pw_dir=str(self.fake_home))))
        stack.enter_context(mock.patch.object(
            self.pilot, '_run_process', side_effect=ext.run))
        return stack

    def create_campaign(self, root, captures=None, prefix_end=42,
                        exe_ord=None, exe_sym=None):
        with self.build_patches():
            self.assertEqual(
                self.pilot.command_verify(root, str(self.project_root)), 0)
        if captures is None:
            self.assertEqual(
                self.pilot.command_preregister(
                    root, prefix_end, None,
                    ('measurement_invalid', 'attempt_incomplete')), 0)
        else:
            self.assertEqual(
                self.pilot.command_preregister(
                    root, prefix_end, captures,
                    ('measurement_invalid', 'attempt_incomplete')), 0)
        self.assertEqual(self.pilot.command_approve(root, prefix_end), 0)
        return self.ev.load_campaign_authority(root)

    def capture_stdout(self, fn, *args, **kwargs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fn(*args, **kwargs)
        return rc, buf.getvalue()

    def cell_spec(self, authority, seq_id='01'):
        return self.ev._prereg_capture_spec(authority['prereg'], seq_id)

    def make_authorization(self, root, authority, seq_id, prior_attempt,
                           binding, kind, reason, replacement=None,
                           obs_file=None, ref='synthetic-ref'):
        return self.pilot.command_authorize(root, {
            'seq': seq_id,
            'prior_attempt': prior_attempt,
            'prior_evidence_binding': binding,
            'kind': kind,
            'reason_code': reason,
            'authorization_ref': ref,
            'replacement_attempt': replacement,
            'observation_file': obs_file,
        })

    def newest_auth_digest(self, root):
        adir = pathlib.Path(root) / 'authorizations'
        best = None
        best_key = None
        for p in adir.iterdir():
            name = p.name
            digest = name[len('authorization-'):-len('.txt')]
            parsed = self.ev.parse_authorization_bytes(
                p.read_bytes(), expected_root=root)
            key = (int(parsed['prior_attempt_id'].split('-')[1]),
                   int((parsed.get('replacement_attempt_id') or
                        parsed['prior_attempt_id']).split('-')[1]))
            if best_key is None or key > best_key:
                best_key = key
                best = digest
        self.assertIsNotNone(best)
        return best

    def make_decision(self, root, auth_sha, obs_file=None):
        return self.pilot.command_decision(root, {
            'authorization_sha': auth_sha,
            'authorization_path': None,
            'observation_file': obs_file,
        })

    def newest_decision_digest(self, root):
        ddir = pathlib.Path(root) / 'decisions'
        files = sorted(p.name for p in ddir.iterdir())
        self.assertTrue(files)
        name = files[-1]
        return name[len('decision-'):-len('.txt')]

    F32 = 'f815ccc2cd8542edddd19a1d057fb1dea03fd0fcf80925916003d23c5bd30260'
    F64 = '1c4357e1e1aadc7c4799d6d8cb118b0bd810787dbe3beb647325517926a60f8b'

    def legacy_timing_output(self, tokens=None):
        profile = (tokens or {}).get('profile', 'A')
        rows = (tokens or {}).get('rows', '1536')
        mode = (tokens or {}).get('mode', 'timing')
        if mode == 'timing':
            lines = [
                f'gb_workload workload=GB-W1 rows=2048 train=1536 probe=512 features=8 rounds=50 max_work=4294967296 node_size_a_bytes=40 fixture_f32_sha256={self.F32} fixture_f64_sha256={self.F64}',
                f'gb_guard name=fixture_hashes status=pass fixture_f32_sha256={self.F32} fixture_f64_sha256={self.F64}',
                'gb_guard name=guards status=pass',
                'gb_guard name=profile_b_reference status=pass',
            ]
            lines += [f'gb_fit_window key=fit:{w} profile=A window={w} rows=1536 rounds=50 nodes=10' for w in range(6)]
            lines += [f'gb_convert_window key=convert:{w} rows=1536' for w in range(5)]
            lines += [f'gb_predict_window key=predict:{w} rows=512' for w in range(120)]
            return '\n'.join(lines) + '\n'
        lines = [f'gb_workload workload=GB-W1 rows=2048 train=1536 probe=512 features=8 rounds=50 max_work=4294967296 node_size_a_bytes=40',
                 f'gb_guard name=fixture_hashes status=pass fixture_f32_sha256={self.F32} fixture_f64_sha256={self.F64}',
                 'gb_guard name=guards status=pass']
        for case in ('a_isolated_fit', 'a_refit_replacement',
                     'c_isolated_fit', 'c_refit_replacement',
                     'b_replacement', 'all_drop'):
            lines.append(f'gb_mem case={case} profile={profile} peak_abs=1 nodes=10')
        return '\n'.join(lines) + '\n'

    def _workload_label(self, rows):
        return {'1536': 'GB-W1', '6144': 'GB-W2', '24576': 'GB-W3',
                '49152': 'GB-W4'}.get(rows, 'GB-custom')

    def timing_output(self, rows='1536', profile='A'):
        total = int(rows) + 512
        label = self._workload_label(rows)
        fixture_guard = (f'gb_guard name=fixture_hashes status=pass '
                         f'fixture_f32_sha256={self.F32} '
                         f'fixture_f64_sha256={self.F64}'
                         if rows == '1536'
                         else f'gb_guard name=fixture status=pass rows={total}')
        lines = [
            f'gb_workload workload={label} rows={total} train={rows} probe=512 features=8 rounds=50 max_work=4294967296 node_size_a_bytes=40',
            fixture_guard,
            f'gb_guard name=fit_{profile.lower()} status=pass',
            f'gb_guard name=serving_{profile.lower()} status=pass',
        ]
        lines += [f'gb_fit_window key=fit:{profile}:{w} profile={profile} window={w} rows={rows} rounds=50 nodes=10' for w in range(3)]
        return '\n'.join(lines) + '\n'

    def memory_output(self, rows='1536', profile='A'):
        total = int(rows) + 512
        fixture_guard = (f'gb_guard name=fixture_hashes status=pass '
                         f'fixture_f32_sha256={self.F32} '
                         f'fixture_f64_sha256={self.F64}'
                         if rows == '1536'
                         else f'gb_guard name=fixture status=pass rows={total}')
        return (f'gb_workload workload={self._workload_label(rows)} rows={total} train={rows} probe=512 features=8 rounds=50 max_work=4294967296\n'
                f'{fixture_guard}\n'
                f'gb_mem case={"a" if profile == "A" else "c"}_isolated_fit profile={profile} rows={rows}\n'
                f'gb_workspace_estimate profile={profile} rows={rows}\n')

    def replay_output(self, rows='1536', profile='A'):
        total = int(rows) + 512
        point = {'1536': 'W1', '6144': 'W2', '24576': 'W3', '49152': 'W4'}.get(rows, 'custom')
        fixture_guard = (f'gb_guard name=fixture_hashes status=pass '
                         f'fixture_f32_sha256={self.F32} '
                         f'fixture_f64_sha256={self.F64}'
                         if rows == '1536'
                         else f'gb_guard name=fixture status=pass rows={total}')
        return (f'gb_workload workload={self._workload_label(rows)} rows={total} train={rows} probe=512 features=8 rounds=50 max_work=4294967296\n'
                f'{fixture_guard}\n'
                f'gb_replay profile={profile} point={point} rows={rows} status=pass\n')

    def launcher_for(self, stdout_map, *, exit_status=0, timed_out=False,
                     perfdata=b'SYNTHETIC_PERFDATA', write_perf=None):
        start = '2026-12-22T13:00:00Z'
        end = '2026-12-22T13:00:01Z'
        if write_perf is None:
            write_perf = lambda argv: any(a == 'record' for a in argv)
        def launch(argv, attempt_dir, env, timeout):
            kind_key = None
            for key in stdout_map:
                if key in argv:
                    kind_key = key
                    break
            text = stdout_map.get(kind_key, stdout_map.get('default', ''))
            with open(os.path.join(attempt_dir, 'stdout.log'), 'w') as f:
                f.write(text)
            with open(os.path.join(attempt_dir, 'stderr.log'), 'w') as f:
                f.write('')
            if write_perf(argv):
                with open(os.path.join(attempt_dir, 'perf.data'), 'wb') as f:
                    f.write(perfdata)
            return {
                'pid': 424242,
                'pgid': 424242,
                'sid': 424242,
                'start_time': '999',
                'exit_status': exit_status,
                'timed_out': timed_out,
                'signaled': timed_out,
                'started_utc': start,
                'ended_utc': end,
                'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                'stderr_path': os.path.join(attempt_dir, 'stderr.log'),
            }
        return launch

    def synthetic_quiescence(self):
        return mock.patch.object(self.pilot, 'PROC_ROOT',
                                 str(self.empty_proc))

    def synthetic_locks_raw(self):
        path = str(self.root / ('synthetic-measure-' + str(time.time_ns()) + '.lock'))
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(
            self.pilot, '_acquire_ordered_locks',
            side_effect=lambda root: self.ev._acquire_ordered_synthetic_locks(
                root, path)))
        return stack

    def synthetic_locks(self):
        return self.synthetic_locks_raw()

    def clone_expectations(self, expectations, tag):
        out = dict(expectations)
        host_dir = self.root / ('probe-host-' + tag)
        attr_dir = self.root / ('probe-attr-' + tag)
        host_argv = list(expectations['host_command_argv'])
        attr_argv = list(expectations['attribution_command_argv'])
        for idx, arg in enumerate(host_argv[:-1]):
            if arg == '-o':
                host_argv[idx + 1] = str(host_dir / 'host-probe.perf.data')
        for idx, arg in enumerate(attr_argv[:-1]):
            if arg == '-o':
                attr_argv[idx + 1] = str(attr_dir / 'validate.perf.data')
        out['host_probe_dir'] = str(host_dir)
        out['attribution_probe_dir'] = str(attr_dir)
        out['host_command_argv'] = host_argv
        out['attribution_command_argv'] = attr_argv
        return out

    def production_expectations(self, root, ext, *, event='synthetic-event'):
        with mock.patch.object(
                self.pilot.pwd, 'getpwuid',
                return_value=types.SimpleNamespace(pw_dir=str(self.fake_home))), \
                mock.patch.object(
                    self.pilot.shutil, 'which',
                    side_effect=lambda name: str(self.fake_perf)
                    if name == self.pilot.PERF_BIN else str(self.fake_sh)), \
                mock.patch.object(self.ev, '_machine_id_digest',
                                  return_value='synthetic-host-identity'), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext.run), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROFILE_FREQ', '4000'):
            authority = self.ev.load_campaign_authority(root)
            return self.pilot._current_qualification_expectations(
                root, authority)

    def synthetic_perf_outputs(self, event, build_id, *, clockid='monotonic (1)',
                               period_unit='ns', sample_event=None,
                               lost_nonzero=False, no_samples=False,
                               no_stacks=False):
        header = (
            '# ========\n'
            '# header version : 1\n'
            f'# event : name = {event}, , id = {{ 1 }}, type = 1, '
            '{ sample_period, sample_freq } = 4000, sample_type = '
            'IP|TID|TIME|PERIOD, sample_id_all = 1, exclude_kernel = 1, '
            'exclude_hv = 1, clockid = 1\n'
            f'# build-id: {build_id}\n'
            f'# clockid: {clockid}\n'
            f'# period-unit: {period_unit}\n'
            '# max-sample-rate-hz: 4000\n'
            '# ========\n')
        evname = sample_event or event
        if no_samples:
            script = ''
        elif no_stacks:
            script = (
                f'0.001200000: 100 100 prog 000 {evname} 0x1 leaf '
                f'/x/seqvex src/models/trees/gradient_boosting/build.rs:460 '
                f'1000\n')
        else:
            script = (
                f'0.001200000: 100 100 prog 000 {evname} 0x1 native '
                f'/x/seqvex src/models/trees/gradient_boosting/build.rs:460 '
                f'1000\n'
                '        0x2 caller /x/seqvex '
                'src/models/trees/gradient_boosting/fit.rs:400\n'
                '        0x3 fit_f64 /x/seqvex '
                'src/models/trees/gradient_boosting/fit.rs:400\n')
        if lost_nonzero:
            raw = (
                'Aggregated stats:\n'
                '10 590611580733241 0x1a00b28 [0x30]: PERF_RECORD_LOST: '
                'id:44: lost:5\n'
                '0 0 0x40c1ab8 [0x28]: PERF_RECORD_LOST_SAMPLES: '
                'id:18446744073709551615: lost samples :5\n'
                'complete_raw_decode=true\n')
        else:
            raw = ('Aggregated stats:\nraw_lost_records=0\n'
                   'complete_raw_decode=true\n')
        return header, script, raw

    def fake_probe_launch(self, captures, *, timeout_ok=True):
        def launch(argv, attempt_dir, env, timeout):
            captures.append(list(argv))
            if len(argv) >= 3 and argv[1] == '-c' and argv[2] == 'sleep 30':
                return {
                    'pid': 2147480000, 'pgid': 2147480000,
                    'sid': 2147480000, 'start_time': '999',
                    'exit_status': -15, 'timed_out': timeout_ok,
                    'signaled': timeout_ok,
                    'identity_verified': True, 'identity_error': None,
                    'signal_attempted': timeout_ok,
                    'signal_verified': timeout_ok,
                    'signal_outcome': ('term_verified' if timeout_ok
                                       else 'not_attempted'),
                    'group_termination': {
                        'state': 'terminated', 'reused_numeric_pid': False},
                    'started_utc': '2026-12-22T14:00:00Z',
                    'ended_utc': '2026-12-22T14:00:01Z',
                    'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                    'stderr_path': os.path.join(attempt_dir, 'stderr.log')}
            perfdata = None
            for idx, arg in enumerate(argv[:-1]):
                if arg == '-o':
                    perfdata = argv[idx + 1]
            if perfdata:
                os.makedirs(os.path.dirname(perfdata), exist_ok=True)
                pathlib.Path(perfdata).write_bytes(b'SYNTHETIC_PERFDATA')
            pathlib.Path(attempt_dir, 'stdout.log').write_text(
                captures[-1].get('stdout', '') if isinstance(captures[-1], dict)
                else '')
            pathlib.Path(attempt_dir, 'stderr.log').write_text('')
            return {
                'pid': 424242, 'pgid': 424242, 'sid': 424242,
                'start_time': '999', 'exit_status': 0,
                'timed_out': False, 'signaled': False,
                'started_utc': '2026-12-22T14:00:00Z',
                'ended_utc': '2026-12-22T14:00:01Z',
                'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                'stderr_path': os.path.join(attempt_dir, 'stderr.log')}
        return launch

    def profile_markers(self, rows='1536', profile='A', fits=1, bad_clock=False,
                        end_ns=1_501_000):
        lines = [
            f'gb_profile_phase name=setup_done rows={rows} profile={profile} mono_ns=10',
            f'gb_profile_phase name=guards_done rows={rows} profile={profile} mono_ns=20',
            f'gb_profile_phase name=warmups_done rows={rows} profile={profile} mono_ns=30',
            f'gb_profile_begin rows={rows} profile={profile} fits={fits} clock_ns=1 pid=100 tid=100 process_start_mono_ns=5 mono_ns=40',
        ]
        for idx in range(fits):
            begin = 1_000_000 + idx * 1_000_000
            end = begin + 500_000
            lines.append(f'gb_profile_fit_begin rows={rows} profile={profile} fit={idx} pid=100 tid=100 clock_ns=2')
            clock = 'bad' if bad_clock and idx == 0 else '3'
            lines.append(f'gb_profile_fit_end rows={rows} profile={profile} fit={idx} pid=100 tid=100 clock_ns={clock} mono_begin_ns={begin} mono_end_ns={end}')
        lines.append(f'gb_profile_end rows={rows} profile={profile} fits={fits} clock_ns=9 pid=100 tid=100 mono_ns={end_ns}')
        return '\n'.join(lines) + '\n'

    def profile_header(self, build_id, clockid='monotonic (1)'):
        return (
            '# ========\n'
            '# header version : 1\n'
            '# event : name = cpu-clock, , id = { 1 }, type = 1, { sample_period, sample_freq } = 4000, sample_type = IP|TID|TIME|PERIOD, sample_id_all = 1, exclude_kernel = 1, exclude_hv = 1, clockid = 1\n'
            f'# build-id: {build_id}\n'
            f'# clockid: {clockid}\n'
            '# period-unit: ns\n'
            '# max-sample-rate-hz: 4000\n'
            '# ========\n')

    def profile_script(self):
        return (
            '0.001200000: 100 100 gradient_boosting 000 cpu-clock 0x1001 stable_sort_gather /path/seqvex src/models/trees/gradient_boosting/build.rs:400 1000\n'
            '        0x1002 build_tree /path/seqvex src/models/trees/gradient_boosting/build.rs:410\n'
            '        0x1003 fit_impl /path/seqvex src/models/trees/gradient_boosting/fit.rs:445\n'
            '        0x1004 fit_f64 /path/seqvex src/models/trees/gradient_boosting/fit.rs:400\n')

    def profile_raw_loss(self, nonzero=False):
        if nonzero:
            return ('Aggregated stats:\n'
                    '10 590611580733241 0x1a00b28 [0x30]: PERF_RECORD_LOST: id:44: lost:5\n'
                    '0 0 0x40c1ab8 [0x28]: PERF_RECORD_LOST_SAMPLES: id:18446744073709551615: lost samples :5\n'
                    'complete_raw_decode=true\n')
        return 'Aggregated stats:\nraw_lost_records=0\ncomplete_raw_decode=true\n'

    def make_profile_collector(self, build_id, *, bad_clock=False,
                               nonzero_loss=False):
        header = self.profile_header(
            build_id, 'monotonic (1)' if not bad_clock else 'realtime (0)')
        script = self.profile_script()
        loss = self.profile_raw_loss(nonzero_loss)
        def collect(attempt_dir, expectations):
            for name, data in [
                ('perf.version', 'perf version synthetic 1.0\n'),
                ('perf.max_sample_rate', '4000\n'),
                ('perf.header', header),
                ('perf.script', script),
                ('perf.raw', loss),
            ]:
                self.ev.write_attempt_artifact(attempt_dir, name, data.encode())
        return collect

    def fake_attr_launch(self, markers, captures, *, exit_status=0,
                         timed_out=False, raise_exc=False):
        def launch(argv, attempt_dir, env, timeout):
            captures.append(list(argv))
            if raise_exc:
                raise self.pilot.PilotError(4, 'synthetic_launch_failed')
            pathlib.Path(attempt_dir, 'stdout.log').write_text(markers)
            pathlib.Path(attempt_dir, 'stderr.log').write_text('')
            perfdata = None
            for idx, arg in enumerate(argv[:-1]):
                if arg == '-o':
                    perfdata = argv[idx + 1]
            if perfdata:
                os.makedirs(os.path.dirname(perfdata), exist_ok=True)
                pathlib.Path(perfdata).write_bytes(b'SYNTHETIC_PERFDATA')
            return {
                'pid': 424242, 'pgid': 424242, 'sid': 424242,
                'start_time': '999', 'exit_status': exit_status,
                'timed_out': timed_out, 'signaled': timed_out,
                'started_utc': '2026-12-22T14:00:00Z',
                'ended_utc': '2026-12-22T14:00:01Z',
                'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                'stderr_path': os.path.join(attempt_dir, 'stderr.log')}
        return launch

    def qualification_expectations(self, exe_sym=None):
        exe_sym = str(exe_sym or self.exe_sym)
        base = ['/usr/bin/perf-synthetic', 'record', '-k',
                'CLOCK_MONOTONIC', '-T', '-e', 'cpu-clock',
                '-F', '4000', '--strict-freq', '--call-graph', 'dwarf']
        attr = base + ['--', exe_sym, 'profile-validate', '--rows', '1536',
                       '--profile', 'A']
        host = base + ['--', '/bin/sh', '-c',
                       'i=0; while [ $i -lt 400000 ]; do i=$((i+1)); done']
        return {
            'host_identity': 'host-synthetic-0001',
            'perf_identity': '/usr/bin/perf-synthetic',
            'perf_version': 'perf version synthetic 1.0',
            'perf_event': 'cpu-clock',
            'perf_frequency': '4000',
            'command_argv': attr,
            'host_command_argv': host,
            'attribution_command_argv': attr,
            'host_probe_dir': str(self.root / 'host-probe-synthetic'),
            'attribution_probe_dir': str(self.root / 'attr-probe-synthetic'),
            'exe_sym_path': exe_sym,
        }

    def qual_context(self, root, authority, expectations, outcome='success',
                     kind='host-qualification'):
        key = ('host_command_argv' if kind == 'host-qualification'
               else 'attribution_command_argv')
        command = expectations.get(key, expectations.get('command_argv'))
        return {
            'approval_bytes': authority['approval_bytes'],
            'host_identity': expectations['host_identity'],
            'perf_identity': expectations['perf_identity'],
            'perf_version': expectations['perf_version'],
            'perf_event': expectations['perf_event'],
            'perf_frequency': expectations['perf_frequency'],
            'command_argv': command,
            'outcome': outcome,
        }

    def write_validation_report_inputs(self, dest, build_id):
        dest = pathlib.Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        markers = [
            'gb_profile_phase name=setup_done rows=1536 profile=A mono_ns=10',
            'gb_profile_phase name=guards_done rows=1536 profile=A mono_ns=20',
            'gb_profile_phase name=warmups_done rows=1536 profile=A mono_ns=30',
            'gb_profile_window name=setup rows=1536 profile=A begin_mono_ns=5 end_mono_ns=10',
            'gb_profile_window name=guard rows=1536 profile=A begin_mono_ns=10 end_mono_ns=20',
            'gb_profile_window name=warmup rows=1536 profile=A begin_mono_ns=20 end_mono_ns=30',
            'gb_profile_window name=v2_negative rows=1536 profile=A begin_mono_ns=1500100 end_mono_ns=1900000',
            'gb_profile_begin rows=1536 profile=A fits=1 clock_ns=1 pid=100 tid=100 process_start_mono_ns=5 mono_ns=40',
            'gb_profile_fit_begin rows=1536 profile=A fit=0 pid=100 tid=100 clock_ns=2',
            'gb_profile_fit_end rows=1536 profile=A fit=0 pid=100 tid=100 clock_ns=3 mono_begin_ns=1000000 mono_end_ns=1500000',
            'gb_profile_end rows=1536 profile=A fits=1 clock_ns=9 pid=100 tid=100 mono_ns=2000000',
        ]
        markers_p = dest / 'markers.txt'
        markers_p.write_text('\n'.join(markers) + '\n')
        samples = [
            'sample time_ns=1200000 pid=100 tid=100 cpu=0 event=cpu-clock ip=0x1 sym=gb_profile_v2_sentinel_positive dso=exe srcline=',
            'sample time_ns=1600000 pid=100 tid=100 cpu=0 event=cpu-clock ip=0x2 sym=gb_profile_v2_sentinel_negative dso=exe srcline=',
        ]
        samples_p = dest / 'samples.txt'
        samples_p.write_text('\n'.join(samples) + '\n')
        meta = '\n'.join([
            'clockid=CLOCK_MONOTONIC',
            f'build_id={build_id}',
            'lost_events=0',
            'requested_event=cpu-clock',
            'recorded_event=cpu-clock',
            'requested_freq_hz=4000',
            'recorded_freq_hz=4000',
            'period_units=ns',
        ]) + '\n'
        meta_p = dest / 'meta.txt'
        meta_p.write_text(meta)
        return str(markers_p), str(samples_p), str(meta_p)

    def seed_valid_legacy_attempt(self, root, authority, seq_id,
                                  predecessor='none', attempt_id='attempt-1',
                                  replacement_decision=None):
        spec = self.cell_spec(authority, seq_id)
        attempt_dir = os.path.join(root, f'capture-{seq_id}', attempt_id)
        now = '2026-12-22T13:00:00Z'
        ident = {
            'campaign_id': authority['approval']['campaign_id'],
            'campaign_root': root,
            'preregistration_sha256': authority['prereg_sha256'],
            'approval_sha256': authority['approval_sha256'],
            'fingerprint_sha256':
                authority['candidate']['fingerprint_sha256'],
            'source_bundle_sha256':
                authority['candidate']['source_bundle_sha256'],
            'seq_id': seq_id,
            'cell_b64': spec['cell_b64'],
            'cell_sha256': spec['cell_sha256'],
            'attempt_id': attempt_id,
            'replacement_decision_sha256': replacement_decision,
            'predecessor_binding': predecessor,
            'command_b64': self.ev.encode_command_argv(['synthetic-bench']),
            'created_utc': now,
        }
        self.ev.reserve_attempt(root, seq_id, attempt_id, ident)
        artifacts = {
            'command.txt': '["synthetic-bench"]\n',
            'start.txt': 'start_utc=2026-12-22T13:00:00Z\n',
            'child.txt': 'pid=1\npgid=1\nsid=1\nstart_time=1\n',
            'end.txt': 'end_utc=2026-12-22T13:00:01Z\n',
            'exit-status.txt': '0\n',
            'stdout.log': self.legacy_timing_output({'mode': 'timing'}),
            'stderr.log': '',
            'validation.txt': 'validation_status=pass\noutcome_class=decision_grade\noutcome_reason=capture_valid\n',
        }
        for name, data in artifacts.items():
            self.ev.write_attempt_artifact(attempt_dir, name, data.encode())
        ident_bytes = pathlib.Path(
            os.path.join(attempt_dir, 'attempt-identity.txt')).read_bytes()
        fields = {
            'campaign_id': authority['approval']['campaign_id'],
            'seq_id': seq_id,
            'cell_b64': spec['cell_b64'],
            'cell_sha256': spec['cell_sha256'],
            'attempt_id': attempt_id,
            'attempt_identity_sha256': hashlib.sha256(ident_bytes).hexdigest(),
            'preregistration_sha256': authority['prereg_sha256'],
            'approval_sha256': authority['approval_sha256'],
            'fingerprint_sha256':
                authority['candidate']['fingerprint_sha256'],
            'source_bundle_sha256':
                authority['candidate']['source_bundle_sha256'],
            'capture_kind': 'legacy',
            'exit_status': '0',
            'validation_status': 'pass',
            'outcome_class': 'decision_grade',
            'outcome_reason': 'capture_valid',
            'started_utc': '2026-12-22T13:00:00Z',
            'ended_utc': '2026-12-22T13:00:01Z',
        }
        rec = self.ev.publish_attempt_manifest(
            attempt_dir, capture_kind='legacy', manifest_fields=fields)
        return {
            'identity_sha256': fields['attempt_identity_sha256'],
            'manifest_sha256': rec['manifest_sha256'],
        }

    def seed_incomplete_attempt(self, root, authority, seq_id,
                                attempt_id='attempt-1', *, artifacts=None,
                                predecessor='none',
                                replacement_decision=None):
        spec = self.cell_spec(authority, seq_id)
        attempt_dir = pathlib.Path(root) / f'capture-{seq_id}' / attempt_id
        ident = {
            'campaign_id': authority['approval']['campaign_id'],
            'campaign_root': root,
            'preregistration_sha256': authority['prereg_sha256'],
            'approval_sha256': authority['approval_sha256'],
            'fingerprint_sha256':
                authority['candidate']['fingerprint_sha256'],
            'source_bundle_sha256':
                authority['candidate']['source_bundle_sha256'],
            'seq_id': seq_id,
            'cell_b64': spec['cell_b64'],
            'cell_sha256': spec['cell_sha256'],
            'attempt_id': attempt_id,
            'replacement_decision_sha256': replacement_decision,
            'predecessor_binding': predecessor,
            'command_b64': self.ev.encode_command_argv(['synthetic-bench']),
            'created_utc': '2026-12-23T10:00:00Z',
        }
        self.ev.reserve_attempt(root, seq_id, attempt_id, ident)
        for name, data in (artifacts or {}).items():
            if isinstance(data, str):
                data = data.encode()
            self.ev.write_attempt_artifact(str(attempt_dir), name, data)
        return str(attempt_dir)

    def examine_opts(self, seq_id, attempt_id, obs_out=None):
        return {
            'plan_only': False,
            'examine_incomplete': True,
            'seq': seq_id,
            'attempt': attempt_id,
            'observation_file': None,
            'observation_out': obs_out,
        }

    def make_attr_ext(self, event, build_id):
        ext = FakeExternal(self.root)
        header, _, raw = self.synthetic_perf_outputs(event, build_id)
        script = (
            '0.001200000: 100 100 prog 000 synthetic-event 0x1 '
            'gb_profile_v2_sentinel_positive /x/seqvex src/x.rs:1 1000\n'
            '        0x2 fit_f64 /x/seqvex src/fit.rs:400\n'
            '0.001600000: 100 100 prog 000 synthetic-event 0x2 '
            'gb_profile_v2_sentinel_negative /x/seqvex src/x.rs:2 1000\n'
            '        0x3 fit_f64 /x/seqvex src/fit.rs:400\n')
        ext.perf_header, ext.perf_script, ext.perf_raw = header, script, raw
        return ext

    def host_expectations_for(self, root, tag, event='synthetic-event'):
        ext = FakeExternal(self.root)
        ext.perf_header, ext.perf_script, ext.perf_raw = \
            self.synthetic_perf_outputs(event, self.fake_sh_build_id)
        exp = self.clone_expectations(
            self.production_expectations(root, ext, event=event), tag)
        return exp, ext

    def attr_expectations_for(self, root, tag, event='synthetic-event'):
        ext = self.make_attr_ext(event, self.sym_build_id)
        exp = self.clone_expectations(
            self.production_expectations(root, ext, event=event), tag)
        markers_dir = self.root / ('attr-markers-' + tag)
        markers_file, _samples, _meta = self.write_validation_report_inputs(
            markers_dir, self.sym_build_id)
        markers = pathlib.Path(markers_file).read_text()
        return exp, ext, markers

    def run_host_probe_direct(self, root, authority, exp, launch, ext,
                              *, proc_root=None,
                              event='synthetic-event'):
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(
                    self.pilot, 'PROC_ROOT',
                    str(proc_root or self.host_proc)), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext.run), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=launch):
            return self.pilot._acquire_host_qualification_context(
                root, authority, exp)

    def run_attr_probe_direct(self, root, authority, exp, launch, ext,
                              *, event='synthetic-event'):
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.empty_proc)), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext.run), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=launch):
            return self.pilot._acquire_attribution_validation_context(
                root, authority, exp)

    def test_bootstrap_rejects_invalid_operational_layouts(self):
        base = self.copy_operational(self.root / 'op-missing')
        (base / 'evidence.py').unlink()
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            self.pilot.load_operational_sources(str(base))
        self.assertEqual(cm.exception.code, 'operational_file_missing')
        base = self.copy_operational(self.root / 'op-symlink')
        symlink_target = self.root / 'op-symlink-target.py'
        shutil.copy2(PILOT_DIR / 'profile_parser.py', symlink_target)
        (base / 'profile_parser.py').unlink()
        os.symlink(str(symlink_target), base / 'profile_parser.py')
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            self.pilot.load_operational_sources(str(base))
        self.assertEqual(cm.exception.code, 'operational_file_unsupported')
        base = self.copy_operational(self.root / 'op-extra')
        (base / 'extra_module.py').write_text('x=1\n')
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            self.pilot.load_operational_sources(str(base))
        self.assertEqual(cm.exception.code, 'unexpected_operational_entry')
        base = self.copy_operational(self.root / 'op-bytecode')
        (base / '__pycache__').mkdir()
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            self.pilot.load_operational_sources(str(base))
        self.assertEqual(cm.exception.code, 'bytecode_or_cache_present')
        base = self.copy_operational(self.root / 'op-extra-pyc')
        (base / 'evidence.pyc').write_bytes(b'x')
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            self.pilot.load_operational_sources(str(base))
        self.assertEqual(cm.exception.code, 'bytecode_or_cache_present')
        base = self.copy_operational(self.root / 'op-mode')
        os.chmod(base / 'run-pilot.sh', 0o644)
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            self.pilot.load_operational_sources(str(base))
        self.assertEqual(cm.exception.code, 'launcher_not_executable')

    def test_bootstrap_readme_documentation_compatibility(self):
        def load_copy(directory):
            saved_paths = dict(self.pilot._LOADED_MODULE_PATHS)
            saved_modules = {
                name: sys.modules.pop(name, None)
                for name in ('evidence', 'profile_parser')}
            saved_state = (self.pilot._EV, self.pilot._PP, self.pilot._BOOT)
            try:
                self.pilot.load_operational_sources(str(directory))
                boot = self.pilot._BOOT
                return {
                    'sha': boot['source_bundle_sha256'],
                    'bytes': boot['bundle_bytes'],
                    'raw_names': tuple(sorted(boot['raw'])),
                    'sha_names': tuple(sorted(boot['sha256'])),
                    'paths': tuple(sorted(boot['paths'])),
                    'modules': tuple(sorted(self.pilot._LOADED_MODULE_PATHS)),
                }
            finally:
                for name, module in saved_modules.items():
                    if module is None:
                        sys.modules.pop(name, None)
                    else:
                        sys.modules[name] = module
                self.pilot._LOADED_MODULE_PATHS.clear()
                self.pilot._LOADED_MODULE_PATHS.update(saved_paths)
                self.pilot._EV, self.pilot._PP, self.pilot._BOOT = saved_state

        base = self.copy_operational(self.root / 'op-base')
        base_boot = load_copy(base)
        expected_names = tuple(sorted(OPERATIONAL))
        for key in ('raw_names', 'sha_names', 'paths'):
            self.assertEqual(base_boot[key], expected_names)
        self.assertEqual(base_boot['modules'], ('evidence', 'profile_parser'))
        self.assertNotIn(b'README.md', base_boot['bytes'])

        installed = self.copy_operational(self.root / 'op-installed')
        shutil.copy2(PILOT_DIR / 'README.md', installed / 'README.md')
        installed_boot = load_copy(installed)
        self.assertEqual(installed_boot['sha'], base_boot['sha'])
        self.assertEqual(installed_boot['bytes'], base_boot['bytes'])
        self.assertEqual(installed_boot['raw_names'], expected_names)
        self.assertEqual(installed_boot['sha_names'], expected_names)
        self.assertEqual(installed_boot['modules'], ('evidence', 'profile_parser'))
        self.assertNotIn('README.md', installed_boot['modules'])

        changed = self.copy_operational(self.root / 'op-readme-changed')
        (changed / 'README.md').write_text('changed documentation only\n')
        changed_boot = load_copy(changed)
        self.assertEqual(changed_boot['sha'], base_boot['sha'])
        self.assertEqual(changed_boot['bytes'], base_boot['bytes'])

        removed = self.copy_operational(self.root / 'op-readme-removed')
        shutil.copy2(PILOT_DIR / 'README.md', removed / 'README.md')
        (removed / 'README.md').unlink()
        removed_boot = load_copy(removed)
        self.assertEqual(removed_boot['sha'], base_boot['sha'])
        self.assertEqual(removed_boot['bytes'], base_boot['bytes'])

        with_tests = self.copy_operational(self.root / 'op-readme-tests')
        shutil.copy2(PILOT_DIR / 'README.md', with_tests / 'README.md')
        (with_tests / 'tests').mkdir()
        tests_boot = load_copy(with_tests)
        self.assertEqual(tests_boot['sha'], base_boot['sha'])
        self.assertEqual(tests_boot['raw_names'], expected_names)
        self.assertEqual(tests_boot['modules'], ('evidence', 'profile_parser'))

        op_drift = self.copy_operational(self.root / 'op-readme-drift')
        shutil.copy2(PILOT_DIR / 'README.md', op_drift / 'README.md')
        with open(op_drift / 'pilot.py', 'ab') as f:
            f.write(b'\n# operational source drift\n')
        drift_boot = load_copy(op_drift)
        self.assertNotEqual(drift_boot['sha'], base_boot['sha'])
        self.assertEqual(drift_boot['raw_names'], expected_names)

        symlink_dir = self.copy_operational(self.root / 'op-readme-symlink')
        os.symlink(str(PILOT_DIR / 'README.md'),
                   str(symlink_dir / 'README.md'))
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            load_copy(symlink_dir)
        self.assertEqual(cm.exception.code, 'nonoperational_file_unsupported')

        dir_doc = self.copy_operational(self.root / 'op-readme-dir')
        (dir_doc / 'README.md').mkdir()
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            load_copy(dir_doc)
        self.assertEqual(cm.exception.code, 'nonoperational_file_unsupported')

        fifo_doc = self.copy_operational(self.root / 'op-readme-fifo')
        os.mkfifo(str(fifo_doc / 'README.md'))
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            load_copy(fifo_doc)
        self.assertEqual(cm.exception.code, 'nonoperational_file_unsupported')

        other_markdown = self.copy_operational(self.root / 'op-other-md')
        shutil.copy2(PILOT_DIR / 'README.md', other_markdown / 'OTHER.md')
        with self.assertRaises(self.pilot.BootstrapError) as cm:
            load_copy(other_markdown)
        self.assertEqual(cm.exception.code, 'unexpected_operational_entry')

        campaign = self.new_root('readme-launcher')
        self.create_campaign(
            campaign, captures=['seq=01 kind=legacy mode=timing'], prefix_end=1)
        p = subprocess.run(
            [str(LAUNCHER_PATH), 'status', '--root', campaign],
            capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('result=status_report', p.stdout)
        self.assertNotIn('unexpected_operational_entry', p.stderr)
        p = subprocess.run(
            [str(LAUNCHER_PATH), 'reconcile'],
            capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn('retired_command=reconcile', p.stderr)
        self.assertNotIn('unexpected_operational_entry', p.stderr)

    def test_module_origin_conflict_rejected(self):
        saved = dict(self.pilot._LOADED_MODULE_PATHS)
        try:
            self.pilot._LOADED_MODULE_PATHS.pop('evidence', None)
            with mock.patch.dict(sys.modules, {
                'evidence': type(sys)('evidence_bad')}, clear=False):
                sys.modules['evidence'].__file__ = str(self.root / 'evil-evidence.py')
                with self.assertRaises(self.pilot.BootstrapError) as cm:
                    self.pilot.load_operational_sources(str(PILOT_DIR))
                self.assertEqual(cm.exception.code, 'module_origin_conflict')
        finally:
            self.pilot._LOADED_MODULE_PATHS.update(saved)
            self.pilot.load_operational_sources(str(PILOT_DIR))

    def test_launcher_thin_contract_and_isolation(self):
        text = LAUNCHER_PATH.read_text()
        self.assertIn('python3', text)
        self.assertIn('-I -B -S', text)
        self.assertIn('exec env -i', text)
        self.assertNotIn('evidence.py', text)
        self.assertNotIn('flock', text)
        mode = LAUNCHER_PATH.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR)
        for cmd in ('reconcile', 'retry', 'decide'):
            p = subprocess.run([str(LAUNCHER_PATH), cmd], capture_output=True,
                               text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn('retired_command=' + cmd, p.stderr)
            self.assertNotIn('Traceback', p.stderr)
        p = subprocess.run([str(LAUNCHER_PATH)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn('usage:', p.stderr)
        root = self.new_root('launcher-campaign')
        captures = ['seq=01 kind=legacy mode=timing']
        self.create_campaign(root, captures=captures, prefix_end=1)
        opdir = self.copy_operational(self.root / 'op-launcher')
        evil = self.root / 'evil-import-dir'
        evil.mkdir()
        (evil / 'evidence.py').write_text('raise RuntimeError("evil evidence imported")\n')
        (evil / 'profile_parser.py').write_text('raise RuntimeError("evil parser imported")\n')
        cwd = self.root / 'launcher-cwd'
        cwd.mkdir()
        env = os.environ.copy()
        env['PYTHONPATH'] = str(evil)
        env['PYTHONUSERBASE'] = str(evil)
        env['PYTHONSTARTUP'] = str(evil / 'evidence.py')
        p = subprocess.run([str(opdir / 'run-pilot.sh'), 'status', '--root', root],
                           cwd=cwd, env=env, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('result=status_report', p.stdout)
        self.assertIn('next_admissible_seq=01', p.stdout)
        self.assertNotIn('evil', p.stderr)
        self.assertEqual(list(cwd.iterdir()), [])

    def test_source_bundle_change_and_interpreter_mismatch_refusal(self):
        root = self.new_root('source-drift')
        captures = ['seq=01 kind=legacy mode=timing']
        self.create_campaign(root, captures=captures, prefix_end=1)
        before = self.snapshot_tree(root)
        opdir = self.copy_operational(self.root / 'op-drift')
        p = subprocess.run([str(opdir / 'run-pilot.sh'), 'status', '--root', root],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(opdir / 'evidence.py', 'ab') as f:
            f.write(b'\n# source drift\n')
        p = subprocess.run([str(opdir / 'run-pilot.sh'), 'status', '--root', root],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 3)
        self.assertIn('source_bundle_changed_reverify', p.stderr)
        self.assertEqual(self.snapshot_tree(root), before)
        original = self.pilot._BOOT['interpreter']['python_version']
        try:
            self.pilot._BOOT['interpreter']['python_version'] = '0.0.0-mismatch'
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_status(root, {'observation_file': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code, 'interpreter_changed_reverify')
        finally:
            self.pilot._BOOT['interpreter']['python_version'] = original
        self.assertEqual(self.snapshot_tree(root), before)

    def test_fresh_verify_and_authority_lifecycle(self):
        root = self.new_root('verify-lifecycle')
        with self.build_patches():
            rc, out = self.capture_stdout(
                self.pilot.command_verify, root, str(self.project_root))
        self.assertEqual(rc, 0)
        self.assertIn('result=candidate_verified', out)
        meta = self.pilot._load_candidate_build_metadata(
            root, {'candidate': self.ev.validate_candidate_evidence(root)})
        self.assertEqual(meta['exe_ord_build_id'], self.ord_build_id)
        self.assertEqual(meta['exe_sym_build_id'], self.sym_build_id)
        self.assertEqual(meta['exe_ord_profile'], 'ordinary')
        self.assertEqual(meta['exe_sym_profile'], 'symbolized')
        self.assertEqual(sorted(os.listdir(root)),
                         ['candidate', 'writer.lock'])
        with self.build_patches():
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_verify(root, str(self.project_root))
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code, 'campaign_root_not_empty')
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_approve(root, 1)
        self.assertEqual(cm.exception.code, 'preregistration_missing')
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_authorize(root, {
                'seq': '01', 'prior_attempt': 'attempt-1',
                'prior_evidence_binding': '00' * 32, 'kind': 'replace',
                'reason_code': 'measurement_invalid',
                'authorization_ref': 'r', 'replacement_attempt': 'attempt-2',
                'observation_file': None})
        self.assertIn(cm.exception.exit_class, (3, 4))
        self.assertEqual(sorted(os.listdir(root)),
                         ['candidate', 'writer.lock'])
        captures = ['seq=01 kind=legacy mode=timing']
        self.assertEqual(self.pilot.command_preregister(
            root, 1, captures, ('measurement_invalid', 'attempt_incomplete')), 0)
        self.assertEqual(sorted(os.listdir(root)),
                         ['candidate', 'preregistration.txt', 'writer.lock'])
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_preregister(
                root, 1, captures,
                ('measurement_invalid', 'attempt_incomplete'))
        self.assertEqual(cm.exception.code, 'preregistration_already_exists')
        self.assertEqual(self.pilot.command_approve(root, 1), 0)
        self.assertEqual(sorted(os.listdir(root)),
                         ['RELEASE_APPROVED', 'candidate',
                          'preregistration.txt', 'writer.lock'])
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_approve(root, 1)
        self.assertEqual(cm.exception.code, 'approval_already_exists')
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertEqual(rc, 0)
        self.assertIn('state=ok', out)
        self.assertIn('next_admissible_seq=01', out)

    def test_verify_build_profile_and_tamper_refusals(self):
        root = self.new_root('bad-profile')
        ext = FakeExternal(self.root)
        ext.faults['ordinary_elf_debug_override'] = True
        with self.build_patches(ext):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_verify(root, str(self.project_root))
            self.assertEqual(cm.exception.code, 'executable_profile_mismatch')
        root = self.root / 'tamper-campaign'
        captures = ['seq=01 kind=legacy mode=timing']
        self.create_campaign(str(root), captures=captures, prefix_end=1)
        authority = self.ev.load_campaign_authority(str(root))
        meta = self.pilot._load_candidate_build_metadata(str(root), authority)
        with open(meta['exe_ord_path'], 'ab') as f:
            f.write(b'X')
        before = self.snapshot_tree(str(root))
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(str(root), {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.code,
                             'approved_executable_changed_refuse_rebuild')
        self.assertEqual(self.snapshot_tree(str(root)), before)
        root2 = self.root / 'bad-buildid-campaign'
        self.create_campaign(str(root2), captures=captures, prefix_end=1)
        meta_path = root2 / 'candidate' / 'build-metadata.txt'
        data = meta_path.read_bytes().replace(self.ord_build_id.encode(),
                                              ('99' * 20).encode())
        meta_path.write_bytes(data)
        before2 = self.snapshot_tree(str(root2))
        with self.synthetic_locks(), self.synthetic_quiescence():
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(str(root2), {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertIn(cm.exception.exit_class, (3, 4))
        self.assertEqual(self.snapshot_tree(str(root2)), before2)

    def test_status_plan_only_and_ordinary_release_flow(self):
        root = self.new_root('ordinary-flow')
        captures = ['seq=01 kind=legacy mode=timing',
                    'seq=02 kind=timing rows=1536 profile=A']
        authority = self.create_campaign(root, captures=captures, prefix_end=2)
        before = self.snapshot_tree(root)
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertEqual(rc, 0)
        self.assertIn('next_admissible_seq=01', out)
        rc, out = self.capture_stdout(
            self.pilot.command_release, root, {
                'plan_only': True, 'seq': None, 'attempt': None,
                'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0)
        self.assertIn('result=capture_plan_ready', out)
        self.assertIn('next_admissible_seq=01', out)
        self.assertEqual(self.snapshot_tree(root), before)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('wrong request should refuse')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '02', 'attempt': 'attempt-1',
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(rc, 3)
            self.assertIn('result=refused_requested_capture_not_admissible', out)
        self.assertEqual(self.snapshot_tree(root), before)
        launch = self.launcher_for({
            'timing': self.legacy_timing_output({'mode': 'timing'}),
        })
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0, out)
        self.assertIn('result=capture_completed', out)
        self.assertIn('outcome_class=decision_grade', out)
        manifest = pathlib.Path(root) / 'capture-01' / 'attempt-1' / 'attempt.manifest'
        self.assertTrue(manifest.is_file())
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertIn('contiguous_prefix=01', out)
        self.assertIn('next_admissible_seq=02', out)
        launch2 = self.launcher_for({
            'fit': self.timing_output('1536', 'A'),
        })
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch2):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '02', 'attempt': 'attempt-1',
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0, out)
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertIn('contiguous_prefix=01,02', out)

    def test_invalid_capture_and_manual_measurement_invalid_replacement(self):
        root = self.new_root('replacement-flow')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        bad_output = self.launcher_for({
            'timing': 'gb_workload workload=GB-W1 rows=2048\n'})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_output):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_completed', out)
        self.assertIn('validation_status=invalid', out)
        self.assertIn('outcome_class=invalid', out)
        manifest_path = pathlib.Path(root) / 'capture-01' / 'attempt-1' / 'attempt.manifest'
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertIn('first_unresolved_cell=01', out)
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', manifest_sha, 'replace',
            'measurement_invalid', replacement='attempt-2'), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha), 0)
        before_retry = self.snapshot_tree(root)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(rc, 3)
            self.assertIn(
                'result=replacement_pending_ordinary_continuation_blocked', out)
        self.assertEqual(self.snapshot_tree(root), before_retry)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-9',
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(rc, 3)
            self.assertIn('result=refused_replacement_attempt_mismatch', out)
        self.assertEqual(self.snapshot_tree(root), before_retry)
        launch_ok = lambda argv, attempt_dir, env, timeout: self.launcher_for(
            {'timing': self.legacy_timing_output({'mode': 'timing'})})(
                argv, attempt_dir, env, timeout)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch_ok):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0, out)
        self.assertIn('outcome_class=decision_grade', out)
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertIn('contiguous_prefix=01', out)
        # Valid result cannot be invalidated by a fresh measurement_invalid authorization.
        new_manifest_sha = hashlib.sha256(
            (pathlib.Path(root) / 'capture-01' / 'attempt-2' / 'attempt.manifest').read_bytes()
        ).hexdigest()
        before = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_authorization(
                root, authority, '01', 'attempt-2', new_manifest_sha, 'replace',
                'measurement_invalid', replacement='attempt-3')
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertEqual(self.snapshot_tree(root), before)

    def test_duplicate_decision_and_observation_refusals(self):
        root = self.new_root('decision-conflict')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        bad_output = self.launcher_for({'timing': 'bad\n'})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_output):
            self.assertEqual(self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})[0], 4)
        manifest_sha = hashlib.sha256(
            (pathlib.Path(root) / 'capture-01' / 'attempt-1' / 'attempt.manifest').read_bytes()
        ).hexdigest()
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', manifest_sha, 'replace',
            'measurement_invalid', replacement='attempt-2'), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha), 0)
        before = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_decision(root, auth_sha)
        self.assertIn(cm.exception.exit_class, (3, 4))
        self.assertEqual(self.snapshot_tree(root), before)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_decision(root, '00' * 32)
        self.assertIn(cm.exception.exit_class, (3, 4))
        malformed = pathlib.Path(root).parent / 'bad-observation.json'
        malformed.write_text('{bad json')
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_status(root, {'observation_file': str(malformed)})
        self.assertEqual(cm.exception.exit_class, 2)
        self.assertEqual(self.snapshot_tree(root), before)

    def test_partial_failure_observation_and_interrupted_replacement_chain(self):
        root = self.new_root('interrupted-chain')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        bad_output = self.launcher_for({'timing': 'bad\n'})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_output):
            self.assertEqual(self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})[0], 4)
        manifest_sha = hashlib.sha256(
            (pathlib.Path(root) / 'capture-01' / 'attempt-1' / 'attempt.manifest').read_bytes()
        ).hexdigest()
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', manifest_sha, 'replace',
            'measurement_invalid', replacement='attempt-2'), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha), 0)
        obs_path = self.root / 'attempt-2-observation.json'
        failed_launch = self.launcher_for({'timing': ''}, exit_status=143,
                                          timed_out=True)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=failed_launch):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': None, 'observation_out': str(obs_path)})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_interrupted_indeterminate', out)
        self.assertIn('observation_required=true', out)
        self.assertFalse(obs_path.exists())
        self.assertFalse((pathlib.Path(root) / 'capture-01' / 'attempt-2' /
                          'validation.txt').exists())
        inv_files = sorted((pathlib.Path(root) / 'inventories').iterdir())
        self.assertTrue(inv_files)
        inv_digest = inv_files[-1].name[len('partial-inventory-'):-len('.txt')]
        fake_obs = {
            'schema': self.ev.RAW_RESULT_OBSERVATION_SCHEMA,
            'seq_id': '01', 'attempt_id': 'attempt-2',
            'inventory_sha256': inv_digest,
            'determination': 'no_valid_result_established',
            'validator_identity': 'fabricated-validator',
            'observed_utc': '2026-12-22T13:31:00Z',
        }
        fake_obs_path = self.root / 'fabricated-obs.json'
        fake_obs_path.write_text(json.dumps(fake_obs))
        before = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_authorization(
                root, authority, '01', 'attempt-2', inv_digest, 'replace',
                'attempt_incomplete', replacement='attempt-3',
                obs_file=str(fake_obs_path))
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertIn('raw_result_observation_unverified', cm.exception.code)
        self.assertEqual(self.snapshot_tree(root), before)
        root2 = self.new_root('attempt-incomplete-chain')
        authority2 = self.create_campaign(root2, captures=captures, prefix_end=1)
        bad_output2 = self.launcher_for({'timing': 'bad\n'})
        obs2 = self.root / 'attempt-incomplete-obs.json'
        fail_manifest = self.pilot.PilotError(4, 'manifest_sync_failed')
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_output2), \
                mock.patch.object(self.pilot, '_publish_manifest', side_effect=fail_manifest):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': str(obs2)})
        self.assertEqual(rc, 4)
        self.assertTrue(obs2.is_file())
        obs = json.loads(obs2.read_text())
        self.assertEqual(obs['determination'], 'no_valid_result_established')
        self.assertEqual(self.make_authorization(
            root2, authority2, '01', 'attempt-1', obs['inventory_sha256'],
            'replace', 'attempt_incomplete', replacement='attempt-2',
            obs_file=str(obs2)), 0)
        auth_sha2 = self.newest_auth_digest(root2)
        self.assertEqual(self.make_decision(root2, auth_sha2, str(obs2)), 0)
        launch_ok = self.launcher_for({
            'timing': self.legacy_timing_output({'mode': 'timing'})})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch_ok):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': str(obs2), 'observation_out': None})
        self.assertEqual(rc, 0, out)
        rc, out = self.capture_stdout(
            self.pilot.command_status, root2, {'observation_file': str(obs2)})
        self.assertIn('contiguous_prefix=01', out)

    def test_existing_reservation_consumption_refused(self):
        root = self.new_root('consumed-reservation')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        bad_output = self.launcher_for({'timing': 'bad\n'})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_output):
            self.assertEqual(self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})[0], 4)
        manifest_sha = hashlib.sha256(
            (pathlib.Path(root) / 'capture-01' / 'attempt-1' / 'attempt.manifest').read_bytes()
        ).hexdigest()
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', manifest_sha, 'replace',
            'measurement_invalid', replacement='attempt-2'), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha), 0)
        decision_sha = self.newest_decision_digest(root)
        spec = self.cell_spec(authority, '01')
        ident = {
            'campaign_id': authority['approval']['campaign_id'],
            'campaign_root': root,
            'preregistration_sha256': authority['prereg_sha256'],
            'approval_sha256': authority['approval_sha256'],
            'fingerprint_sha256':
                authority['candidate']['fingerprint_sha256'],
            'source_bundle_sha256':
                authority['candidate']['source_bundle_sha256'],
            'seq_id': '01',
            'cell_b64': spec['cell_b64'],
            'cell_sha256': spec['cell_sha256'],
            'attempt_id': 'attempt-2',
            'replacement_decision_sha256': decision_sha,
            'predecessor_binding': 'none',
            'command_b64': self.ev.encode_command_argv(['synthetic-bench']),
            'created_utc': '2026-12-22T13:00:00Z',
        }
        self.ev.reserve_attempt(root, '01', 'attempt-2', ident)
        before = self.snapshot_tree(root)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not relaunch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(rc, 3)
        self.assertIn('result=refused_conflict', out)
        self.assertIn('interrupted_replacement_requires_new_decision', out)
        self.assertEqual(self.snapshot_tree(root), before)

    def test_status_predecessor_and_post_gap_conflicts(self):
        root = self.new_root('predecessor-conflict')
        captures = ['seq=01 kind=legacy mode=timing',
                    'seq=02 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=2)
        self.seed_valid_legacy_attempt(root, authority, '01', predecessor='none')
        self.seed_valid_legacy_attempt(root, authority, '02', predecessor='none')
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertEqual(rc, 0)
        self.assertIn('state=conflict', out)
        self.assertIn('predecessor_mismatch', out)
        self.assertIn('first_unresolved_cell=02', out)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 3)
        self.assertIn('result=refused_conflict', out)
        root2 = self.new_root('post-gap-conflict')
        captures3 = [f'seq={i:02d} kind=legacy mode=timing' for i in range(1, 4)]
        authority2 = self.create_campaign(root2, captures=captures3, prefix_end=3)
        self.seed_valid_legacy_attempt(root2, authority2, '01', predecessor='none')
        self.seed_valid_legacy_attempt(root2, authority2, '03', predecessor='none')
        rc, out = self.capture_stdout(
            self.pilot.command_status, root2, {'observation_file': None})
        self.assertIn('state=conflict', out)
        self.assertIn('post_gap_conflict=true', out)

    def test_valid_visible_result_preserved_on_manifest_failure(self):
        root = self.new_root('visible-result')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        obs_path = self.root / 'visible-observation.json'
        launch_ok = self.launcher_for({
            'timing': self.legacy_timing_output({'mode': 'timing'})})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch_ok), \
                mock.patch.object(self.pilot, '_publish_manifest',
                                  side_effect=self.pilot.PilotError(4, 'manifest_sync_failed')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': str(obs_path)})
        self.assertEqual(rc, 4)
        self.assertTrue(obs_path.is_file())
        obs = json.loads(obs_path.read_text())
        self.assertEqual(obs['determination'], 'valid_visible_result')
        self.assertFalse((pathlib.Path(root) / 'capture-01' / 'attempt-1' /
                          'attempt.manifest').exists())
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': str(obs_path)})
        self.assertIn('incomplete_publication_with_valid_result', out)

    def test_qualification_gate_and_profile_integration(self):
        root = self.new_root('profile-flow')
        captures = ['seq=01 kind=profile rows=1536 profile=A fits=1']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        expectations = self.qualification_expectations()
        launch = self.launcher_for({
            'profile': self.profile_markers('1536', 'A', 1)
        }, write_perf=lambda argv: 'record' in argv)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch), \
                mock.patch.object(self.pilot, '_collect_profile_exports',
                                  side_effect=self.make_profile_collector(self.sym_build_id)):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertIn('host-qualification_missing', cm.exception.code)
        self.assertFalse((pathlib.Path(root) / 'capture-01').exists())
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', 'cpu-clock'), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_acquire_host_qualification_context',
                                  return_value=self.qual_context(
                                      root, authority, expectations,
                                      kind='host-qualification')):
            rc, out = self.capture_stdout(self.pilot.command_qualify_host, root, {})
        self.assertEqual(rc, 0, out)
        self.assertIn('gate_passed=true', out)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.code, 'attribution-validation_missing')
        probe_dir = self.root / 'validation-probe'
        markers, samples, meta = self.write_validation_report_inputs(
            probe_dir, self.sym_build_id)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', 'cpu-clock'), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_run_attribution_validation_probe',
                                  return_value={'outcome': 'completed',
                                                'markers': markers,
                                                'samples': samples,
                                                'meta': meta,
                                                'build_id': self.sym_build_id}):
            rc, out = self.capture_stdout(
                self.pilot.command_validate_attribution, root, {})
        self.assertEqual(rc, 0, out)
        self.assertIn('gate_passed=true', out)
        changed = dict(expectations)
        changed['perf_version'] = 'perf version synthetic 2.0'
        with mock.patch.object(self.pilot, '_current_qualification_expectations',
                               return_value=changed):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': True, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch), \
                mock.patch.object(self.pilot, '_collect_profile_exports',
                                  side_effect=self.make_profile_collector(self.sym_build_id)):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0, out)
        self.assertIn('outcome_class=valid_but_inconclusive', out)
        manifest = pathlib.Path(root) / 'capture-01' / 'attempt-1' / 'attempt.manifest'
        self.assertTrue(manifest.is_file())
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertIn('contiguous_prefix=01', out)

    def test_qualification_outcomes_conflict_and_kind_separation(self):
        root = self.new_root('qual-outcomes')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        expectations = self.qualification_expectations()
        ctx_ok = self.qual_context(root, authority, expectations, 'success')
        self.pilot._publish_qualification(root, 'host-qualification', ctx_ok, expectations)
        self.assertTrue(self.pilot._validate_qualification_for_kind(
            root, 'host-qualification', expectations)['ok'])
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot._validate_qualification_for_kind(
                root, 'attribution-validation', expectations)
        self.assertEqual(cm.exception.code, 'attribution-validation_missing')
        ctx_failed = self.qual_context(root, authority, expectations, 'failed')
        self.pilot._publish_qualification(root, 'host-qualification', ctx_failed, expectations)
        before = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot._validate_qualification_for_kind(
                root, 'host-qualification', expectations)
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertIn('qualification_gate_refused', cm.exception.code)
        self.assertEqual(self.snapshot_tree(root), before)
        root2 = self.new_root('qual-incomplete')
        authority2 = self.create_campaign(root2, captures=captures, prefix_end=1)
        ctx_inc = self.qual_context(root2, authority2, expectations, 'incomplete')
        self.pilot._publish_qualification(
            root2, 'attribution-validation', ctx_inc, expectations)
        with self.assertRaises(self.pilot.PilotError):
            self.pilot._validate_qualification_for_kind(
                root2, 'attribution-validation', expectations)

    def test_profile_parser_mismatch_and_nonzero_loss_classification(self):
        root = self.new_root('profile-bad')
        captures = ['seq=01 kind=profile rows=1536 profile=A fits=1']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        expectations = self.qualification_expectations()
        for kind, ctx in [('host-qualification', self.qual_context(root, authority, expectations, kind='host-qualification')),
                          ('attribution-validation', self.qual_context(root, authority, expectations, kind='attribution-validation'))]:
            self.pilot._publish_qualification(root, kind, ctx, expectations)
        launch = self.launcher_for({'profile': self.profile_markers('1536', 'A', 1)})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch), \
                mock.patch.object(self.pilot, '_collect_profile_exports',
                                  side_effect=self.make_profile_collector(
                                      self.sym_build_id, bad_clock=True)):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 4)
        self.assertIn('validation_status=invalid', out)
        root2 = self.new_root('profile-loss')
        authority2 = self.create_campaign(root2, captures=captures, prefix_end=1)
        expectations2 = self.qualification_expectations()
        for kind in ('host-qualification', 'attribution-validation'):
            self.pilot._publish_qualification(
                root2, kind,
                self.qual_context(root2, authority2, expectations2, kind=kind), expectations2)
        launch2 = self.launcher_for({'profile': self.profile_markers('1536', 'A', 1)})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations2), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch2), \
                mock.patch.object(self.pilot, '_collect_profile_exports',
                                  side_effect=self.make_profile_collector(
                                      self.sym_build_id, nonzero_loss=True)):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0, out)
        self.assertIn('outcome_class=valid_but_inconclusive', out)

    def test_locking_process_and_child_fd_boundaries(self):
        root = self.new_root('lock-test')
        captures = ['seq=01 kind=legacy mode=timing']
        self.create_campaign(root, captures=captures, prefix_end=1)
        written = []
        def release_later():
            return mock.MagicMock(release=lambda: None)
        with mock.patch.object(self.ev, 'acquire_operational_measurement_lock',
                               side_effect=lambda: (written.append('measurement'),
                                                    self.ev._acquire_synthetic_measurement_lock(
                                                        str(self.root / 'lock-m')))[1]):
            locks = self.pilot._acquire_ordered_locks(root)
            self.assertEqual(len(locks), 2)
            locks[1].release()
            locks[0].release()
        self.assertEqual(written, ['measurement'])
        other = self.ev.acquire_campaign_lock(root, 'exclusive')
        try:
            with mock.patch.object(self.pilot, '_acquire_ordered_locks',
                                   wraps=self.pilot._acquire_ordered_locks), \
                    mock.patch.object(self.ev, 'acquire_operational_measurement_lock',
                                      side_effect=AssertionError('must not lock host')):
                with self.assertRaises(self.pilot.PilotError) as cm:
                    self.pilot._acquire_ordered_locks(root)
                self.assertEqual(cm.exception.exit_class, 3)
        finally:
            other.release()
        measurement_path = self.root / 'contended-measure.lock'
        holder = self.ev._acquire_synthetic_measurement_lock(str(measurement_path))
        try:
            with mock.patch.object(
                    self.ev, 'acquire_operational_measurement_lock',
                    side_effect=lambda: self.ev._acquire_synthetic_measurement_lock(
                        str(measurement_path))):
                with self.assertRaises(self.pilot.PilotError) as cm:
                    self.pilot._acquire_ordered_locks(root)
                self.assertEqual(cm.exception.exit_class, 3)
            check_lock = self.ev.acquire_campaign_lock(root, 'exclusive')
            check_lock.release()
        finally:
            holder.release()
        with self.synthetic_quiescence():
            self.assertEqual(
                self.pilot._build_quiescence_observation(root)['status'],
                'positive_quiescent')
        with mock.patch.object(self.pilot, '_observe_host_processes',
                               return_value={'relevant': [{'pid': 1}],
                                             'scanned': 1,
                                             'indeterminate': False}):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._build_quiescence_observation(root)
            self.assertEqual(cm.exception.code, 'host_not_quiescent')
        with mock.patch.object(self.pilot, '_observe_host_processes',
                               return_value={'relevant': [],
                                             'scanned': 0,
                                             'indeterminate': True}):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._build_quiescence_observation(root)
            self.assertEqual(cm.exception.code,
                             'quiescence_observation_indeterminate')
        self.assertTrue(self.pilot._is_relevant_process(
            ['gradient_boosting-abc', 'fit'], '/tmp/gradient_boosting-abc', '', root))
        self.assertTrue(self.pilot._is_relevant_process(
            ['/usr/bin/perf', 'record', '-o', '/x/perf.data', '--', 'gradient_boosting_bench'],
            '/usr/bin/perf', '', root))
        self.assertFalse(self.pilot._is_relevant_process(
            ['python3', 'unrelated.py'], '/usr/bin/python3', '', root))
        real = self.pilot._observe_host_processes(root)
        self.assertFalse(real['indeterminate'])
        self.assertTrue(all(p['pid'] != os.getpid() for p in real['relevant']))
        refused_attempt = self.root / 'child-guard-refused-attempt'
        refused_attempt.mkdir()
        with mock.patch.object(
                self.pilot, '_require_process_lifecycle_prerequisites',
                side_effect=self.pilot.PilotError(
                    3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                    details={'reason': 'platform_unsupported'})), \
                mock.patch.object(
                    self.pilot.subprocess, 'Popen',
                    side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._launch_child(
                    ['/bin/true'], str(refused_attempt), {}, 1)
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertEqual(cm.exception.code,
                         self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(list(refused_attempt.iterdir()), [])
        attempt = self.root / 'child-fd-attempt'
        attempt.mkdir()
        child = self.pilot._spawn_child_process(
            [sys.executable, '-B', '-c',
             'import os; print(",".join(str(fd) for fd in range(3, 64) if os.path.exists(f"/proc/self/fd/{fd}")))'],
            str(attempt), {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}, 5)
        self.assertEqual(child['exit_status'], 0)
        self.assertEqual((attempt / 'stdout.log').read_text().strip(), '')

    def test_prefix42_terminal_hv_independence_and_durability_failure(self):
        root = self.new_root('prefix42')
        captures = [f'seq={i:02d} kind=legacy mode=timing' for i in range(1, 43)]
        authority = self.create_campaign(root, captures=captures, prefix_end=42)
        previous = 'none'
        for idx in range(1, 43):
            seq_id = f'{idx:02d}'
            rec = self.seed_valid_legacy_attempt(
                root, authority, seq_id, predecessor=previous)
            previous = self.ev.compute_predecessor_binding(
                seq_id, 'attempt-1', rec['identity_sha256'],
                rec['manifest_sha256'])
        rc, out = self.capture_stdout(
            self.pilot.command_status, root, {'observation_file': None})
        self.assertEqual(rc, 0)
        self.assertIn('contiguous_prefix=01,02', out)
        self.assertIn('terminal_status=approved_prefix_complete_structural', out)
        rc, out = self.capture_stdout(
            self.pilot.command_release, root, {
                'plan_only': True, 'seq': None, 'attempt': None,
                'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0)
        self.assertIn('terminal_status=approved_prefix_complete_structural', out)
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch cell 43')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 3)
        self.assertIn('result=approved_prefix_complete', out)
        self.assertFalse((pathlib.Path(root) / 'capture-43').exists())
        original = self.ev.reestablish_attempt_durability
        def fail_sync(*args, **kwargs):
            raise self.ev.PublicationError('synthetic_sync_failed')
        try:
            self.ev.reestablish_attempt_durability = fail_sync
            with self.synthetic_locks(), \
                    self.synthetic_quiescence():
                rc, out = self.capture_stdout(
                    self.pilot.command_release, root, {
                        'plan_only': False, 'seq': None, 'attempt': None,
                        'observation_file': None, 'observation_out': None})
            self.assertEqual(rc, 4)
            self.assertIn('result=prefix_durability_unconfirmed', out)
        finally:
            self.ev.reestablish_attempt_durability = original

    def test_toolchain_environment_and_build_evidence(self):
        malicious = {
            'RUSTFLAGS': '--evil',
            'CARGO_ENCODED_RUSTFLAGS': '--evil',
            'CARGO_BUILD_RUSTC_WRAPPER': '/evil/wrapper',
            'RUSTC_WRAPPER': '/evil/wrapper',
            'PYTHONPATH': '/evil/python',
            'PYTHONSTARTUP': '/evil/startup.py',
            'CARGO_PROFILE_BENCH_DEBUG': '9',
            'CARGO_PROFILE_BENCH_DEBUG_ASSERTIONS': 'true',
        }
        with mock.patch.object(
                self.pilot.pwd, 'getpwuid',
                return_value=types.SimpleNamespace(pw_dir=str(self.fake_home))), \
                mock.patch.dict(os.environ, malicious, clear=False):
            tc = self.pilot._resolve_toolchain()
            env = self.pilot._cargo_environment(tc, '/tmp/synthetic-target', False)
            sym = self.pilot._cargo_environment(tc, '/tmp/synthetic-target', True)
        self.assertEqual(tc['home'], str(self.fake_home))
        self.assertTrue(tc['cargo_path'].startswith(str(self.fake_home)))
        self.assertEqual(tc['cargo_realpath'], tc['rustup_realpath'])
        self.assertTrue(tc['rustup_shim'])
        self.assertEqual(len(tc['cargo_sha256']), 64)
        self.assertEqual(set(env.keys()), {
            'HOME', 'PATH', 'CARGO_HOME', 'RUSTUP_HOME', 'LC_ALL', 'LANG',
            'CARGO_TERM_COLOR', 'CARGO_PROFILE_BENCH_DEBUG',
            'CARGO_PROFILE_BENCH_DEBUG_ASSERTIONS', 'CARGO_TARGET_DIR'})
        self.assertNotIn('RUSTFLAGS', env)
        self.assertNotIn('PYTHONPATH', env)
        self.assertNotIn('RUSTC_WRAPPER', env)
        self.assertEqual(env['CARGO_PROFILE_BENCH_DEBUG'], '0')
        self.assertEqual(env['CARGO_PROFILE_BENCH_DEBUG_ASSERTIONS'], 'false')
        self.assertEqual(sym['CARGO_PROFILE_BENCH_DEBUG'], '2')
        self.assertEqual(sym['CARGO_PROFILE_BENCH_DEBUG_ASSERTIONS'], 'false')
        self.assertTrue(env['PATH'].startswith(tc['cargo_bin_dir'] + ':'))
        root = self.new_root('build-evidence')
        ext = FakeExternal(self.root)
        with self.build_patches(ext):
            self.assertEqual(self.pilot.command_verify(
                root, str(self.project_root)), 0)
        authority = {'candidate': self.ev.validate_candidate_evidence(root)}
        meta = self.pilot._load_candidate_build_metadata(root, authority)
        self.assertTrue(meta['cargo_path'].startswith(str(self.fake_home)))
        self.assertEqual(meta['cargo_sha256'], tc['cargo_sha256'])
        self.assertEqual(meta['cargo_version_line'], 'cargo 1.90.0-synthetic')
        self.assertIn('rustc 1.90.0-synthetic', meta['rustc_version_line'])
        ord_profile = json.loads(meta['ordinary_profile_fields'])
        sym_profile = json.loads(meta['symbolized_profile_fields'])
        self.assertEqual(ord_profile['debuginfo'], 0)
        self.assertEqual(sym_profile['debuginfo'], 2)
        self.assertFalse(ord_profile['debug_assertions'])
        self.assertFalse(sym_profile['debug_assertions'])
        self.assertTrue(ord_profile['test'])
        self.assertTrue(sym_profile['test'])
        self.assertFalse(ord_profile['target_test'])
        self.assertFalse(sym_profile['target_test'])
        be = pathlib.Path(root) / 'candidate' / 'build-evidence'
        self.assertTrue((be / 'MANIFEST.txt').is_file())
        self.assertTrue((be / 'summary.json').is_file())
        self.assertIn('compiler-artifact',
                      (be / 'ordinary.json').read_text())
        self.assertEqual(
            self.pilot._file_sha256(be / 'MANIFEST.txt'),
            meta['build_evidence_manifest_sha256'])
        synthetic_commands = [c for c in ext.commands if 'bench' in c]
        self.assertEqual(len(synthetic_commands), 2)
        for argv, env_item in zip(ext.commands, ext.envs):
            if 'bench' in argv:
                self.assertNotIn('RUSTFLAGS', env_item)
                self.assertIn('CARGO_PROFILE_BENCH_DEBUG_ASSERTIONS', env_item)
        # Verify a fresh build artifact collection actually used the fake tool.
        self.assertTrue(any(c[0].endswith('/cargo') for c in ext.commands))

    def test_build_profile_artifact_containment_and_failure_preservation(self):
        cases = [
            ('wrong_opt', {'ordinary_profile_opt_level': '2'},
             'cargo_profile_mismatch'),
            ('wrong_ord_debuginfo', {'ordinary_profile_debuginfo': 2},
             'cargo_profile_mismatch'),
            ('ord_debuginfo_type', {'ordinary_profile_debuginfo': '0'},
             'cargo_profile_mismatch'),
            ('ord_debuginfo_bool', {'ordinary_profile_debuginfo': False},
             'cargo_profile_mismatch'),
            ('ord_debug_assertions', {'ordinary_profile_debug_assertions': True},
             'cargo_profile_mismatch'),
            ('ord_profile_test_false', {'ordinary_profile_test': False},
             'cargo_profile_mismatch'),
            ('ord_profile_test_missing', {'ordinary_missing_profile_test': True},
             'cargo_profile_missing'),
            ('missing_profile', {'ordinary_missing_profile': True},
             'cargo_profile_missing'),
            ('wrong_sym_debuginfo', {'symbolized_profile_debuginfo': 0},
             'cargo_profile_mismatch'),
            ('target_test_true', {'ordinary_target_test': True},
             'cargo_target_test_mismatch'),
            ('target_test_missing', {'ordinary_missing_target_test': True},
             'cargo_target_missing'),
            ('wrong_target', {'ordinary_wrong_target': True},
             'cargo_artifact_selection_failed'),
            ('duplicate_artifact', {'ordinary_duplicate_artifact': True},
             'cargo_artifact_selection_failed'),
            ('outside_target', {'ordinary_outside_target': True},
             'cargo_artifact_outside_target'),
            ('symlink_escape', {'ordinary_symlink_escape': True},
             'cargo_artifact_executable_unsupported'),
            ('missing_executable', {'ordinary_missing_executable': True},
             'cargo_artifact_executable_missing'),
            ('build_failure', {'ordinary_build_rc': 1},
             'cargo_ordinary_build_failed'),
            ('dry_run_failure', {'ordinary_dry_run_rc': 1},
             'ordinary_dry_run_failed'),
            ('dry_run_marker', {'ordinary_dry_run_missing_marker': True},
             'ordinary_dry_run_failed'),
        ]
        for name, faults, code in cases:
            with self.subTest(case=name):
                root = self.new_root('build-fault-' + name)
                ext = FakeExternal(self.root)
                ext.faults.update(faults)
                with self.build_patches(ext):
                    with self.assertRaises(self.pilot.PilotError) as cm:
                        self.pilot.command_verify(root, str(self.project_root))
                    self.assertEqual(cm.exception.code, code)
                summary = pathlib.Path(root) / 'candidate' / 'build-evidence' / 'summary.json'
                self.assertTrue(summary.is_file())
                self.assertEqual(
                    json.loads(summary.read_text()).get('error', {}).get('code'),
                    code)

    def test_release_u2_refusal_before_reservation_and_terminal_independence(self):
        root = self.new_root('u2-ordinary')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        before = self.snapshot_tree(root)
        guard_refusal = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                guard_refusal, \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root), before)
        self.assertFalse((pathlib.Path(root) / 'capture-01').exists())
        self.assertFalse((pathlib.Path(root) / 'inventories').exists())
        root2 = self.new_root('u2-replacement')
        authority2 = self.create_campaign(root2, captures=captures, prefix_end=1)
        bad_out = self.launcher_for({'timing': 'bad\n'})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_out):
            self.assertEqual(self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})[0], 4)
        manifest_sha = hashlib.sha256(
            (pathlib.Path(root2) / 'capture-01' / 'attempt-1' / 'attempt.manifest').read_bytes()
        ).hexdigest()
        self.assertEqual(self.make_authorization(
            root2, authority2, '01', 'attempt-1', manifest_sha, 'replace',
            'measurement_invalid', replacement='attempt-2'), 0)
        auth_sha = self.newest_auth_digest(root2)
        self.assertEqual(self.make_decision(root2, auth_sha), 0)
        before2 = self.snapshot_tree(root2)
        guard_refusal2 = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                guard_refusal2, \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root2, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root2), before2)
        self.assertFalse((pathlib.Path(root2) / 'capture-01' / 'attempt-2').exists())
        rc, out = self.capture_stdout(
            self.pilot.command_status, root2, {'observation_file': None})
        self.assertIn('authorized_replacement_seq=01', out)
        self.assertIn('authorized_replacement_attempt=attempt-2', out)

    def test_post_reservation_failure_boundaries_preserve_indeterminate(self):
        root = self.new_root('post-res-write-fail')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        obs_path = self.root / 'post-res-write-obs.json'
        original_write = self.pilot._write_attempt_artifact

        def fail_command(attempt_dir, name, data):
            if name == 'command.txt':
                raise self.pilot.PilotError(4, 'command_artifact_write_failed')
            return original_write(attempt_dir, name, data)

        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_write_attempt_artifact',
                                  side_effect=fail_command), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': str(obs_path)})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_failed_partial_evidence_preserved', out)
        self.assertIn('reason=command_artifact_write_failed', out)
        self.assertIn('observation_required=true', out)
        self.assertIn('determination=indeterminate_validation_required', out)
        self.assertFalse(obs_path.exists())
        attempt_dir = pathlib.Path(root) / 'capture-01' / 'attempt-1'
        self.assertTrue((attempt_dir / 'attempt-identity.txt').is_file())
        self.assertFalse((attempt_dir / 'validation.txt').exists())
        self.assertFalse((attempt_dir / 'attempt.manifest').exists())
        self.assertTrue(list((pathlib.Path(root) / 'inventories').iterdir()))
        post_write = self.snapshot_tree(root)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc2, out2 = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(rc2, 3)
        self.assertEqual(self.snapshot_tree(root), post_write)
        root2 = self.new_root('post-res-launch-fail')
        authority2 = self.create_campaign(root2, captures=captures, prefix_end=1)
        obs2 = self.root / 'post-res-launch-obs.json'
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=self.pilot.PilotError(
                                      4, 'capture_launch_failed')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': str(obs2)})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_failed_partial_evidence_preserved', out)
        self.assertIn('reason=capture_launch_failed', out)
        self.assertIn('observation_required=true', out)
        self.assertFalse(obs2.exists())
        self.assertFalse((pathlib.Path(root2) / 'capture-01' / 'attempt-1' /
                          'validation.txt').exists())
        self.assertFalse((pathlib.Path(root2) / 'capture-01' / 'attempt-1' /
                          'attempt.manifest').exists())

    def _write_proc_root(self, name, records, *, paranoid='2', kptr='0',
                         max_rate='4000'):
        root = self.root / name
        (root / 'sys' / 'kernel').mkdir(parents=True, exist_ok=True)
        (root / 'sys' / 'kernel' / 'perf_event_paranoid').write_text(paranoid + '\n')
        (root / 'sys' / 'kernel' / 'kptr_restrict').write_text(kptr + '\n')
        (root / 'sys' / 'kernel' / 'perf_event_max_sample_rate').write_text(
            max_rate + '\n')
        write_synthetic_self_proc(root)
        for rec in records:
            pid = rec['pid']
            d = root / str(pid)
            d.mkdir(parents=True, exist_ok=True)
            ppid = rec.get('ppid', 1)
            pgrp = rec.get('pgrp', pid)
            session = rec.get('session', pid)
            stat_fields = [rec.get('state', 'S'), str(ppid), str(pgrp),
                           str(session)] + \
                ['0'] * 15 + [str(rec.get('start_time', '0'))]
            (d / 'stat').write_text(
                f'{pid} (comm) ' + ' '.join(stat_fields) + '\n')
            if rec.get('cmdline') is not None:
                args = rec['cmdline']
                (d / 'cmdline').write_bytes(
                    b'\x00'.join(a.encode() for a in args) + b'\x00')
            if rec.get('exe') is not None:
                os.symlink(rec['exe'], d / 'exe')
            if rec.get('cwd') is not None:
                os.symlink(rec['cwd'], d / 'cwd')
            if rec.get('fds'):
                (d / 'fd').mkdir()
                for fd, target in rec['fds'].items():
                    os.symlink(target, d / 'fd' / str(fd))
        return root

    def test_observe_host_processes_production_scanner(self):
        own_pid = os.getpid()
        parent_pid = 9001
        proc = self.root / 'scanner-proc'
        records = [
            {'pid': 1, 'ppid': 0, 'cmdline': ['init', 'unrelated']},
            {'pid': parent_pid, 'ppid': 1, 'cmdline': ['gradient_boosting-parent']},
            {'pid': own_pid, 'ppid': parent_pid,
             'cmdline': ['gradient_boosting-self']},
            {'pid': 101, 'cmdline': ['python3', 'unrelated.py'],
             'exe': '/usr/bin/python3'},
            {'pid': 102, 'cmdline': ['/x/gradient_boosting-bin', 'fit'],
             'exe': '/x/gradient_boosting-bin', 'pgrp': 102, 'session': 102},
            {'pid': 103, 'cmdline': ['helper-child'], 'pgrp': 102, 'session': 102},
            {'pid': 104, 'cmdline': ['/other/root/gradient_boosting-bin', 'memory'],
             'pgrp': 104, 'session': 104},
            {'pid': 105, 'cmdline': ['python3', str(proc) + '/script.py'],
             'fds': {3: str(proc) + '/capture-01/attempt-1/perf.data'}},
            {'pid': 106, 'cmdline': ['python3', 'unrelated.py'],
             'fds': {3: str(proc) + '/notes.txt'}},
        ]
        self._write_proc_root('scanner-proc', records)
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(proc)):
            result = self.pilot._observe_host_processes(str(proc))
            pids = {p['pid'] for p in result['relevant']}
            self.assertEqual(pids, {102, 103, 104, 105})
            self.assertNotIn(own_pid, pids)
            self.assertNotIn(parent_pid, pids)
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._build_quiescence_observation(str(proc))
            self.assertEqual(cm.exception.code, 'host_not_quiescent')
        empty = self.root / 'scan-empty'
        empty.mkdir()
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(empty)):
            self.assertEqual(
                self.pilot._build_quiescence_observation(
                    str(empty))['status'], 'positive_quiescent')
        denied = self.root / 'scan-denied'
        self._write_proc_root('scan-denied', [
            {'pid': 201, 'cmdline': ['anything']}])
        target_dir = denied / '201'
        os.chmod(target_dir, 0o000)
        try:
            with mock.patch.object(self.pilot, 'PROC_ROOT', str(denied)):
                with self.assertRaises(self.pilot.PilotError) as cm:
                    self.pilot._observe_host_processes(str(denied))
                self.assertEqual(cm.exception.code,
                                 'process_observation_indeterminate')
        finally:
            os.chmod(target_dir, 0o755)

    def test_profile_plan_only_and_old_format_root_refusal(self):
        old_root = self.root / 'old-format-root'
        (old_root / 'candidate').mkdir(parents=True)
        (old_root / 'candidate' / 'fingerprint.txt').write_text(
            'schema=gb-scaling-pilot-candidate-fingerprint-v1\n'
            'design_sha256=' + '00' * 32 + '\n')
        before = self.snapshot_tree(str(old_root))
        with self.assertRaises(self.pilot.PilotError):
            self.pilot.command_status(str(old_root), {'observation_file': None})
        self.assertEqual(self.snapshot_tree(str(old_root)), before)
        root = self.new_root('profile-plan')
        captures = ['seq=01 kind=profile rows=1536 profile=A fits=1']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        expectations = self.qualification_expectations()
        for kind in ('host-qualification', 'attribution-validation'):
            ctx = self.qual_context(root, authority, expectations, kind=kind)
            self.pilot._publish_qualification(root, kind, ctx, expectations)
        plan_expectations = self.qualification_expectations()
        with mock.patch.object(self.pilot, '_current_qualification_expectations',
                               return_value=plan_expectations):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': True, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 0)
        self.assertIn('result=capture_plan_ready', out)
        self.assertIn('contiguous_prefix=', out)
        root2 = self.new_root('profile-plan-missing-hv')
        self.create_campaign(root2, captures=captures, prefix_end=1)
        with mock.patch.object(self.pilot, '_current_qualification_expectations',
                               return_value=self.qualification_expectations()):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root2, {
                    'plan_only': True, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertIn('host-qualification_missing', cm.exception.code)
        root3 = self.new_root('profile-event-pending')
        authority3 = self.create_campaign(root3, captures=captures, prefix_end=1)
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', 'pending-maintainer'):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._current_qualification_expectations(root3, authority3)
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code, 'profile_event_pending_approval')

    def test_host_qualification_probe_production_and_command_binding(self):
        root = self.new_root('host-prod')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        event = 'synthetic-event'

        def fresh_ext():
            ext = FakeExternal(self.root)
            ext.perf_header, ext.perf_script, ext.perf_raw = \
                self.synthetic_perf_outputs(event, self.fake_sh_build_id)
            return ext

        ext = fresh_ext()
        expectations = self.production_expectations(root, ext, event=event)
        expected_host = [
            str(self.fake_perf), 'record', '-k', 'CLOCK_MONOTONIC', '-T',
            '-e', event, '-F', '4000', '--strict-freq', '--call-graph',
            'dwarf', '-o',
            expectations['host_probe_dir'] + '/host-probe.perf.data',
            '--', str(self.fake_sh), '-c',
            'i=0; while [ $i -lt 400000 ]; do i=$((i+1)); done']
        self.assertEqual(expectations['host_command_argv'], expected_host)
        self.assertEqual(
            self.pilot._gate_expectation_kwargs(
                expectations, 'host-qualification')['expected_command_argv'],
            expected_host)
        self.assertIn('--rows', expectations['attribution_command_argv'])
        self.assertEqual(
            expectations['attribution_command_argv'][
                expectations['attribution_command_argv'].index('--rows') + 1],
            '1536')
        caps = []
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT', str(self.host_proc)), \
                mock.patch.object(self.pilot, '_run_process', side_effect=ext.run), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=self.fake_probe_launch(caps)):
            ctx = self.pilot._acquire_host_qualification_context(
                root, authority, expectations)
        self.assertEqual(ctx['outcome'], 'success')
        self.assertEqual(caps[0], expectations['host_command_argv'])
        probe_dir = pathlib.Path(expectations['host_probe_dir'])
        self.assertIn('outcome=success', (probe_dir / 'result.txt').read_text())
        self.assertIn('host_probe_metadata=ok',
                      (probe_dir / 'evidence.txt').read_text())
        rec = self.pilot._publish_qualification(
            root, 'host-qualification', ctx, expectations)
        qdir = pathlib.Path(root) / 'qualification'
        host_files = [p for p in qdir.iterdir()
                      if p.name.startswith('host-qualification-')]
        self.assertTrue(host_files)
        receipt_text = host_files[-1].read_text()
        cmd_b64 = None
        for line in receipt_text.splitlines():
            if line.startswith('command_b64='):
                cmd_b64 = line.split('=', 1)[1]
        self.assertIsNotNone(cmd_b64)
        decoded = json.loads(self.ev.decode_b64(cmd_b64).decode('utf-8'))
        self.assertEqual(decoded, caps[0])
        self.assertEqual(decoded, expected_host)
        self.assertEqual(caps[0], expected_host)
        self.assertTrue(self.pilot._validate_qualification_for_kind(
            root, 'host-qualification', expectations)['ok'])
        for mutate in (
                lambda a: a + ['--extra'],
                lambda a: [x for x in a if x != '--strict-freq'],
                lambda a: a[:1] + ['--dry-run'] + a[1:],
                lambda a: [str(self.fake_sh)] + a[1:]):
            changed = dict(expectations)
            changed['host_command_argv'] = mutate(list(expected_host))
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._validate_qualification_for_kind(
                    root, 'host-qualification', changed)
            self.assertEqual(cm.exception.exit_class, 3)

        def run_failure(tag, *, mutate=None, proc_kwargs=None,
                        launch=None, guard_refusal=False, event_value=event):
            exp = self.clone_expectations(expectations, tag)
            ext2 = fresh_ext()
            if mutate is not None:
                mutate(ext2)
            proc = self._write_proc_root(
                'proc-' + tag,
                [{'pid': 1, 'ppid': 0, 'cmdline': ['unrelated']}],
                **(proc_kwargs or {}))
            launch_fn = launch or self.fake_probe_launch([])
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(
                    self.pilot, 'PROFILE_EVENT', event_value))
                if guard_refusal:
                    stack.enter_context(mock.patch.object(
                        self.pilot, '_require_process_lifecycle_prerequisites',
                        side_effect=self.pilot.PilotError(
                            3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                            details={'reason': 'platform_unsupported'})))
                stack.enter_context(mock.patch.object(
                    self.pilot, 'PROC_ROOT', str(proc)))
                stack.enter_context(mock.patch.object(
                    self.pilot, '_run_process', side_effect=ext2.run))
                stack.enter_context(mock.patch.object(
                    self.pilot, '_launch_child', side_effect=launch_fn))
                return self.pilot._acquire_host_qualification_context(
                    root, authority, exp), exp

        def check_failed(tag, reason, **kwargs):
            res, exp = run_failure(tag, **kwargs)
            self.assertEqual(res['outcome'], 'failed')
            text = (pathlib.Path(exp['host_probe_dir']) / 'result.txt').read_text()
            self.assertIn(reason, text)

        def bad_clock(ext):
            ext.perf_header = ext.perf_header.replace(
                'clockid: monotonic (1)', 'clockid: realtime (0)')

        def bad_bid(ext):
            ext.perf_header = ext.perf_header.replace(
                self.fake_sh_build_id, '99' * 20)

        def missing_units(ext):
            ext.perf_header = ext.perf_header.replace('# period-unit: ns\n', '')

        def nonzero_loss(ext):
            _, _, raw = self.synthetic_perf_outputs(
                event, self.fake_sh_build_id, lost_nonzero=True)
            ext.perf_raw = raw

        def no_samples(ext):
            ext.perf_script = ''

        def no_stacks(ext):
            _, script, _ = self.synthetic_perf_outputs(
                event, self.fake_sh_build_id, no_stacks=True)
            ext.perf_script = script

        check_failed('bad-clock', 'clockid_mismatch', mutate=bad_clock)
        check_failed('bad-bid', 'build_id_mismatch', mutate=bad_bid)
        check_failed('no-units', 'period_units_missing', mutate=missing_units)
        check_failed('nonzero-loss', 'lost_events_nonzero', mutate=nonzero_loss)
        check_failed('no-samples', 'no_samples', mutate=no_samples)
        check_failed('no-stacks', 'no_callchain_stacks', mutate=no_stacks)
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_failure(
                'dry-run',
                mutate=lambda e: e.faults.update({'host_dry_run_rc': 1}))
        self.assertEqual(cm.exception.code, 'host_probe_dryrun_failed')
        self.assertFalse(
            (self.root / 'probe-host-dry-run' / 'result.txt').exists())
        self.assertTrue(
            (self.root / 'probe-host-dry-run' / 'dryrun.txt').is_file())
        check_failed('paranoid', 'perf_event_paranoid_blocks_userspace',
                     proc_kwargs={'paranoid': '3'})
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_failure('launch-fail', launch=self.pilot.PilotError(
                4, 'capture_launch_failed'))
        self.assertEqual(cm.exception.code, 'host_probe_launch_failed')

        def host_exit_launch(status, *, timed_out=False):
            base = self.fake_probe_launch([])

            def launch(argv, attempt_dir, env, timeout):
                child = base(argv, attempt_dir, env, timeout)
                if not (len(argv) == 3 and argv[1] == '-c' and
                        argv[2] == 'sleep 30'):
                    child['exit_status'] = status
                    child['timed_out'] = timed_out
                    child['signaled'] = timed_out
                return child
            return launch

        for tag, status in (('nonzero', 1), ('permission', 126),
                            ('usage', 2), ('signal-shell', 143)):
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_failure(tag, launch=host_exit_launch(status))
            self.assertEqual(cm.exception.code, 'host_probe_process_failed')
            self.assertTrue(
                (self.root / ('probe-host-' + tag) / 'refusal.txt').is_file())
            self.assertFalse(
                (self.root / ('probe-host-' + tag) / 'result.txt').exists())
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_failure('ambiguous', launch=host_exit_launch(None))
        self.assertEqual(
            cm.exception.code, 'host_probe_exit_status_ambiguous')
        self.assertFalse(
            (self.root / 'probe-host-ambiguous' / 'result.txt').exists())
        signal_res, _signal_exp = run_failure(
            'signal-negative', launch=host_exit_launch(-15))
        self.assertEqual(signal_res['outcome'], 'incomplete')
        self.assertIn(
            'outcome=incomplete',
            (self.root / 'probe-host-signal-negative' / 'result.txt').read_text())
        timeout_base = self.fake_probe_launch([])

        def timeout_launch(argv, attempt_dir, env, timeout):
            child = timeout_base(argv, attempt_dir, env, timeout)
            if not (len(argv) == 3 and argv[1] == '-c' and
                    argv[2] == 'sleep 30'):
                child['timed_out'] = True
                child['signaled'] = True
                child['exit_status'] = -15
            return child

        timeout_res, _timeout_exp = run_failure(
            'host-timeout', launch=timeout_launch)
        self.assertEqual(timeout_res['outcome'], 'incomplete')
        self.assertIn(
            'outcome=incomplete',
            (self.root / 'probe-host-host-timeout' / 'result.txt').read_text())

        def no_perfdata_launch(argv, attempt_dir, env, timeout):
            if len(argv) == 3 and argv[1] == '-c' and argv[2] == 'sleep 30':
                return timeout_base(argv, attempt_dir, env, timeout)
            pathlib.Path(attempt_dir, 'stdout.log').write_text('')
            pathlib.Path(attempt_dir, 'stderr.log').write_text('')
            return {
                'pid': 424242, 'pgid': 424242, 'sid': 424242,
                'start_time': '999', 'exit_status': 0,
                'timed_out': False, 'signaled': False,
                'started_utc': '2026-12-22T14:00:00Z',
                'ended_utc': '2026-12-22T14:00:01Z',
                'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                'stderr_path': os.path.join(attempt_dir, 'stderr.log')}
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_failure('no-perfdata', launch=no_perfdata_launch)
        self.assertEqual(cm.exception.code, 'host_probe_perf_data_missing')
        self.assertFalse(
            (self.root / 'probe-host-no-perfdata' / 'result.txt').exists())
        with mock.patch.object(
                self.pilot, '_run_parser',
                side_effect=self.pilot.PilotError(4, 'parser_timeout')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_failure('parser-fail')
        self.assertEqual(cm.exception.code, 'parser_timeout')
        self.assertFalse(
            (self.root / 'probe-host-parser-fail' / 'result.txt').exists())
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_failure('guard-refusal', guard_refusal=True)
        self.assertEqual(cm.exception.code,
                         self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertFalse((self.root / 'probe-host-guard-refusal').exists())
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_failure('pending-event', event_value='pending-maintainer')
        self.assertEqual(cm.exception.code, 'profile_event_pending_approval')
        check_failed('no-evidence', 'no_samples', mutate=no_samples)

    def test_attribution_validation_probe_and_command_binding(self):
        root = self.new_root('attr-prod')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        event = 'synthetic-event'
        markers_dir = self.root / 'attr-markers'
        markers_file, _samples, _meta = self.write_validation_report_inputs(
            markers_dir, self.sym_build_id)
        markers = pathlib.Path(markers_file).read_text()

        def make_ext():
            ext = FakeExternal(self.root)
            header, _, raw = self.synthetic_perf_outputs(
                event, self.sym_build_id)
            script = (
                '0.001200000: 100 100 prog 000 synthetic-event 0x1 '
                'gb_profile_v2_sentinel_positive /x/seqvex src/x.rs:1 1000\n'
                '        0x2 fit_f64 /x/seqvex src/fit.rs:400\n'
                '0.001600000: 100 100 prog 000 synthetic-event 0x2 '
                'gb_profile_v2_sentinel_negative /x/seqvex src/x.rs:2 1000\n'
                '        0x3 fit_f64 /x/seqvex src/fit.rs:400\n')
            ext.perf_header, ext.perf_script, ext.perf_raw = header, script, raw
            return ext

        ext = make_ext()
        expectations = self.production_expectations(root, ext, event=event)
        exp = self.clone_expectations(expectations, 'attr-bind')
        self.pilot._publish_qualification(
            root, 'host-qualification',
            self.qual_context(root, authority, exp, kind='host-qualification'),
            exp)
        caps = []
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT', str(self.empty_proc)), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=exp), \
                mock.patch.object(self.pilot, '_run_process', side_effect=ext.run), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=self.fake_attr_launch(markers, caps)):
            rc, out = self.capture_stdout(
                self.pilot.command_validate_attribution, root, {})
        self.assertEqual(rc, 0, out)
        self.assertEqual(caps[0], exp['attribution_command_argv'])
        build_meta = self.pilot._load_candidate_build_metadata(
            root, self.ev.load_campaign_authority(root))
        expected_attr = [
            str(self.fake_perf), 'record', '-k', 'CLOCK_MONOTONIC', '-T',
            '-e', event, '-F', '4000', '--strict-freq', '--call-graph',
            'dwarf', '-o', exp['attribution_probe_dir'] + '/validate.perf.data',
            '--', build_meta['exe_sym_path'], 'profile-validate',
            '--rows', '1536', '--profile', 'A']
        self.assertEqual(caps[0], expected_attr)
        qdir = pathlib.Path(root) / 'qualification'
        attr_files = [p for p in qdir.iterdir()
                      if p.name.startswith('attribution-validation-')]
        self.assertTrue(attr_files)
        cmd_b64 = None
        for line in attr_files[-1].read_text().splitlines():
            if line.startswith('command_b64='):
                cmd_b64 = line.split('=', 1)[1]
        self.assertEqual(json.loads(self.ev.decode_b64(cmd_b64).decode('utf-8')),
                         caps[0])
        self.assertTrue(self.pilot._validate_qualification_for_kind(
            root, 'attribution-validation', exp)['ok'])
        changed = dict(exp)
        changed['attribution_command_argv'] = list(
            exp['attribution_command_argv']) + ['--extra']
        with self.assertRaises(self.pilot.PilotError):
            self.pilot._validate_qualification_for_kind(
                root, 'attribution-validation', changed)

        def run_attr_case(tag, *, ext2=None, launch=None, guard_refusal=False,
                          event_value=event, marker_text=None,
                          parser_side_effect=None):
            e = self.clone_expectations(expectations, tag)
            ex = ext2 or make_ext()
            launch_fn = launch or self.fake_attr_launch(
                marker_text if marker_text is not None else markers, [])
            stack = contextlib.ExitStack()
            stack.enter_context(mock.patch.object(
                self.pilot, 'PROFILE_EVENT', event_value))
            if guard_refusal:
                stack.enter_context(mock.patch.object(
                    self.pilot, '_require_process_lifecycle_prerequisites',
                    side_effect=self.pilot.PilotError(
                        3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                        details={'reason': 'platform_unsupported'})))
            stack.enter_context(mock.patch.object(
                self.pilot, '_run_process', side_effect=ex.run))
            stack.enter_context(mock.patch.object(
                self.pilot, '_launch_child', side_effect=launch_fn))
            if parser_side_effect is not None:
                stack.enter_context(mock.patch.object(
                    self.pilot, '_run_parser', side_effect=parser_side_effect))
            with stack:
                return self.pilot._acquire_attribution_validation_context(
                    root, authority, e)

        res = run_attr_case('attr-ok')
        self.assertEqual(res['outcome'], 'success')
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case('attr-guard-refusal', guard_refusal=True)
        self.assertEqual(cm.exception.code,
                         self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertFalse(
            (self.root / 'probe-attr-attr-guard-refusal').exists())
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case('attr-event', event_value='pending-maintainer')
        self.assertEqual(cm.exception.code, 'profile_event_pending_approval')
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case('attr-launch-fail',
                          launch=self.pilot.PilotError(
                              4, 'capture_launch_failed'))
        self.assertEqual(cm.exception.code, 'attribution_probe_launch_failed')
        bad_ext = make_ext()
        bad_ext.perf_script = 'garbage perf script line\n'
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case('attr-normalize-fail', ext2=bad_ext)
        self.assertEqual(cm.exception.code, 'attribution_probe_normalize_failed')
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case(
                'attr-child-fail',
                launch=self.fake_attr_launch(markers, [], exit_status=1))
        self.assertEqual(cm.exception.code, 'attribution_probe_process_failed')
        self.assertFalse(
            (self.root / 'probe-attr-attr-child-fail' / 'result.txt').exists())
        self.assertTrue(
            (self.root / 'probe-attr-attr-child-fail' / 'refusal.txt').is_file())
        for tag, status in (('attr-permission-fail', 126),
                            ('attr-usage-fail', 2),
                            ('attr-shell-signal', 143)):
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_attr_case(
                    tag,
                    launch=self.fake_attr_launch(markers, [],
                                                 exit_status=status))
            self.assertEqual(cm.exception.code,
                             'attribution_probe_process_failed')
            self.assertFalse(
                (self.root / ('probe-attr-' + tag) / 'result.txt').exists())
            self.assertTrue(
                (self.root / ('probe-attr-' + tag) / 'refusal.txt').is_file())
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case(
                'attr-ambiguous-status',
                launch=self.fake_attr_launch(markers, [], exit_status=None))
        self.assertEqual(cm.exception.code,
                         'attribution_probe_exit_status_ambiguous')
        incomplete = run_attr_case(
            'attr-timeout',
            launch=self.fake_attr_launch(markers, [], timed_out=True))
        self.assertEqual(incomplete['outcome'], 'incomplete')
        self.assertIn(
            'outcome=incomplete',
            (self.root / 'probe-attr-attr-timeout' / 'result.txt').read_text())
        signal = run_attr_case(
            'attr-signal',
            launch=self.fake_attr_launch(markers, [], exit_status=-15))
        self.assertEqual(signal['outcome'], 'incomplete')
        self.assertIn(
            'outcome=incomplete',
            (self.root / 'probe-attr-attr-signal' / 'result.txt').read_text())
        v2_ext = make_ext()
        v2_ext.perf_script = (
            '0.001200000: 100 100 prog 000 synthetic-event 0x1 '
            'gb_profile_v2_sentinel_positive /x/seqvex src/x.rs:1 1000\n'
            '        0x2 fit_f64 /x/seqvex src/fit.rs:400\n')
        v2_res = run_attr_case('attr-v2-fail', ext2=v2_ext)
        self.assertEqual(v2_res['outcome'], 'failed')
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_attr_case('attr-parser-exc',
                          launch=self.fake_attr_launch(markers, []),
                          parser_side_effect=self.pilot.PilotError(
                              4, 'parser_launch_failed'))
        self.assertEqual(cm.exception.code, 'parser_launch_failed')

    def test_scientific_observation_and_profile_failure_integrity(self):
        root = self.new_root('profile-fail-export')
        captures = ['seq=01 kind=profile rows=1536 profile=A fits=1']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        expectations = self.qualification_expectations()
        for kind in ('host-qualification', 'attribution-validation'):
            self.pilot._publish_qualification(
                root, kind,
                self.qual_context(root, authority, expectations, kind=kind),
                expectations)
        launch = self.launcher_for({'profile': self.profile_markers('1536', 'A', 1)})
        obs_path = self.root / 'profile-export-obs.json'
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch), \
                mock.patch.object(self.pilot, '_collect_profile_exports',
                                  side_effect=self.pilot.PilotError(
                                      4, 'perf_export_failed')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': str(obs_path)})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_failed_partial_evidence_preserved', out)
        self.assertIn('reason=perf_export_failed', out)
        self.assertIn('observation_required=true', out)
        self.assertFalse(obs_path.exists())
        attempt_dir = pathlib.Path(root) / 'capture-01' / 'attempt-1'
        self.assertTrue((attempt_dir / 'attempt-identity.txt').is_file())
        self.assertFalse((attempt_dir / 'validation.txt').exists())
        self.assertFalse((attempt_dir / 'attempt.manifest').exists())
        inv_files = sorted((pathlib.Path(root) / 'inventories').iterdir())
        inv_digest = inv_files[-1].name[len('partial-inventory-'):-len('.txt')]
        fake_obs = {
            'schema': self.ev.RAW_RESULT_OBSERVATION_SCHEMA,
            'seq_id': '01', 'attempt_id': 'attempt-1',
            'inventory_sha256': inv_digest,
            'determination': 'no_valid_result_established',
            'validator_identity': 'fabricated',
            'observed_utc': '2026-12-22T14:10:00Z'}
        fake_path = self.root / 'profile-fake-obs.json'
        fake_path.write_text(json.dumps(fake_obs))
        before = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_authorization(
                root, authority, '01', 'attempt-1', inv_digest, 'replace',
                'attempt_incomplete', replacement='attempt-2',
                obs_file=str(fake_path))
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertIn('raw_result_observation_unverified', cm.exception.code)
        self.assertEqual(self.snapshot_tree(root), before)
        root2 = self.new_root('profile-invalid-markers')
        authority2 = self.create_campaign(root2, captures=captures, prefix_end=1)
        for kind in ('host-qualification', 'attribution-validation'):
            self.pilot._publish_qualification(
                root2, kind,
                self.qual_context(root2, authority2, expectations, kind=kind),
                expectations)
        bad_markers = 'bad markers\n'
        bad_launch = self.launcher_for({'profile': bad_markers})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_current_qualification_expectations',
                                  return_value=expectations), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=bad_launch), \
                mock.patch.object(self.pilot, '_collect_profile_exports',
                                  side_effect=self.make_profile_collector(
                                      self.sym_build_id)):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_completed', out)
        self.assertIn('validation_status=invalid', out)
        self.assertTrue((pathlib.Path(root2) / 'capture-01' / 'attempt-1' /
                         'attempt.manifest').is_file())
        self.assertFalse((pathlib.Path(root2) / 'inventories').exists())

    def test_qualification_pre_admission_refusals_do_not_mutate(self):
        root = self.new_root('qual-pre-admission')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        before = self.snapshot_tree(root)
        guard_refusal = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', 'synthetic-event'), \
                guard_refusal:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_qualify_host(root, {})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root), before)
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', 'pending-maintainer'):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_qualify_host(root, {})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code, 'profile_event_pending_approval')
        self.assertEqual(self.snapshot_tree(root), before)
        guard_refusal2 = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', 'synthetic-event'), \
                guard_refusal2:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_validate_attribution(root, {})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root), before)
        with mock.patch.object(self.pilot, 'PROFILE_EVENT', 'pending-maintainer'):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_validate_attribution(root, {})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code, 'profile_event_pending_approval')
        self.assertEqual(self.snapshot_tree(root), before)
        self.assertFalse((pathlib.Path(root) / 'qualification').exists())

    def test_failure_diagnostics_safe_rendering_and_dispatch(self):
        self.assertEqual(self.pilot._safe_scalar(10 ** 5000), 'type=int')
        self.assertEqual(self.pilot._safe_scalar(['x']), 'type=list')
        self.assertEqual(self.pilot._safe_message({'k': 1}), "type=dict")
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot._dispatch(['status', '--root', 'relative/path'])
        self.assertEqual(cm.exception.exit_class, 2)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot._dispatch(['status', '--root', '/tmp/x', '--bad-option'])
        self.assertEqual(cm.exception.exit_class, 2)
        root = self.new_root('no-mutation-retired')
        captures = ['seq=01 kind=legacy mode=timing']
        self.create_campaign(root, captures=captures, prefix_end=1)
        before = self.snapshot_tree(root)
        for cmd in ('reconcile', 'retry', 'decide'):
            p = subprocess.run([str(LAUNCHER_PATH), cmd, '--root', root],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
        self.assertEqual(self.snapshot_tree(root), before)
        fail_root = self.new_root('candidate-publish-fault')
        with self.build_patches(), mock.patch.object(
                self.ev, 'publish_new_file',
                side_effect=self.ev.PublicationError(
                    'file_write_or_fsync_failed')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_verify(fail_root, str(self.project_root))
            self.assertEqual(cm.exception.exit_class, 4)
            self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        self.assertFalse(os.path.exists(
            os.path.join(fail_root, 'RELEASE_APPROVED')))
        launch_fail = self.pilot.PilotError(4, 'synthetic_launch_failed')
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child', side_effect=launch_fail):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 4)
        self.assertIn('result=capture_failed_partial_evidence_preserved', out)
        self.assertFalse((pathlib.Path(root) / 'capture-01' / 'attempt-1' /
                          'attempt.manifest').exists())

    def test_real_cargo_bench_artifact_profile_regression(self):
        for label, profile_debug, elf_debug in (
                ('ordinary', 0, False), ('symbolized', 2, True)):
            base = pathlib.Path(self.root) / ('real-cargo-shape-' + label)
            target_dir = base / 'target'
            exe_dir = target_dir / 'release' / 'deps'
            exe_dir.mkdir(parents=True)
            exe = exe_dir / 'gradient_boosting-0123456789abcdef'
            build_synthetic_elf(str(exe), bytes.fromhex('33' * 20), elf_debug)
            os.chmod(exe, 0o755)
            profile = {
                'opt_level': '3',
                'debuginfo': profile_debug,
                'debug_assertions': False,
                'overflow_checks': False,
                'test': True,
            }
            target = {
                'kind': ['bench'],
                'name': 'gradient_boosting',
                'src_path': 'benches/gradient_boosting.rs',
                'test': False,
            }
            artifact = {
                'reason': 'compiler-artifact',
                'target': target,
                'profile': profile,
                'executable': str(exe),
            }
            line = json.dumps(artifact)
            resolved, normalized = self.pilot._parse_cargo_artifact(
                line, str(target_dir), str(profile_debug))
            self.assertEqual(resolved, os.path.realpath(str(exe)))
            self.assertEqual(normalized, {
                'opt_level': '3',
                'debuginfo': profile_debug,
                'debug_assertions': False,
                'overflow_checks': False,
                'test': True,
                'target_test': False,
            })
            old_predicate_accepts = (profile.get('test', False) is False)
            self.assertFalse(old_predicate_accepts)
            bad_cases = [
                ({'profile': {k: v for k, v in profile.items()
                              if k != 'test'}}, 'cargo_profile_missing'),
                ({'target': {k: v for k, v in target.items()
                             if k != 'test'}}, 'cargo_target_missing'),
                ({'profile': dict(profile, test=False)},
                 'cargo_profile_mismatch'),
                ({'target': dict(target, test=True)},
                 'cargo_target_test_mismatch'),
                ({'profile': dict(profile,
                                  debuginfo=str(profile_debug))},
                 'cargo_profile_mismatch'),
                ({'profile': dict(profile, debuginfo=True)},
                 'cargo_profile_mismatch'),
                ({'profile': dict(profile,
                                  debuginfo=profile_debug + 1)},
                 'cargo_profile_mismatch'),
                ({'profile': dict(profile, opt_level=3)},
                 'cargo_profile_mismatch'),
                ({'profile': dict(profile, debug_assertions=True)},
                 'cargo_profile_mismatch'),
                ({'profile': None}, 'cargo_profile_missing'),
            ]
            for change, expected_code in bad_cases:
                mutated = dict(artifact)
                mutated.update(change)
                with self.assertRaises(self.pilot.PilotError) as cm:
                    self.pilot._parse_cargo_artifact(
                        json.dumps(mutated), str(target_dir),
                        str(profile_debug))
                self.assertEqual(cm.exception.code, expected_code)
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._parse_cargo_artifact(
                    line + '\n' + line, str(target_dir),
                    str(profile_debug))
            self.assertEqual(cm.exception.code,
                             'cargo_artifact_selection_failed')
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._parse_cargo_artifact(
                    '{"reason":"compiler-artifact","target":5}',
                    str(target_dir), str(profile_debug))
            self.assertEqual(cm.exception.code,
                             'cargo_artifact_selection_failed')

    def test_incomplete_attempt_examination_recovery_and_exclusion(self):
        root = self.new_root('examine-recovery')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        attempt_dir = pathlib.Path(root) / 'capture-01' / 'attempt-1'
        attempt_dir.mkdir(parents=True)
        obs_path = self.root / 'examine-reserved-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root,
                self.examine_opts('01', 'attempt-1', str(obs_path)))
        self.assertEqual(rc, 0, out)
        self.assertIn('incomplete_attempt_examined', out)
        self.assertIn('determination=no_valid_result_established', out)
        self.assertIn('observation_available=true', out)
        obs = json.loads(obs_path.read_text())
        self.assertEqual(obs['determination'], 'no_valid_result_established')
        self.assertEqual(obs['validator_identity'], self.pilot.VALIDATOR_IDENTITY)
        inv_digest = obs['inventory_sha256']
        self.assertTrue(
            (pathlib.Path(root) / 'inventories' /
             ('partial-inventory-' + inv_digest + '.txt')).is_file())
        self.assertEqual(list(attempt_dir.iterdir()), [])
        self.assertFalse((pathlib.Path(root) / 'authorizations').exists())
        self.assertFalse((pathlib.Path(root) / 'decisions').exists())
        rc, out = self.capture_stdout(
            self.pilot.command_status, root,
            {'observation_file': str(obs_path)})
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', inv_digest, 'replace',
            'attempt_incomplete', replacement='attempt-2',
            obs_file=str(obs_path)), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha, str(obs_path)), 0)
        before = self.snapshot_tree(root)
        guard_refusal = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                guard_refusal, \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': str(obs_path),
                    'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root), before)
        self.assertFalse((pathlib.Path(root) / 'capture-01' /
                          'attempt-2').exists())
        self.assertEqual(list(attempt_dir.iterdir()), [])

        # Supported terminal exclusion workflow through the examined attempt.
        root2 = self.new_root('examine-exclusion')
        authority2 = self.create_campaign(
            root2, captures=captures, prefix_end=1)
        attempt_dir2 = pathlib.Path(root2) / 'capture-01' / 'attempt-1'
        attempt_dir2.mkdir(parents=True)
        obs2_path = self.root / 'examine-exclusion-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2,
                self.examine_opts('01', 'attempt-1', str(obs2_path)))
        self.assertEqual(rc, 0, out)
        obs2 = json.loads(obs2_path.read_text())
        self.assertEqual(self.make_authorization(
            root2, authority2, '01', 'attempt-1', obs2['inventory_sha256'],
            'exclude_only', 'attempt_incomplete', replacement=None,
            obs_file=str(obs2_path)), 0)
        auth_sha2 = self.newest_auth_digest(root2)
        self.assertEqual(self.make_decision(root2, auth_sha2, str(obs2_path)), 0)
        before2 = self.snapshot_tree(root2)
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-1',
                    'observation_file': str(obs2_path),
                    'observation_out': None})
        self.assertEqual(rc, 3, out)
        self.assertIn('refused_exclusion_only_terminal', out)
        self.assertEqual(self.snapshot_tree(root2), before2)

    def test_incomplete_attempt_examination_interrupted_replacement_chain(self):
        root = self.new_root('examine-interrupted')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        bad_output = self.launcher_for({'timing': 'bad\n'})
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=bad_output):
            self.assertEqual(self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})[0], 4)
        manifest_sha = hashlib.sha256(
            (pathlib.Path(root) / 'capture-01' / 'attempt-1' /
             'attempt.manifest').read_bytes()).hexdigest()
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', manifest_sha, 'replace',
            'measurement_invalid', replacement='attempt-2'), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha), 0)
        interrupted_launch = self.launcher_for(
            {'timing': ''}, exit_status=143, timed_out=True)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=interrupted_launch):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 4, out)
        self.assertIn('capture_interrupted_indeterminate', out)
        self.assertFalse(
            (pathlib.Path(root) / 'capture-01' / 'attempt-2' /
             'validation.txt').exists())
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not relaunch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 3, out)
        self.assertIn('interrupted_replacement_requires_new_decision', out)
        obs_path = self.root / 'examine-interrupted-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root,
                self.examine_opts('01', 'attempt-2', str(obs_path)))
        self.assertEqual(rc, 0, out)
        self.assertIn('determination=no_valid_result_established', out)
        obs = json.loads(obs_path.read_text())
        self.assertEqual(obs['validator_identity'], self.pilot.VALIDATOR_IDENTITY)
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-2', obs['inventory_sha256'],
            'replace', 'attempt_incomplete', replacement='attempt-3',
            obs_file=str(obs_path)), 0)
        auth_sha2 = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha2, str(obs_path)), 0)
        before = self.snapshot_tree(root)
        guard_refusal = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                guard_refusal, \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-3',
                    'observation_file': str(obs_path), 'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root), before)
        self.assertFalse(
            (pathlib.Path(root) / 'capture-01' / 'attempt-3').exists())

    def test_validator_identity_binding_controls(self):
        root = self.new_root('identity-binding')
        captures = ['seq=01 kind=legacy mode=timing',
                    'seq=02 kind=profile rows=1536 profile=A fits=1']
        authority = self.create_campaign(root, captures=captures, prefix_end=2)
        for seq_id in ('01', '02'):
            (pathlib.Path(root) / f'capture-{seq_id}' / 'attempt-1').mkdir(
                parents=True)
        obs_paths = {}
        for seq_id in ('01', '02'):
            path = self.root / f'identity-obs-{seq_id}.json'
            with self.synthetic_locks(), \
                    self.synthetic_quiescence(), \
                    mock.patch.object(self.pilot, '_launch_child',
                                      side_effect=AssertionError('must not launch')):
                rc, out = self.capture_stdout(
                    self.pilot.command_release, root,
                    self.examine_opts(seq_id, 'attempt-1', str(path)))
            self.assertEqual(rc, 0, out)
            obs_paths[seq_id] = path
        obs_legacy = json.loads(obs_paths['01'].read_text())
        obs_profile = json.loads(obs_paths['02'].read_text())
        self.assertEqual(obs_legacy['validator_identity'],
                         self.pilot.VALIDATOR_IDENTITY)
        self.assertEqual(obs_profile['validator_identity'],
                         self.pilot.VALIDATOR_IDENTITY + ':profile_parser')
        rc, out = self.capture_stdout(
            self.pilot.command_status, root,
            {'observation_file': str(obs_paths['01'])})
        self.assertEqual(rc, 0, out)

        def variant(name, base, **changes):
            obj = dict(base)
            obj.update(changes)
            path = self.root / name
            path.write_text(json.dumps(obj))
            return str(path)

        before = self.snapshot_tree(root)
        wrong = variant('wrong-identity.json', obs_legacy,
                        validator_identity='arbitrary-validator')
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_status(root, {'observation_file': wrong})
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertIn('raw_result_observation_unverified', cm.exception.code)
        self.assertEqual(cm.exception.details.get('cause'),
                         'validator_identity_mismatch')
        self.assertEqual(self.snapshot_tree(root), before)
        wrong_kind_legacy = variant(
            'wrong-kind-legacy.json', obs_legacy,
            validator_identity=self.pilot.VALIDATOR_IDENTITY +
            ':profile_parser')
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_status(
                root, {'observation_file': wrong_kind_legacy})
        self.assertEqual(cm.exception.details.get('cause'),
                         'validator_identity_mismatch')
        wrong_kind_profile = variant(
            'wrong-kind-profile.json', obs_profile,
            validator_identity=self.pilot.VALIDATOR_IDENTITY)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_status(
                root, {'observation_file': wrong_kind_profile})
        self.assertEqual(cm.exception.details.get('cause'),
                         'validator_identity_mismatch')
        for idx, identity in enumerate(('', None, 'bad\nidentity', 7)):
            bad = variant('bad-identity-' + str(idx) + '.json', obs_legacy,
                          validator_identity=identity)
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_status(root, {'observation_file': bad})
            self.assertIn(cm.exception.exit_class, (3, 4))
            self.assertNotIn('validator_identity_mismatch',
                             str(cm.exception.details))
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1',
            obs_legacy['inventory_sha256'], 'replace', 'attempt_incomplete',
            replacement='attempt-2',
            obs_file=str(obs_paths['01'])), 0)

        root2 = self.new_root('identity-changed')
        authority2 = self.create_campaign(
            root2, captures=['seq=01 kind=legacy mode=timing'],
            prefix_end=1)
        (pathlib.Path(root2) / 'capture-01' / 'attempt-1').mkdir(parents=True)
        obs2_path = self.root / 'identity-changed-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2,
                self.examine_opts('01', 'attempt-1', str(obs2_path)))
        self.assertEqual(rc, 0, out)
        self.ev.write_attempt_artifact(
            str(pathlib.Path(root2) / 'capture-01' / 'attempt-1'),
            'stdout.log', b'changed evidence\n')
        before2 = self.snapshot_tree(root2)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_status(
                root2, {'observation_file': str(obs2_path)})
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertIn('raw_result_observation_unverified', cm.exception.code)
        self.assertTrue(
            (cm.exception.details or {}).get('cause', '').startswith(
                'inventory_unverified'))
        self.assertEqual(self.snapshot_tree(root2), before2)

    def test_incomplete_attempt_examination_visible_and_indeterminate_controls(self):
        root = self.new_root('examine-visible')
        captures = ['seq=01 kind=legacy mode=timing']
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        attempt_dir = self.seed_incomplete_attempt(root, authority, '01',
                                                   artifacts={
            'command.txt': '["synthetic-bench"]\n',
            'start.txt': 'start_utc=2026-12-23T10:00:00Z\n',
            'child.txt': 'pid=1\npgid=1\nsid=1\nstart_time=1\n',
            'end.txt': 'end_utc=2026-12-23T10:00:01Z\n',
            'exit-status.txt': '0\n',
            'stdout.log': self.legacy_timing_output({'mode': 'timing'}),
            'stderr.log': '',
        })
        obs_visible = self.root / 'visible-exam-obs.json'
        before_visible_attempt = self.snapshot_tree(attempt_dir)
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root,
                self.examine_opts('01', 'attempt-1', str(obs_visible)))
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.snapshot_tree(attempt_dir),
                         before_visible_attempt)
        self.assertIn('determination=valid_visible_result', out)
        obs = json.loads(obs_visible.read_text())
        self.assertEqual(obs['determination'], 'valid_visible_result')
        before = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_authorization(
                root, authority, '01', 'attempt-1',
                obs['inventory_sha256'], 'replace', 'attempt_incomplete',
                replacement='attempt-2', obs_file=str(obs_visible))
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertEqual(cm.exception.code,
                         'incomplete_publication_with_valid_result')
        self.assertEqual(self.snapshot_tree(root), before)
        self.ev.write_attempt_artifact(attempt_dir, 'extra.log', b'changed\n')
        before_changed = self.snapshot_tree(root)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.pilot.command_status(
                root, {'observation_file': str(obs_visible)})
        self.assertTrue(
            (cm.exception.details or {}).get('cause', '').startswith(
                'inventory_unverified'))
        self.assertEqual(self.snapshot_tree(root), before_changed)

        # Inaccessible/symlinked evidence remains indeterminate.
        root2 = self.new_root('examine-inaccessible')
        authority2 = self.create_campaign(
            root2, captures=captures, prefix_end=1)
        attempt_dir2 = pathlib.Path(
            self.seed_incomplete_attempt(root2, authority2, '01'))
        os.symlink('/x/outside-examine-target',
                   str(attempt_dir2 / 'stdout.log'))
        obs_inaccessible = self.root / 'inaccessible-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root2,
                self.examine_opts('01', 'attempt-1',
                                  str(obs_inaccessible)))
        self.assertEqual(rc, 4, out)
        self.assertIn('determination=indeterminate', out)
        self.assertIn('observation_available=false', out)
        self.assertFalse(obs_inaccessible.exists())
        self.assertTrue(os.path.islink(str(attempt_dir2 / 'stdout.log')))

        # Unknown quiescence refuses before any inventory publication.
        root3 = self.new_root('examine-quiescence')
        authority3 = self.create_campaign(
            root3, captures=captures, prefix_end=1)
        (pathlib.Path(root3) / 'capture-01' / 'attempt-1').mkdir(parents=True)
        before3 = self.snapshot_tree(root3)
        with self.synthetic_locks(), \
                mock.patch.object(
                    self.pilot, '_observe_host_processes',
                    return_value={'relevant': [{'pid': 1}], 'scanned': 1,
                                  'indeterminate': False}), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(
                    root3, self.examine_opts('01', 'attempt-1'))
        self.assertEqual(cm.exception.code, 'host_not_quiescent')
        self.assertEqual(self.snapshot_tree(root3), before3)
        self.assertFalse((pathlib.Path(root3) / 'inventories').exists())

        # Profile missing scientific evidence and validator failure controls.
        profile_captures = ['seq=01 kind=profile rows=1536 profile=A fits=1']
        root4 = self.new_root('examine-profile')
        authority4 = self.create_campaign(
            root4, captures=profile_captures, prefix_end=1)
        inputs = self.root / 'profile-examine-inputs'
        markers_file, samples_file, meta_file = \
            self.write_validation_report_inputs(inputs, self.sym_build_id)
        marker_text = pathlib.Path(markers_file).read_text()
        meta_text = pathlib.Path(meta_file).read_text()
        base_artifacts = {
            'command.txt': '["synthetic-bench"]\n',
            'start.txt': 'start_utc=2026-12-23T10:00:00Z\n',
            'child.txt': 'pid=1\npgid=1\nsid=1\nstart_time=1\n',
            'end.txt': 'end_utc=2026-12-23T10:00:01Z\n',
            'exit-status.txt': '0\n',
            'stdout.log': marker_text,
            'stderr.log': '',
            'perf.data': b'PERFDATA',
            'perf.version': 'perf version synthetic 1.0\n',
            'perf.max_sample_rate': '4000\n',
            'perf.header': self.profile_header(self.sym_build_id),
            'perf.script': self.profile_script(),
            'perf.raw': self.profile_raw_loss(False),
        }
        self.seed_incomplete_attempt(
            root4, authority4, '01', artifacts=base_artifacts)
        obs_missing = self.root / 'profile-missing-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root4,
                self.examine_opts('01', 'attempt-1', str(obs_missing)))
        self.assertEqual(rc, 4, out)
        self.assertIn('determination=indeterminate', out)
        self.assertIn('profile_validation_evidence_missing', out)
        self.assertFalse(obs_missing.exists())
        inv_digest = None
        for line in out.splitlines():
            if line.startswith('inventory_sha256='):
                inv_digest = line.split('=', 1)[1]
        self.assertIsNotNone(inv_digest)
        fake_obs = self.root / 'profile-missing-fake.json'
        fake_obs.write_text(json.dumps({
            'schema': self.ev.RAW_RESULT_OBSERVATION_SCHEMA,
            'seq_id': '01', 'attempt_id': 'attempt-1',
            'inventory_sha256': inv_digest,
            'determination': 'no_valid_result_established',
            'validator_identity':
                self.pilot.VALIDATOR_IDENTITY + ':profile_parser',
            'observed_utc': '2026-12-23T10:05:00Z'}))
        before4 = self.snapshot_tree(root4)
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_authorization(
                root4, authority4, '01', 'attempt-1', inv_digest, 'replace',
                'attempt_incomplete', replacement='attempt-2',
                obs_file=str(fake_obs))
        self.assertEqual(cm.exception.exit_class, 3)
        self.assertIn('raw_result_observation_unverified', cm.exception.code)
        self.assertIn('determination_indeterminate',
                      cm.exception.details.get('cause', ''))
        self.assertEqual(self.snapshot_tree(root4), before4)

        root5 = self.new_root('examine-profile-validator')
        authority5 = self.create_campaign(
            root5, captures=profile_captures, prefix_end=1)
        complete_artifacts = dict(base_artifacts)
        complete_artifacts.update({
            'metadata.txt': meta_text,
            'samples.txt': pathlib.Path(samples_file).read_text(),
        })
        self.seed_incomplete_attempt(
            root5, authority5, '01', artifacts=complete_artifacts)
        obs_validator = self.root / 'profile-validator-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')), \
                mock.patch.object(
                    self.pilot, '_run_parser',
                    side_effect=self.pilot.PilotError(4, 'parser_timeout')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root5,
                self.examine_opts('01', 'attempt-1', str(obs_validator)))
        self.assertEqual(rc, 4, out)
        self.assertIn('determination=indeterminate', out)
        self.assertIn('profile_validator_unavailable', out)
        self.assertFalse(obs_validator.exists())

        root6 = self.new_root('examine-profile-visible')
        authority6 = self.create_campaign(
            root6, captures=profile_captures, prefix_end=1)
        self.seed_incomplete_attempt(
            root6, authority6, '01', artifacts=complete_artifacts)
        obs_profile_visible = self.root / 'profile-visible-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root6,
                self.examine_opts('01', 'attempt-1',
                                  str(obs_profile_visible)))
        self.assertEqual(rc, 0, out)
        self.assertIn('determination=valid_visible_result', out)
        obs_p = json.loads(obs_profile_visible.read_text())
        self.assertEqual(obs_p['validator_identity'],
                         self.pilot.VALIDATOR_IDENTITY + ':profile_parser')
        with self.assertRaises(self.pilot.PilotError) as cm:
            self.make_authorization(
                root6, authority6, '01', 'attempt-1',
                obs_p['inventory_sha256'], 'replace', 'attempt_incomplete',
                replacement='attempt-2', obs_file=str(obs_profile_visible))
        self.assertEqual(cm.exception.exit_class, 3)

    def test_production_spawn_timeout_signal_and_reap_boundaries(self):
        class FakeProc:
            def __init__(self, pid, script):
                self.pid = pid
                self._script = list(script)
                self.returncode = None
                self.wait_calls = []

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                item = self._script.pop(0)
                if isinstance(item, BaseException):
                    raise item
                self.returncode = item
                return item

        attempt = pathlib.Path(self.root) / 'spawn-success-attempt'
        attempt.mkdir()
        proc = FakeProc(5001, [0])
        popen_calls = []

        def fake_popen(argv, **kwargs):
            popen_calls.append((list(argv), kwargs))
            return proc

        with mock.patch.object(self.pilot.subprocess, 'Popen',
                               side_effect=fake_popen), \
                mock.patch.object(self.pilot, '_proc_start_time',
                                  return_value='123'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(5001, 5001)), \
                mock.patch.object(
                    self.pilot, '_verify_child_group_termination',
                    side_effect=AssertionError(
                        'normal success must not scan group')):
            child = self.pilot._spawn_child_process(
                ['synthetic-binary', 'fit'], str(attempt),
                {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}, 7)
        self.assertEqual(child['exit_status'], 0)
        self.assertFalse(child['timed_out'])
        self.assertFalse(child['signaled'])
        self.assertEqual(proc.wait_calls, [7])
        self.assertEqual(popen_calls[0][0], ['synthetic-binary', 'fit'])
        kwargs = popen_calls[0][1]
        self.assertTrue(kwargs['start_new_session'])
        self.assertTrue(kwargs['close_fds'])
        self.assertEqual(kwargs['pass_fds'], ())
        self.assertFalse(kwargs['shell'])
        self.assertEqual(kwargs['env'], {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'})
        self.assertTrue((attempt / 'stdout.log').is_file())
        self.assertTrue((attempt / 'stderr.log').is_file())

        def timeout_run(pid, script, tag, *, killp=None,
                        wait_patch_returncode=True):
            attempt_dir = pathlib.Path(self.root) / ('spawn-' + tag)
            attempt_dir.mkdir()
            proc_obj = FakeProc(pid, script)
            signals = []

            def fake_killpg(pgid, sig):
                signals.append((pgid, sig))
                if killp is not None:
                    killp(pgid, sig)
            with mock.patch.object(self.pilot.subprocess, 'Popen',
                                   return_value=proc_obj), \
                    mock.patch.object(self.pilot, '_proc_start_time',
                                      return_value='555'), \
                    mock.patch.object(self.pilot, '_proc_group_ids',
                                      return_value=(pid, pid)), \
                    mock.patch.object(self.pilot.os, 'killpg',
                                      side_effect=fake_killpg), \
                    mock.patch.object(
                        self.pilot, '_verify_child_group_termination',
                        return_value={'state': 'terminated',
                                      'reused_numeric_pid': False}) as verify:
                result = self.pilot._spawn_child_process(
                    ['synthetic-binary'], str(attempt_dir),
                    {'PATH': '/usr/bin:/bin'}, 1)
            verify.assert_called_once_with({
                'pid': pid, 'start_time': '555', 'pgid': pid, 'sid': pid})
            self.assertEqual(result['group_termination'], {
                'state': 'terminated', 'reused_numeric_pid': False})
            return result, proc_obj, signals, attempt_dir

        result, proc_obj, signals, attempt_dir = timeout_run(
            5002, [subprocess.TimeoutExpired(['x'], 1), -15], 'term')
        self.assertTrue(result['timed_out'])
        self.assertTrue(result['signaled'])
        self.assertEqual(result['exit_status'], -15)
        self.assertEqual(proc_obj.wait_calls, [1, 10])
        self.assertEqual(signals, [(5002, signal.SIGTERM)])
        self.assertTrue((attempt_dir / 'stdout.log').is_file())

        result, proc_obj, signals, _ = timeout_run(
            5003, [subprocess.TimeoutExpired(['x'], 1),
                   subprocess.TimeoutExpired(['x'], 10), -9], 'kill')
        self.assertTrue(result['timed_out'])
        self.assertEqual(result['exit_status'], -9)
        self.assertEqual(proc_obj.wait_calls, [1, 10, 10])
        self.assertEqual(signals, [(5003, signal.SIGTERM),
                                   (5003, signal.SIGKILL)])

        attempt_dir = pathlib.Path(self.root) / 'spawn-term-fail'
        attempt_dir.mkdir()
        proc_obj = FakeProc(5004, [subprocess.TimeoutExpired(['x'], 1)])
        with mock.patch.object(self.pilot.subprocess, 'Popen',
                               return_value=proc_obj), \
                mock.patch.object(self.pilot, '_proc_start_time',
                                  return_value='555'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(5004, 5004)), \
                mock.patch.object(self.pilot.os, 'killpg',
                                  side_effect=OSError('denied')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._spawn_child_process(
                    ['synthetic-binary'], str(attempt_dir),
                    {'PATH': '/usr/bin:/bin'}, 1)
        self.assertEqual(cm.exception.code, 'child_signal_failed')
        self.assertEqual(proc_obj.wait_calls, [1])
        self.assertTrue((attempt_dir / 'stdout.log').is_file())

        attempt_dir = pathlib.Path(self.root) / 'spawn-reap-fail'
        attempt_dir.mkdir()
        proc_obj = FakeProc(
            5005, [subprocess.TimeoutExpired(['x'], 1),
                   subprocess.TimeoutExpired(['x'], 10),
                   OSError('wait failed')])
        with mock.patch.object(self.pilot.subprocess, 'Popen',
                               return_value=proc_obj), \
                mock.patch.object(self.pilot, '_proc_start_time',
                                  return_value='555'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(5005, 5005)), \
                mock.patch.object(self.pilot.os, 'killpg'):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._spawn_child_process(
                    ['synthetic-binary'], str(attempt_dir),
                    {'PATH': '/usr/bin:/bin'}, 1)
        self.assertEqual(cm.exception.code, 'child_reap_failed')
        self.assertEqual(cm.exception.details.get('cause'), 'wait_failed')
        self.assertEqual(cm.exception.details.get('pid'), 5005)
        self.assertEqual(proc_obj.wait_calls, [1, 10, 10])
        self.assertTrue((attempt_dir / 'stdout.log').is_file())

        attempt_dir = pathlib.Path(self.root) / 'spawn-reap-timeout'
        attempt_dir.mkdir()
        proc_obj = FakeProc(
            5006, [subprocess.TimeoutExpired(['x'], 1),
                   subprocess.TimeoutExpired(['x'], 10),
                   subprocess.TimeoutExpired(['x'], 10)])
        signals = []
        with mock.patch.object(self.pilot.subprocess, 'Popen',
                               return_value=proc_obj), \
                mock.patch.object(self.pilot, '_proc_start_time',
                                  return_value='555'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(5006, 5006)), \
                mock.patch.object(
                    self.pilot.os, 'killpg',
                    side_effect=lambda pg, sig: signals.append((pg, sig))), \
                mock.patch.object(
                    self.pilot, '_verify_child_group_termination',
                    side_effect=AssertionError(
                        'failed final reap must not verify or signal again')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._spawn_child_process(
                    ['synthetic-binary'], str(attempt_dir),
                    {'PATH': '/usr/bin:/bin'}, 1)
        self.assertEqual(cm.exception.code, 'child_reap_failed')
        self.assertEqual(cm.exception.details.get('cause'), 'reap_timeout')
        self.assertEqual(cm.exception.details.get('pid'), 5006)
        self.assertEqual(proc_obj.wait_calls, [1, 10, 10])
        self.assertEqual(signals, [(5006, signal.SIGTERM),
                                   (5006, signal.SIGKILL)])
        self.assertTrue((attempt_dir / 'stdout.log').is_file())

        proc_obj = types.SimpleNamespace(pid=6000, returncode=None)
        with mock.patch.object(self.pilot, '_proc_start_time',
                               side_effect=['100', '200']), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(6000, 6000)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc_obj, signal.SIGTERM)
        self.assertEqual(cm.exception.code, 'child_identity_changed_no_signal')
        killpg.assert_not_called()
        with mock.patch.object(self.pilot, '_proc_start_time',
                               return_value='100'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(9999, 6000)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc_obj, signal.SIGTERM)
        self.assertEqual(
            cm.exception.code, 'child_group_identity_indeterminate_no_signal')
        killpg.assert_not_called()
        with mock.patch.object(self.pilot, '_proc_start_time',
                               side_effect=OSError('missing')), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(6000, 6000)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc_obj, signal.SIGTERM)
        self.assertEqual(
            cm.exception.code, 'child_identity_indeterminate_no_signal')
        killpg.assert_not_called()
        with mock.patch.object(self.pilot, '_proc_start_time',
                               side_effect=['100', OSError('changed')]), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(6000, 6000)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc_obj, signal.SIGTERM)
        self.assertEqual(
            cm.exception.code, 'child_identity_indeterminate_no_signal')
        killpg.assert_not_called()
        with mock.patch.object(self.pilot, '_proc_start_time',
                               return_value='100'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(6000, 6000)), \
                mock.patch.object(self.pilot.os, 'killpg',
                                  side_effect=ProcessLookupError):
            self.pilot._signal_verified_child_group(proc_obj, signal.SIGTERM)
        reaped = types.SimpleNamespace(pid=6001, returncode=-15)
        with mock.patch.object(self.pilot, '_proc_start_time',
                               side_effect=AssertionError('must not read')):
            self.pilot._signal_verified_child_group(reaped, signal.SIGTERM)

        # Real production spawn path through release, then examination recovery.
        root = self.new_root('spawn-release-interrupted')
        authority = self.create_campaign(
            root, captures=['seq=01 kind=legacy mode=timing'], prefix_end=1)
        proc_obj = FakeProc(
            7001, [subprocess.TimeoutExpired(['x'], 1), -15])
        signals = []

        def release_popen(argv, **kwargs):
            os.write(kwargs['stdout'], b'partial output\n')
            return proc_obj
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  side_effect=release_popen), \
                mock.patch.object(self.pilot, '_proc_start_time',
                                  return_value='777'), \
                mock.patch.object(self.pilot, '_proc_group_ids',
                                  return_value=(7001, 7001)), \
                mock.patch.object(
                    self.pilot.os, 'killpg',
                    side_effect=lambda pg, sig: signals.append((pg, sig))):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None, 'observation_out': None})
        self.assertEqual(rc, 4, out)
        self.assertIn('capture_interrupted_indeterminate', out)
        self.assertEqual(signals, [(7001, signal.SIGTERM)])
        attempt_dir = pathlib.Path(root) / 'capture-01' / 'attempt-1'
        self.assertIn('partial output',
                      (attempt_dir / 'stdout.log').read_text())
        self.assertFalse((attempt_dir / 'validation.txt').exists())
        self.assertFalse((attempt_dir / 'attempt.manifest').exists())
        self.assertTrue((attempt_dir / 'attempt-identity.txt').is_file())
        obs_path = self.root / 'spawn-interrupted-obs.json'
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, root,
                self.examine_opts('01', 'attempt-1', str(obs_path)))
        self.assertEqual(rc, 0, out)
        self.assertIn('determination=no_valid_result_established', out)
        obs = json.loads(obs_path.read_text())
        self.assertEqual(obs['validator_identity'], self.pilot.VALIDATOR_IDENTITY)
        self.assertEqual(self.make_authorization(
            root, authority, '01', 'attempt-1', obs['inventory_sha256'],
            'replace', 'attempt_incomplete', replacement='attempt-2',
            obs_file=str(obs_path)), 0)
        auth_sha = self.newest_auth_digest(root)
        self.assertEqual(self.make_decision(root, auth_sha, str(obs_path)), 0)
        before = self.snapshot_tree(root)
        guard_refusal = mock.patch.object(
            self.pilot, '_require_process_lifecycle_prerequisites',
            side_effect=self.pilot.PilotError(
                3, self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED,
                details={'reason': 'platform_unsupported'}))
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                guard_refusal, \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(root, {
                    'plan_only': False, 'seq': '01', 'attempt': 'attempt-2',
                    'observation_file': str(obs_path),
                    'observation_out': None})
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code,
                             self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED)
        self.assertEqual(self.snapshot_tree(root), before)

    def test_qualification_command_receipt_and_outcome_controls(self):
        event = 'synthetic-event'
        captures = ['seq=01 kind=legacy mode=timing']

        def host_refuse_launch(argv, attempt_dir, env, timeout):
            if len(argv) == 3 and argv[1] == '-c' and argv[2] == 'sleep 30':
                return {
                    'pid': 2147480000, 'pgid': 2147480000,
                    'sid': 2147480000, 'start_time': '999',
                    'exit_status': -15, 'timed_out': True,
                    'signaled': True,
                    'identity_verified': True, 'identity_error': None,
                    'signal_attempted': True, 'signal_verified': True,
                    'signal_outcome': 'term_verified',
                    'group_termination': {
                        'state': 'terminated', 'reused_numeric_pid': False},
                    'started_utc': '2026-12-23T10:00:00Z',
                    'ended_utc': '2026-12-23T10:00:01Z',
                    'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                    'stderr_path': os.path.join(attempt_dir, 'stderr.log')}
            pathlib.Path(attempt_dir, 'stdout.log').write_text('')
            pathlib.Path(attempt_dir, 'stderr.log').write_text('')
            return {
                'pid': 424242, 'pgid': 424242, 'sid': 424242,
                'start_time': '999', 'exit_status': 1,
                'timed_out': False, 'signaled': False,
                'started_utc': '2026-12-23T10:00:00Z',
                'ended_utc': '2026-12-23T10:00:01Z',
                'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                'stderr_path': os.path.join(attempt_dir, 'stderr.log')}

        root = self.new_root('qual-receipt-host-refuse')
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        ext = FakeExternal(self.root)
        ext.perf_header, ext.perf_script, ext.perf_raw = \
            self.synthetic_perf_outputs(event, self.fake_sh_build_id)
        exp = self.clone_expectations(
            self.production_expectations(root, ext, event=event),
            'host-refuse')
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.host_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=host_refuse_launch):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_qualify_host(root, {})
        self.assertEqual(cm.exception.code, 'host_probe_process_failed')
        self.assertFalse((pathlib.Path(root) / 'qualification').exists())
        self.assertTrue(
            (pathlib.Path(exp['host_probe_dir']) / 'refusal.txt').is_file())
        self.assertFalse(
            (pathlib.Path(exp['host_probe_dir']) / 'result.txt').exists())

        root2 = self.new_root('qual-receipt-host-timeout')
        authority2 = self.create_campaign(
            root2, captures=captures, prefix_end=1)
        ext2 = FakeExternal(self.root)
        ext2.perf_header, ext2.perf_script, ext2.perf_raw = \
            self.synthetic_perf_outputs(event, self.fake_sh_build_id)
        exp2 = self.clone_expectations(
            self.production_expectations(root2, ext2, event=event),
            'host-timeout-command')

        def host_timeout_launch(argv, attempt_dir, env, timeout):
            child = host_refuse_launch(argv, attempt_dir, env, timeout)
            if not (len(argv) == 3 and argv[1] == '-c' and
                    argv[2] == 'sleep 30'):
                child['timed_out'] = True
                child['signaled'] = True
                child['exit_status'] = -15
            return child
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.host_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp2), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext2.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=host_timeout_launch):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_qualify_host(root2, {})
        self.assertEqual(cm.exception.code, 'qualification_failed')
        host_receipts = [
            p for p in (pathlib.Path(root2) / 'qualification').iterdir()
            if p.name.startswith('host-qualification-')]
        self.assertEqual(len(host_receipts), 1)
        self.assertIn('outcome=incomplete',
                      host_receipts[0].read_text())
        with self.assertRaises(self.pilot.PilotError):
            self.pilot._validate_qualification_for_kind(
                root2, 'host-qualification', exp2)

        root3 = self.new_root('qual-receipt-attr-refuse')
        authority3 = self.create_campaign(
            root3, captures=captures, prefix_end=1)
        ext3 = FakeExternal(self.root)
        header, script, raw = self.synthetic_perf_outputs(
            event, self.sym_build_id)
        script = (
            '0.001200000: 100 100 prog 000 synthetic-event 0x1 '
            'gb_profile_v2_sentinel_positive /x/seqvex src/x.rs:1 1000\n'
            '        0x2 fit_f64 /x/seqvex src/fit.rs:400\n'
            '0.001600000: 100 100 prog 000 synthetic-event 0x2 '
            'gb_profile_v2_sentinel_negative /x/seqvex src/x.rs:2 1000\n'
            '        0x3 fit_f64 /x/seqvex src/fit.rs:400\n')
        ext3.perf_header, ext3.perf_script, ext3.perf_raw = header, script, raw
        exp3 = self.clone_expectations(
            self.production_expectations(root3, ext3, event=event),
            'attr-refuse')
        self.pilot._publish_qualification(
            root3, 'host-qualification',
            self.qual_context(root3, authority3, exp3,
                              kind='host-qualification'), exp3)

        def attr_refuse_launch(argv, attempt_dir, env, timeout):
            pathlib.Path(attempt_dir, 'stdout.log').write_text('')
            pathlib.Path(attempt_dir, 'stderr.log').write_text('')
            return {
                'pid': 424242, 'pgid': 424242, 'sid': 424242,
                'start_time': '999', 'exit_status': 1,
                'timed_out': False, 'signaled': False,
                'started_utc': '2026-12-23T10:00:00Z',
                'ended_utc': '2026-12-23T10:00:01Z',
                'stdout_path': os.path.join(attempt_dir, 'stdout.log'),
                'stderr_path': os.path.join(attempt_dir, 'stderr.log')}
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.empty_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp3), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext3.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=attr_refuse_launch):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_validate_attribution(root3, {})
        self.assertEqual(cm.exception.code, 'attribution_probe_process_failed')
        attr_receipts = [
            p for p in (pathlib.Path(root3) / 'qualification').iterdir()
            if p.name.startswith('attribution-validation-')]
        self.assertFalse(attr_receipts)
        self.assertFalse(
            (pathlib.Path(exp3['attribution_probe_dir']) /
             'result.txt').exists())

        def attr_signal_launch(argv, attempt_dir, env, timeout):
            child = attr_refuse_launch(argv, attempt_dir, env, timeout)
            child['exit_status'] = -15
            return child
        exp3b = self.clone_expectations(
            self.production_expectations(root3, ext3, event=event),
            'attr-signal-command')
        self.pilot._publish_qualification(
            root3, 'host-qualification',
            self.qual_context(root3, authority3, exp3b,
                              kind='host-qualification'), exp3b)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.empty_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp3b), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext3.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=attr_signal_launch):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_validate_attribution(root3, {})
        self.assertEqual(cm.exception.code, 'attribution_validation_failed')
        attr_receipts = [
            p for p in (pathlib.Path(root3) / 'qualification').iterdir()
            if p.name.startswith('attribution-validation-')]
        self.assertEqual(len(attr_receipts), 1)
        self.assertIn('outcome=incomplete', attr_receipts[0].read_text())

    def test_qualification_refusal_rotation_retry_and_guards(self):
        event = 'synthetic-event'
        captures = ['seq=01 kind=legacy mode=timing']
        root = self.new_root('rot3-direct')
        authority = self.create_campaign(root, captures=captures, prefix_end=1)

        def counted(fn):
            calls = []

            def launch(argv, attempt_dir, env, timeout):
                calls.append(list(argv))
                return fn(argv, attempt_dir, env, timeout)
            return launch, calls

        def host_launch(status=0, timed_out=False):
            base = self.fake_probe_launch([])

            def launch(argv, attempt_dir, env, timeout):
                child = base(argv, attempt_dir, env, timeout)
                if not (len(argv) == 3 and argv[1] == '-c' and
                        argv[2] == 'sleep 30'):
                    child['exit_status'] = status
                    child['timed_out'] = timed_out
                    child['signaled'] = timed_out
                return child
            return launch

        def attr_launch(markers, status=0, timed_out=False):
            return self.fake_attr_launch(markers, [], exit_status=status,
                                         timed_out=timed_out)

        def raise_launch(code):
            def launch(argv, attempt_dir, env, timeout):
                raise self.pilot.PilotError(4, code)
            return launch

        def fixture(kind, tag, *, ext=None, markers=None):
            if kind == 'host':
                exp, dext = self.host_expectations_for(root, tag, event)
                return exp, (ext or dext), None
            exp, dext, dmarkers = self.attr_expectations_for(root, tag, event)
            return exp, (ext or dext), (markers or dmarkers)

        def run_ctx(kind, exp, launch, ext):
            if kind == 'host':
                return self.run_host_probe_direct(
                    root, authority, exp, launch, ext, event=event)
            return self.run_attr_probe_direct(
                root, authority, exp, launch, ext, event=event)

        def probe_dir_of(kind, exp):
            return pathlib.Path(
                exp['host_probe_dir' if kind == 'host'
                    else 'attribution_probe_dir'])

        def expected_command(kind, exp):
            return exp['host_command_argv' if kind == 'host'
                       else 'attribution_command_argv']

        def refusal_marker(kind, reason='process_failed'):
            prefix = 'host_probe' if kind == 'host' else 'attribution_probe'
            return ('schema=gb-scaling-pilot-probe-refusal-v1\n'
                    f'kind={kind}\nreason={prefix}_{reason}\n')

        for kind in ('host', 'attribution'):
            prefix = 'host_probe' if kind == 'host' else 'attribution_probe'
            # Refusal -> second refusal -> success with preservation.
            exp, ext, markers = fixture(kind, 'rot3-seq-' + kind)
            pdir = probe_dir_of(kind, exp)
            fail1 = (host_launch(status=1) if kind == 'host'
                     else attr_launch(markers, status=1))
            launch1, calls1 = counted(fail1)
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_ctx(kind, exp, launch1, ext)
            self.assertEqual(cm.exception.code, prefix + '_process_failed')
            self.assertEqual(len(calls1), 1)
            self.assertFalse((pdir / 'result.txt').exists())
            self.assertIn('schema=gb-scaling-pilot-probe-refusal-v1',
                          (pdir / 'refusal.txt').read_text())
            snap1 = self.snapshot_tree(str(pdir))
            self.assertFalse((pathlib.Path(str(pdir) + '.refused')).exists())

            launch2, calls2 = counted(raise_launch('capture_launch_failed'))
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_ctx(kind, exp, launch2, ext)
            self.assertEqual(cm.exception.code, prefix + '_launch_failed')
            self.assertEqual(len(calls2), 1)
            snap2 = self.snapshot_tree(str(pdir))
            archive_root = pathlib.Path(str(pdir) + '.refused')
            self.assertEqual(
                self.snapshot_tree(str(archive_root / 'archive-0001' / 'probe')),
                snap1)

            success = (host_launch() if kind == 'host'
                       else attr_launch(markers))
            launch3, calls3 = counted(success)
            res = run_ctx(kind, exp, launch3, ext)
            self.assertEqual(res['outcome'], 'success')
            self.assertEqual(len(calls3), 2 if kind == 'host' else 1)
            self.assertEqual(
                self.snapshot_tree(str(archive_root / 'archive-0002' / 'probe')),
                snap2)
            self.assertEqual(
                self.snapshot_tree(str(archive_root / 'archive-0001' / 'probe')),
                snap1)
            self.assertIn('outcome=success', (pdir / 'result.txt').read_text())
            self.assertFalse((pdir / 'refusal.txt').exists())

            # Genuine failed and incomplete outcomes remain permanently blocked.
            for outcome_tag, is_incomplete in (
                    ('failed', False), ('incomplete', True)):
                tag = f'rot3-block-{kind}-{outcome_tag}'
                exp_b, ext_b, markers_b = fixture(
                    kind, tag + '-setup',
                    ext=None if not (
                        kind == 'host' and not is_incomplete) else
                    self._make_ext_no_stacks(event))
                # Build ext for host failed / attr failed after fixture.
                if is_incomplete:
                    if kind == 'host':
                        launch_b = host_launch(timed_out=True)
                    else:
                        launch_b = attr_launch(markers_b, timed_out=True)
                else:
                    if kind == 'host':
                        exp_b, _ = self.host_expectations_for(
                            root, tag, event)
                        ext_b = self._make_ext_no_stacks(event)
                        launch_b = host_launch()
                    else:
                        exp_b, ext_b, markers_b = self.attr_expectations_for(
                            root, tag, event)
                        ext_b.perf_script = (
                            '0.001200000: 100 100 prog 000 synthetic-event '
                            '0x1 gb_profile_v2_sentinel_positive '
                            '/x/seqvex src/x.rs:1 1000\n'
                            '        0x2 fit_f64 /x/seqvex src/fit.rs:400\n')
                        launch_b = attr_launch(markers_b)
                res_b = run_ctx(kind, exp_b, launch_b, ext_b)
                self.assertEqual(res_b['outcome'],
                                 'incomplete' if is_incomplete else 'failed')
                pdir_b = probe_dir_of(kind, exp_b)
                snap_b = self.snapshot_tree(str(pdir_b))
                retry = (host_launch() if kind == 'host'
                         else attr_launch(markers_b))
                with self.assertRaises(self.pilot.PilotError) as cm:
                    run_ctx(kind, exp_b, retry, ext_b)
                self.assertEqual(cm.exception.code, prefix + '_exists')
                self.assertEqual(self.snapshot_tree(str(pdir_b)), snap_b)
                self.assertFalse(
                    (pathlib.Path(str(pdir_b) + '.refused')).exists())

            # Unknown/corrupt/contradictory prior evidence fails closed.
            state_cases = (
                ('missing-marker', 'MISSING', None, 'result'),
                ('malformed-marker', 'garbage\n', None, 'result'),
                ('command-mismatch', None, '["other"]\n', 'result'),
                ('extra-file', None, None, 'extra'),
                ('symlink-entry', None, None, 'symlink'),
                ('result-present', None, None, 'result-present'),
            )
            for sub, marker_text, command_text, defect in state_cases:
                tag = f'rot3-state-{kind}-{sub}'
                exp_s, ext_s, _markers_s = fixture(kind, tag)
                pdir_s = probe_dir_of(kind, exp_s)
                pdir_s.mkdir(parents=True)
                cmd_content = (
                    command_text if command_text is not None
                    else json.dumps(expected_command(kind, exp_s),
                                    separators=(',', ':')) + '\n')
                (pdir_s / 'command.txt').write_text(cmd_content)
                if marker_text != 'MISSING':
                    (pdir_s / 'refusal.txt').write_text(
                        marker_text if marker_text is not None
                        else refusal_marker(kind))
                if defect == 'extra':
                    (pdir_s / 'extra.txt').write_text('x\n')
                elif defect == 'symlink':
                    os.symlink('/x/outside-rotation-state',
                               str(pdir_s / 'link.txt'))
                elif defect == 'result-present':
                    (pdir_s / 'result.txt').write_text('outcome=failed\n')
                snap_s = self.snapshot_tree(str(pdir_s))
                retry_s = (host_launch() if kind == 'host'
                           else attr_launch(_markers_s or ''))
                if defect == 'result-present':
                    with self.assertRaises(self.pilot.PilotError) as cm:
                        run_ctx(kind, exp_s, retry_s, ext_s)
                    self.assertEqual(cm.exception.code,
                                     prefix + '_exists')
                else:
                    with self.assertRaises(self.pilot.PilotError) as cm:
                        run_ctx(kind, exp_s, retry_s, ext_s)
                    self.assertEqual(
                        cm.exception.code, prefix + '_state_indeterminate')
                self.assertEqual(self.snapshot_tree(str(pdir_s)), snap_s)
                self.assertFalse(
                    (pathlib.Path(str(pdir_s) + '.refused')).exists())

            # Applicable immutable outcome receipt blocks refusal rotation.
            tag = f'rot3-receipt-{kind}'
            exp_r, ext_r, markers_r = fixture(kind, tag)
            qual_kind = ('host-qualification' if kind == 'host'
                         else 'attribution-validation')
            self.pilot._publish_qualification(
                root, qual_kind,
                self.qual_context(root, authority, exp_r, outcome='failed',
                                  kind=qual_kind), exp_r)
            pdir_r = probe_dir_of(kind, exp_r)
            pdir_r.mkdir(parents=True)
            (pdir_r / 'command.txt').write_text(
                json.dumps(expected_command(kind, exp_r),
                           separators=(',', ':')) + '\n')
            (pdir_r / 'refusal.txt').write_text(refusal_marker(kind))
            snap_r = self.snapshot_tree(str(pdir_r))
            retry_r = (host_launch() if kind == 'host'
                       else attr_launch(markers_r))
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_ctx(kind, exp_r, retry_r, ext_r)
            self.assertEqual(cm.exception.code, prefix + '_exists')
            self.assertEqual(self.snapshot_tree(str(pdir_r)), snap_r)
            self.assertFalse(
                (pathlib.Path(str(pdir_r) + '.refused')).exists())

            # Archive collision preserves existing evidence without overwrite.
            tag = f'rot3-collision-{kind}'
            exp_c, ext_c, markers_c = fixture(kind, tag)
            pdir_c = probe_dir_of(kind, exp_c)
            fail_c = (host_launch(status=2) if kind == 'host'
                      else attr_launch(markers_c, status=2))
            with self.assertRaises(self.pilot.PilotError):
                run_ctx(kind, exp_c, fail_c, ext_c)
            snap_c = self.snapshot_tree(str(pdir_c))
            archive_c = pathlib.Path(str(pdir_c) + '.refused')
            (archive_c / 'archive-0001').mkdir(parents=True)
            (archive_c / 'archive-0001' / 'keep.txt').write_text('keep\n')
            success_c = (host_launch() if kind == 'host'
                         else attr_launch(markers_c))
            self.assertEqual(
                run_ctx(kind, exp_c, success_c, ext_c)['outcome'],
                'success')
            self.assertEqual(
                self.snapshot_tree(str(archive_c / 'archive-0002' / 'probe')),
                snap_c)
            self.assertEqual(
                (archive_c / 'archive-0001' / 'keep.txt').read_text(),
                'keep\n')

            # Preservation failure leaves original evidence intact and no retry.
            tag = f'rot3-preserve-{kind}'
            exp_p, ext_p, markers_p = fixture(kind, tag)
            pdir_p = probe_dir_of(kind, exp_p)
            fail_p = (host_launch(status=3) if kind == 'host'
                      else attr_launch(markers_p, status=3))
            with self.assertRaises(self.pilot.PilotError):
                run_ctx(kind, exp_p, fail_p, ext_p)
            snap_p = self.snapshot_tree(str(pdir_p))
            success_p = (host_launch() if kind == 'host'
                         else attr_launch(markers_p))
            with mock.patch.object(
                    self.pilot.os, 'rename',
                    side_effect=OSError('synthetic rename failure')):
                with self.assertRaises(self.pilot.PilotError) as cm:
                    run_ctx(kind, exp_p, success_p, ext_p)
            self.assertEqual(cm.exception.code, 'probe_archive_failed')
            self.assertEqual(self.snapshot_tree(str(pdir_p)), snap_p)
            self.assertFalse((pdir_p / 'result.txt').exists())
            self.assertFalse(
                (pathlib.Path(str(pdir_p) + '.refused') /
                 'archive-0001').exists())
            self.assertEqual(
                run_ctx(kind, exp_p, success_p, ext_p)['outcome'],
                'success')
            self.assertEqual(
                self.snapshot_tree(
                    str(pathlib.Path(str(pdir_p) + '.refused') /
                        'archive-0001' / 'probe')),
                snap_p)

        # Command-level retry reaches the qualification boundary for both kinds.
        host_root = self.new_root('rot3-host-command')
        host_auth = self.create_campaign(
            host_root, captures=captures, prefix_end=1)
        exp_hc, ext_hc = self.host_expectations_for(
            host_root, 'rot3-host-command', event)
        with self.synthetic_locks(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.host_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp_hc), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext_hc.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=host_launch(status=1)):
            with self.assertRaises(self.pilot.PilotError):
                self.pilot.command_qualify_host(host_root, {})
        self.assertFalse((pathlib.Path(host_root) / 'qualification').exists())
        host_probe_dir = pathlib.Path(exp_hc['host_probe_dir'])
        host_snap = self.snapshot_tree(str(host_probe_dir))
        with self.synthetic_locks(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.host_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp_hc), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext_hc.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=host_launch()):
            rc, out = self.capture_stdout(
                self.pilot.command_qualify_host, host_root, {})
        self.assertEqual(rc, 0, out)
        self.assertIn('gate_passed=true', out)
        self.assertEqual(
            self.snapshot_tree(
                str(pathlib.Path(str(host_probe_dir) + '.refused') /
                    'archive-0001' / 'probe')),
            host_snap)
        self.assertTrue(list((pathlib.Path(host_root) / 'qualification')
                             .glob('host-qualification-*.txt')))

        attr_root = self.new_root('rot3-attr-command')
        attr_auth = self.create_campaign(
            attr_root, captures=captures, prefix_end=1)
        exp_ac, ext_ac, markers_ac = self.attr_expectations_for(
            attr_root, 'rot3-attr-command', event)
        self.pilot._publish_qualification(
            attr_root, 'host-qualification',
            self.qual_context(attr_root, attr_auth, exp_ac,
                              kind='host-qualification'), exp_ac)
        with self.synthetic_locks(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.empty_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp_ac), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext_ac.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=attr_launch(markers_ac, status=1)):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_validate_attribution(attr_root, {})
        self.assertEqual(cm.exception.code, 'attribution_probe_process_failed')
        attr_probe_dir = pathlib.Path(exp_ac['attribution_probe_dir'])
        attr_snap = self.snapshot_tree(str(attr_probe_dir))
        self.assertFalse(list((pathlib.Path(attr_root) / 'qualification')
                              .glob('attribution-validation-*.txt')))
        with self.synthetic_locks(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.empty_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp_ac), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext_ac.run), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=attr_launch(markers_ac)):
            rc, out = self.capture_stdout(
                self.pilot.command_validate_attribution, attr_root, {})
        self.assertEqual(rc, 0, out)
        self.assertIn('gate_passed=true', out)
        self.assertEqual(
            self.snapshot_tree(
                str(pathlib.Path(str(attr_probe_dir) + '.refused') /
                    'archive-0001' / 'probe')),
            attr_snap)
        self.assertTrue(list((pathlib.Path(attr_root) / 'qualification')
                             .glob('attribution-validation-*.txt')))

    def test_observation_output_safety_and_delivery_controls(self):
        captures = ['seq=01 kind=legacy mode=timing']
        root = self.new_root('obsout-exam')
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        attempt_dir = pathlib.Path(root) / 'capture-01' / 'attempt-1'
        attempt_dir.mkdir(parents=True)

        def run_exam(path):
            with self.synthetic_locks(), \
                    self.synthetic_quiescence(), \
                    mock.patch.object(
                        self.pilot, '_launch_child',
                        side_effect=AssertionError('must not launch')):
                return self.capture_stdout(
                    self.pilot.command_release, root,
                    self.examine_opts('01', 'attempt-1', path))

        def assert_preflight_reject(path, expected_code):
            before = self.snapshot_tree(root)
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_exam(path)
            self.assertEqual(cm.exception.exit_class, 2)
            self.assertEqual(cm.exception.code, expected_code)
            self.assertEqual(self.snapshot_tree(root), before)
            self.assertEqual(list(attempt_dir.iterdir()), [])

        alias_dir = self.root / 'obsout-alias-into-attempt'
        os.symlink(str(attempt_dir), str(alias_dir))
        protected_paths = [
            os.path.join(root, 'obs.json'),
            str(attempt_dir / 'obs.json'),
            os.path.join(root, 'inventories', 'obs.json'),
            os.path.join(root, 'candidate', 'build-evidence', 'obs.json'),
            os.path.join(root, 'qualification', 'obs.json'),
            os.path.join(root, 'captures', 'obs.json'),
            root + '.qualification-probe/host/obs.json',
            root + '.build/target/obs.json',
            os.path.join(root, 'candidate', '..', 'obs.json'),
            str(alias_dir / 'obs.json'),
            os.path.relpath(os.path.join(root, 'obs.json'), os.getcwd()),
        ]
        for path in protected_paths:
            assert_preflight_reject(path, 'observation_out_contained')
        assert_preflight_reject('', 'observation_out_invalid')
        assert_preflight_reject(os.path.join(root, 'obs.json') + '/',
                                'observation_out_invalid')

        existing = self.root / 'obsout-existing.json'
        existing.write_text('keep\n')
        before_root = self.snapshot_tree(root)
        assert_preflight_reject(str(existing), 'observation_out_unwritable')
        self.assertEqual(existing.read_text(), 'keep\n')
        self.assertEqual(self.snapshot_tree(root), before_root)

        missing_parent = self.root / 'obsout-missing-parent'
        assert_preflight_reject(
            str(missing_parent / 'obs.json'),
            'observation_out_parent_missing')
        self.assertFalse(missing_parent.exists())
        parent_file = self.root / 'obsout-parent-file'
        parent_file.write_text('x\n')
        assert_preflight_reject(
            str(parent_file / 'obs.json'),
            'observation_out_parent_missing')
        readonly_parent = self.root / 'obsout-readonly'
        readonly_parent.mkdir()
        os.chmod(readonly_parent, 0o500)
        try:
            assert_preflight_reject(
                str(readonly_parent / 'obs.json'),
                'observation_out_unwritable')
        finally:
            os.chmod(readonly_parent, 0o755)
        dest_dir = self.root / 'obsout-dest-dir'
        dest_dir.mkdir()
        assert_preflight_reject(
            str(dest_dir), 'observation_out_unwritable')

        # Late write failure: no false delivery, campaign evidence preserved.
        late_target = self.root / 'obsout-late-exam.json'
        orig_open = os.open

        def selective_fail_open(path, flags, *args, **kwargs):
            if os.path.abspath(str(path)) == str(late_target):
                raise OSError('synthetic late observation failure')
            return orig_open(path, flags, *args, **kwargs)
        buf = io.StringIO()
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=AssertionError('must not launch')), \
                mock.patch.object(self.pilot.os, 'open',
                                  side_effect=selective_fail_open), \
                contextlib.redirect_stdout(buf):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(
                    root, self.examine_opts('01', 'attempt-1',
                                            str(late_target)))
        self.assertEqual(cm.exception.exit_class, 4)
        self.assertEqual(cm.exception.code, 'observation_out_write_failed')
        self.assertNotIn('observation_available=true', buf.getvalue())
        self.assertFalse(late_target.exists())
        self.assertEqual(list(attempt_dir.iterdir()), [])
        self.assertTrue((pathlib.Path(root) / 'inventories').is_dir())

        # Late sync failure returns structured failure without false success.
        fsync_target = self.root / 'obsout-late-fsync-exam.json'
        opened_fds = []
        orig_fsync = os.fsync

        def record_open(path, flags, *args, **kwargs):
            fd = orig_open(path, flags, *args, **kwargs)
            if os.path.abspath(str(path)) == str(fsync_target):
                opened_fds.append(fd)
            return fd

        def selective_fail_fsync(fd):
            if fd in opened_fds:
                raise OSError('synthetic fsync failure')
            return orig_fsync(fd)
        buf_fsync = io.StringIO()
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=AssertionError('must not launch')), \
                mock.patch.object(self.pilot.os, 'open',
                                  side_effect=record_open), \
                mock.patch.object(self.pilot.os, 'fsync',
                                  side_effect=selective_fail_fsync), \
                contextlib.redirect_stdout(buf_fsync):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(
                    root, self.examine_opts('01', 'attempt-1',
                                            str(fsync_target)))
        self.assertEqual(cm.exception.exit_class, 4)
        self.assertEqual(cm.exception.code, 'observation_out_write_failed')
        self.assertNotIn('observation_available=true', buf_fsync.getvalue())
        self.assertEqual(list(attempt_dir.iterdir()), [])
        self.assertTrue((pathlib.Path(root) / 'inventories').is_dir())
        self.assertTrue(fsync_target.is_file())

        # Close failure: structured failure, exactly one close attempt, no success.
        close_target = self.root / 'obsout-late-close-exam.json'
        close_fds = []
        close_calls = []
        orig_close = os.close

        def record_open_close(path, flags, *args, **kwargs):
            fd = orig_open(path, flags, *args, **kwargs)
            if os.path.abspath(str(path)) == str(close_target):
                close_fds.append(fd)
            return fd

        def selective_fail_close(fd):
            if fd in close_fds:
                close_calls.append(fd)
                raise OSError('synthetic close failure')
            return orig_close(fd)
        buf_close = io.StringIO()
        with self.synthetic_locks(), \
                self.synthetic_quiescence(), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=AssertionError('must not launch')), \
                mock.patch.object(self.pilot.os, 'open',
                                  side_effect=record_open_close), \
                mock.patch.object(self.pilot.os, 'close',
                                  side_effect=selective_fail_close), \
                contextlib.redirect_stdout(buf_close):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(
                    root, self.examine_opts('01', 'attempt-1',
                                            str(close_target)))
        self.assertEqual(cm.exception.exit_class, 4)
        self.assertEqual(cm.exception.code, 'observation_out_write_failed')
        self.assertEqual(len(close_calls), 1)
        self.assertNotIn('observation_available=true', buf_close.getvalue())
        self.assertEqual(list(attempt_dir.iterdir()), [])
        self.assertTrue((pathlib.Path(root) / 'inventories').is_dir())

        # Valid external output and observation revalidation.
        valid_target = self.root / 'obsout-valid-exam.json'
        rc, out = run_exam(str(valid_target))
        self.assertEqual(rc, 0, out)
        self.assertIn('observation_available=true', out)
        self.assertTrue(valid_target.is_file())
        obs = json.loads(valid_target.read_text())
        self.assertEqual(obs['determination'], 'no_valid_result_established')
        rc, out = self.capture_stdout(
            self.pilot.command_status, root,
            {'observation_file': str(valid_target)})
        self.assertEqual(rc, 0, out)
        self.assertEqual(list(attempt_dir.iterdir()), [])

        # Successful examination without an explicit output file.
        rc, out = run_exam(None)
        self.assertEqual(rc, 0, out)
        self.assertIn('observation=', out)
        self.assertIn('observation_available=true', out)

        # Ordinary release failure caller: preflight before any reservation.
        fail_root = self.new_root('obsout-release-preflight')
        self.create_campaign(fail_root, captures=captures, prefix_end=1)
        before_fail = self.snapshot_tree(fail_root)
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(
                    self.pilot, '_launch_child',
                    side_effect=AssertionError('must not launch')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(fail_root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None,
                    'observation_out': os.path.join(fail_root, 'obs.json')})
        self.assertEqual(cm.exception.exit_class, 2)
        self.assertEqual(cm.exception.code, 'observation_out_contained')
        self.assertEqual(self.snapshot_tree(fail_root), before_fail)
        self.assertFalse((pathlib.Path(fail_root) / 'capture-01').exists())

        def release_failure_env(tag):
            r = self.new_root('obsout-release-' + tag)
            self.create_campaign(r, captures=captures, prefix_end=1)
            launch = self.launcher_for({
                'timing': self.legacy_timing_output({'mode': 'timing'})})
            return r, launch

        # Valid external observation output from failure handler.
        rel_valid_root, rel_launch = release_failure_env('valid')
        rel_valid_target = self.root / 'obsout-release-valid.json'
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=rel_launch), \
                mock.patch.object(
                    self.pilot, '_publish_manifest',
                    side_effect=self.pilot.PilotError(
                        4, 'manifest_sync_failed')):
            rc, out = self.capture_stdout(
                self.pilot.command_release, rel_valid_root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None,
                    'observation_out': str(rel_valid_target)})
        self.assertEqual(rc, 4, out)
        self.assertIn('observation_available=true', out)
        rel_obs = json.loads(rel_valid_target.read_text())
        self.assertEqual(rel_obs['determination'], 'valid_visible_result')
        rc, out = self.capture_stdout(
            self.pilot.command_status, rel_valid_root,
            {'observation_file': str(rel_valid_target)})
        self.assertEqual(rc, 0, out)
        self.assertIn('incomplete_publication_with_valid_result', out)

        # Late write failure in failure handler: truthful result, preserved evidence.
        rel_late_root, rel_late_launch = release_failure_env('late')
        rel_late_target = self.root / 'obsout-release-late.json'

        def selective_release_open(path, flags, *args, **kwargs):
            if os.path.abspath(str(path)) == str(rel_late_target):
                raise OSError('synthetic late release observation failure')
            return orig_open(path, flags, *args, **kwargs)
        buf2 = io.StringIO()
        with self.synthetic_locks(), self.synthetic_quiescence(), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=rel_late_launch), \
                mock.patch.object(
                    self.pilot, '_publish_manifest',
                    side_effect=self.pilot.PilotError(
                        4, 'manifest_sync_failed')), \
                mock.patch.object(self.pilot.os, 'open',
                                  side_effect=selective_release_open), \
                contextlib.redirect_stdout(buf2):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_release(rel_late_root, {
                    'plan_only': False, 'seq': None, 'attempt': None,
                    'observation_file': None,
                    'observation_out': str(rel_late_target)})
        self.assertEqual(cm.exception.exit_class, 4)
        self.assertEqual(cm.exception.code, 'observation_out_write_failed')
        self.assertIn('observation_available=false', buf2.getvalue())
        self.assertIn('observation_output_failed=true', buf2.getvalue())
        self.assertNotIn('observation_available=true', buf2.getvalue())
        self.assertFalse(rel_late_target.exists())
        late_attempt = pathlib.Path(
            rel_late_root) / 'capture-01' / 'attempt-1'
        self.assertTrue((late_attempt / 'attempt-identity.txt').is_file())
        self.assertTrue((late_attempt / 'validation.txt').is_file())
        self.assertFalse((late_attempt / 'attempt.manifest').exists())
        self.assertTrue((pathlib.Path(rel_late_root) / 'inventories').is_dir())

    def test_host_timeout_probe_classification_and_retry_integration(self):
        event = 'synthetic-event'
        captures = ['seq=01 kind=legacy mode=timing']
        root = self.new_root('timeout-class')
        authority = self.create_campaign(root, captures=captures, prefix_end=1)
        real_lstat = os.lstat

        def run_timeout_case(tag, timeout_behavior, *, proc_root=None):
            exp, ext = self.host_expectations_for(root, tag, event)
            base = self.fake_probe_launch([])

            def launch(argv, attempt_dir, env, timeout):
                child = base(argv, attempt_dir, env, timeout)
                if len(argv) == 3 and argv[1] == '-c' and \
                        argv[2] == 'sleep 30':
                    if isinstance(timeout_behavior, BaseException):
                        raise timeout_behavior
                    if isinstance(timeout_behavior, dict):
                        for key, value in timeout_behavior.items():
                            if key == '_delete_group_termination':
                                child.pop('group_termination', None)
                            else:
                                child[key] = value
                return child
            with mock.patch.object(
                    self.pilot, '_verify_child_group_termination',
                    side_effect=AssertionError(
                        'host timeout probe must not scan')):
                res = self.run_host_probe_direct(
                    root, authority, exp, launch, ext,
                    proc_root=proc_root, event=event)
            return exp, res

        exp_pass, res_pass = run_timeout_case('timeout-pass', {})
        self.assertEqual(res_pass['outcome'], 'success')
        self.assertIn(
            'timeout_group_kill=pass',
            (pathlib.Path(exp_pass['host_probe_dir']) /
             'timeout-probe' / 'timeout.txt').read_text())

        exp_zero, res_zero = run_timeout_case(
            'timeout-early-zero',
            {'timed_out': False, 'signaled': False, 'exit_status': 0})
        self.assertEqual(res_zero['outcome'], 'failed')
        self.assertIn(
            'timeout_probe_not_timed_out',
            (pathlib.Path(exp_zero['host_probe_dir']) /
             'result.txt').read_text())

        for status in (1, 2, 126, 143):
            tag = 'timeout-early-nonzero-' + str(status)
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_timeout_case(
                    tag, {'timed_out': False, 'signaled': False,
                          'exit_status': status})
            self.assertEqual(cm.exception.code, 'host_timeout_probe_process_failed')
            pdir = pathlib.Path(
                self.root / ('probe-host-' + tag))
            self.assertFalse((pdir / 'result.txt').exists())
            self.assertIn('schema=gb-scaling-pilot-probe-refusal-v1',
                          (pdir / 'refusal.txt').read_text())
            self.assertIn('host_timeout_probe_process_failed',
                          (pdir / 'refusal.txt').read_text())

        ambiguous = (
            {'timed_out': None},
            {'signaled': 'yes'},
            {'exit_status': None},
            {'exit_status': True},
            {'timed_out': True, 'signaled': False},
            {'timed_out': True, 'signaled': True, 'exit_status': 0},
            {'timed_out': False, 'signaled': True, 'exit_status': -15},
        )
        for idx, change in enumerate(ambiguous):
            tag = 'timeout-ambiguous-' + str(idx)
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_timeout_case(tag, change)
            self.assertEqual(
                cm.exception.code, 'host_timeout_probe_state_indeterminate')
            pdir = pathlib.Path(self.root / ('probe-host-' + tag))
            self.assertFalse((pdir / 'result.txt').exists())
            self.assertIn('schema=gb-scaling-pilot-probe-refusal-v1',
                          (pdir / 'refusal.txt').read_text())

        exp_sig, res_sig = run_timeout_case(
            'timeout-signal-interrupt',
            {'timed_out': False, 'signaled': False, 'exit_status': -15})
        self.assertEqual(res_sig['outcome'], 'incomplete')
        self.assertIn(
            'outcome=incomplete',
            (pathlib.Path(exp_sig['host_probe_dir']) /
             'result.txt').read_text())

        valid_member = {'pid': 2147480001, 'role': 'member',
                        'pgrp': 2147480000, 'session': 2147480000,
                        'start_time': '1000'}
        valid_member2 = {'pid': 2147480002, 'role': 'member',
                         'pgrp': 2147480000, 'session': 2147480000,
                         'start_time': '1001'}
        valid_leader = {'pid': 2147480000, 'role': 'leader',
                        'start_time': '999'}
        exp_kill, res_kill = run_timeout_case(
            'timeout-kill-present',
            {'timed_out': True, 'signaled': True, 'exit_status': -15,
             'group_termination': {
                 'state': 'survivor', 'survivors': [valid_member],
                 'reused_numeric_pid': False}})
        self.assertEqual(res_kill['outcome'], 'failed')
        self.assertIn(
            'timeout_group_kill_failed',
            (pathlib.Path(exp_kill['host_probe_dir']) /
             'result.txt').read_text())
        self.assertFalse(
            (pathlib.Path(exp_kill['host_probe_dir']) /
             'timeout-probe' / 'timeout.txt').exists())

        exp_reuse, res_reuse = run_timeout_case(
            'timeout-reused-pid',
            {'timed_out': True, 'signaled': True, 'exit_status': -15,
             'group_termination': {
                 'state': 'terminated', 'reused_numeric_pid': True}})
        self.assertEqual(res_reuse['outcome'], 'success')
        self.assertIn(
            'reused_numeric_pid=true',
            (pathlib.Path(exp_reuse['host_probe_dir']) /
             'timeout-probe' / 'timeout.txt').read_text())

        _exp_unrel, res_unrel = run_timeout_case(
            'timeout-unrelated-process',
            {'timed_out': True, 'signaled': True, 'exit_status': -15,
             'group_termination': {
                 'state': 'terminated', 'reused_numeric_pid': False}})
        self.assertEqual(res_unrel['outcome'], 'success')

        exp_surv, res_surv = run_timeout_case(
            'timeout-descendant-survivor',
            {'timed_out': True, 'signaled': True, 'exit_status': -15,
             'group_termination': {
                 'state': 'survivor',
                 'survivors': [{'pid': 2147480001, 'role': 'member',
                                'pgrp': 2147480000,
                                'session': 2147480000,
                                'start_time': '1000'}],
                 'reused_numeric_pid': False}})
        self.assertEqual(res_surv['outcome'], 'failed')
        self.assertIn(
            'timeout_group_kill_failed',
            (pathlib.Path(exp_surv['host_probe_dir']) /
             'result.txt').read_text())
        self.assertFalse(
            (pathlib.Path(exp_surv['host_probe_dir']) /
             'timeout-probe' / 'timeout.txt').exists())

        for tag, survivors in (
                ('timeout-leader-survivor', [valid_leader]),
                ('timeout-multiple-survivors',
                 [valid_leader, valid_member, valid_member2]),
                ('timeout-multiple-members', [valid_member, valid_member2])):
            exp_multi, res_multi = run_timeout_case(
                tag,
                {'timed_out': True, 'signaled': True, 'exit_status': -15,
                 'group_termination': {
                     'state': 'survivor', 'survivors': survivors,
                     'reused_numeric_pid': False}})
            self.assertEqual(res_multi['outcome'], 'failed')
            self.assertIn(
                'timeout_group_kill_failed',
                (pathlib.Path(exp_multi['host_probe_dir']) /
                 'result.txt').read_text())
            self.assertFalse(
                (pathlib.Path(exp_multi['host_probe_dir']) /
                 'timeout-probe' / 'timeout.txt').exists())

        for tag, reason, extra in (
                ('timeout-membership-indeterminate',
                 'process_namespace_unreadable', {}),
                ('timeout-indeterminate-ambiguous',
                 'numeric_identity_reused_membership_ambiguous',
                 {'reused_numeric_pid': True}),
                ('timeout-indeterminate-child-identity',
                 'child_identity_unavailable', {}),
                ('timeout-indeterminate-evidence',
                 'process_evidence_indeterminate', {})):
            verification = {'state': 'indeterminate', 'reason': reason}
            verification.update(extra)
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_timeout_case(
                    tag,
                    {'timed_out': True, 'signaled': True, 'exit_status': -15,
                     'group_termination': verification})
            self.assertEqual(cm.exception.code,
                             'host_timeout_probe_state_indeterminate')
            pdir = self.root / ('probe-host-' + tag)
            self.assertFalse((pdir / 'result.txt').exists())
            self.assertFalse((pdir / 'timeout-probe' / 'timeout.txt').exists())
            self.assertIn(
                'schema=gb-scaling-pilot-probe-refusal-v1',
                (pdir / 'refusal.txt').read_text())

        def gt(value):
            return {'group_termination': value}

        malformed_termination = (
            {'_delete_group_termination': True},
            gt(None),
            gt(['terminated']),
            gt('terminated'),
            gt(True),
            gt(123),
            gt({}),
            gt({'state': 'mystery'}),
            gt({'state': None}),
            gt({'state': 123}),
            gt({'state': ['terminated']}),
            gt({'state': 'terminated', 'reused_numeric_pid': 'no'}),
            gt({'state': 'terminated', 'reused_numeric_pid': 0}),
            gt({'state': 'terminated', 'reused_numeric_pid': 1}),
            gt({'state': 'terminated'}),
            gt({'state': 'terminated', 'reused_numeric_pid': False,
                'survivors': [valid_member]}),
            gt({'state': 'terminated', 'reused_numeric_pid': False,
                'survivors': []}),
            gt({'state': 'terminated', 'reused_numeric_pid': False,
                'reason': 'process_namespace_unreadable'}),
            gt({'state': 'terminated', 'reused_numeric_pid': False,
                'extra': True}),
            gt({'state': 'survivor', 'survivors': [valid_member]}),
            gt({'state': 'survivor', 'survivors': [valid_member],
                'reused_numeric_pid': True}),
            gt({'state': 'survivor', 'survivors': [valid_member],
                'reused_numeric_pid': 'false'}),
            gt({'state': 'survivor', 'survivors': [valid_member],
                'reused_numeric_pid': 0}),
            gt({'state': 'survivor', 'reused_numeric_pid': False}),
            gt({'state': 'survivor', 'survivors': [valid_member],
                'reused_numeric_pid': False, 'extra': True}),
            gt({'state': 'survivor', 'survivors': [],
                'reused_numeric_pid': False}),
            gt({'state': 'survivor', 'survivors': None,
                'reused_numeric_pid': False}),
            gt({'state': 'survivor', 'survivors': 'not-a-list',
                'reused_numeric_pid': False}),
            gt({'state': 'survivor', 'survivors': [valid_member, 'bad'],
                'reused_numeric_pid': False}),
            gt({'state': 'survivor', 'survivors': [{}],
                'reused_numeric_pid': False}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'unknown',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480000, 'role': 'leader',
                               'start_time': '998'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480000, 'role': 'leader'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'leader',
                               'start_time': '999'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480000, 'role': 'leader',
                               'start_time': '999',
                               'pgrp': 2147480000}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': True, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 0, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': -5, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480000, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': True, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 0, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': -1, 'session': 2147480000,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000, 'session': False,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000, 'session': 0,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 1200, 'session': 1200,
                               'start_time': '1000'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': ''}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': 'abc'}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001, 'role': 'member',
                               'pgrp': 2147480000, 'session': 2147480000,
                               'start_time': 1000}]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [valid_member, valid_member]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [valid_leader, valid_leader]}),
            gt({'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [valid_member, {}]}),
            gt({'state': 'indeterminate', 'reason': ''}),
            gt({'state': 'indeterminate'}),
            gt({'state': 'indeterminate', 'reason': None}),
            gt({'state': 'indeterminate', 'reason': 123}),
            gt({'state': 'indeterminate', 'reason': 'unknown_reason'}),
            gt({'state': 'indeterminate',
                'reason': 'numeric_identity_reused_membership_ambiguous'}),
            gt({'state': 'indeterminate',
                'reason': 'numeric_identity_reused_membership_ambiguous',
                'reused_numeric_pid': False}),
            gt({'state': 'indeterminate',
                'reason': 'process_namespace_unreadable',
                'reused_numeric_pid': True}),
            gt({'state': 'indeterminate',
                'reason': 'process_namespace_unreadable',
                'survivors': [valid_member]}),
            gt({'state': 'indeterminate',
                'reason': 'process_namespace_unreadable', 'extra': True}),
        )
        for idx, change in enumerate(malformed_termination):
            tag = 'timeout-termination-malformed-' + str(idx)
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_timeout_case(
                    tag, dict({'timed_out': True, 'signaled': True,
                               'exit_status': -15}, **change))
            self.assertEqual(
                cm.exception.code, 'host_timeout_probe_state_indeterminate')
            pdir = pathlib.Path(self.root / ('probe-host-' + tag))
            self.assertFalse((pdir / 'result.txt').exists())
            self.assertFalse((pdir / 'timeout-probe' / 'timeout.txt').exists())
            self.assertIn('schema=gb-scaling-pilot-probe-refusal-v1',
                          (pdir / 'refusal.txt').read_text())

        for tag, change in (
                ('timeout-signal-evidence-missing',
                 {'timed_out': True, 'signaled': True,
                  'signal_verified': False, 'exit_status': -15}),
                ('timeout-identity-unverified',
                 {'timed_out': True, 'signaled': True,
                  'identity_verified': False, 'exit_status': -15}),
                ('timeout-identity-mismatch',
                 {'timed_out': True, 'signaled': True,
                  'pgid': 123, 'sid': 123, 'exit_status': -15})):
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_timeout_case(tag, change)
            self.assertEqual(cm.exception.code,
                             'host_timeout_probe_state_indeterminate')
            pdir = pathlib.Path(self.root / ('probe-host-' + tag))
            self.assertFalse((pdir / 'result.txt').exists())
            self.assertIn('schema=gb-scaling-pilot-probe-refusal-v1',
                          (pdir / 'refusal.txt').read_text())

        for cause in ('child_identity_changed_no_signal',
                      'child_group_identity_indeterminate_no_signal',
                      'child_identity_indeterminate_no_signal',
                      'child_signal_failed',
                      'child_reap_failed',
                      'capture_launch_failed'):
            tag = 'timeout-proc-fail-' + cause
            with self.assertRaises(self.pilot.PilotError) as cm:
                run_timeout_case(
                    tag, self.pilot.PilotError(4, cause))
            self.assertEqual(cm.exception.code,
                             'host_timeout_probe_launch_failed')
            pdir = pathlib.Path(self.root / ('probe-host-' + tag))
            self.assertFalse((pdir / 'result.txt').exists())
            marker = (pdir / 'refusal.txt').read_text()
            self.assertIn('host_timeout_probe_launch_failed', marker)
            self.assertIn('cause=' + cause, marker)

        # Command-level refusal -> explicit retry with identical applicability.
        cmd_root = self.new_root('timeout-cmd-retry')
        cmd_auth = self.create_campaign(
            cmd_root, captures=captures, prefix_end=1)
        exp_cmd, ext_cmd = self.host_expectations_for(
            cmd_root, 'timeout-cmd-retry', event)
        base_cmd = self.fake_probe_launch([])

        def cmd_launch(timeout_change):
            def launch(argv, attempt_dir, env, timeout):
                child = base_cmd(argv, attempt_dir, env, timeout)
                if len(argv) == 3 and argv[1] == '-c' and \
                        argv[2] == 'sleep 30':
                    child.update(timeout_change)
                return child
            return launch

        def run_cmd_qualify(launch):
            with self.synthetic_locks(), \
                    mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                    mock.patch.object(self.pilot, 'PROC_ROOT',
                                      str(self.host_proc)), \
                    mock.patch.object(
                        self.pilot, '_current_qualification_expectations',
                        return_value=exp_cmd), \
                    mock.patch.object(self.pilot, '_run_process',
                                      side_effect=ext_cmd.run), \
                    mock.patch.object(self.pilot, '_launch_child',
                                      side_effect=launch):
                return self.capture_stdout(
                    self.pilot.command_qualify_host, cmd_root, {})

        with self.assertRaises(self.pilot.PilotError) as cm:
            run_cmd_qualify(cmd_launch(
                {'timed_out': False, 'signaled': False, 'exit_status': 1}))
        self.assertEqual(cm.exception.code, 'host_timeout_probe_process_failed')
        cmd_probe_dir = pathlib.Path(exp_cmd['host_probe_dir'])
        self.assertFalse(
            (pathlib.Path(cmd_root) / 'qualification').exists())
        timeout_snap = self.snapshot_tree(
            str(cmd_probe_dir / 'timeout-probe'))
        rc, out = run_cmd_qualify(cmd_launch({}))
        self.assertEqual(rc, 0, out)
        self.assertIn('gate_passed=true', out)
        self.assertEqual(
            self.snapshot_tree(
                str(pathlib.Path(str(cmd_probe_dir) + '.refused') /
                    'archive-0001' / 'probe' / 'timeout-probe')),
            timeout_snap)
        self.assertTrue(list(
            (pathlib.Path(cmd_root) / 'qualification').glob(
                'host-qualification-*.txt')))

        # Completed negative timeout failure publishes failed receipt and blocks retry.
        blocked_root = self.new_root('timeout-cmd-blocked')
        self.create_campaign(blocked_root, captures=captures, prefix_end=1)
        exp_blk, ext_blk = self.host_expectations_for(
            blocked_root, 'timeout-cmd-blocked', event)
        base_blk = self.fake_probe_launch([])

        def blk_launch(change):
            def launch(argv, attempt_dir, env, timeout):
                child = base_blk(argv, attempt_dir, env, timeout)
                if len(argv) == 3 and argv[1] == '-c' and \
                        argv[2] == 'sleep 30':
                    child.update(change)
                return child
            return launch

        def run_blk(launch):
            with self.synthetic_locks(), \
                    mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                    mock.patch.object(self.pilot, 'PROC_ROOT',
                                      str(self.host_proc)), \
                    mock.patch.object(
                        self.pilot, '_current_qualification_expectations',
                        return_value=exp_blk), \
                    mock.patch.object(self.pilot, '_run_process',
                                      side_effect=ext_blk.run), \
                    mock.patch.object(self.pilot, '_launch_child',
                                      side_effect=launch):
                return self.pilot.command_qualify_host(blocked_root, {})

        with self.assertRaises(self.pilot.PilotError) as cm:
            run_blk(blk_launch(
                {'timed_out': False, 'signaled': False, 'exit_status': 0}))
        self.assertEqual(cm.exception.code, 'qualification_failed')
        blocked_dir = pathlib.Path(exp_blk['host_probe_dir'])
        self.assertIn('outcome=failed', (blocked_dir / 'result.txt').read_text())
        blocked_snap = self.snapshot_tree(str(blocked_dir))
        receipts = list(
            (pathlib.Path(blocked_root) / 'qualification').glob(
                'host-qualification-*.txt'))
        self.assertEqual(len(receipts), 1)
        self.assertIn('outcome=failed', receipts[0].read_text())
        with self.assertRaises(self.pilot.PilotError) as cm:
            run_blk(blk_launch({}))
        self.assertEqual(cm.exception.code, 'host_probe_exists')
        self.assertEqual(self.snapshot_tree(str(blocked_dir)), blocked_snap)
        self.assertFalse(
            (pathlib.Path(str(blocked_dir) + '.refused')).exists())

        # Genuine timeout-probe interruption publishes incomplete receipt.
        interrupt_root = self.new_root('timeout-cmd-interrupt')
        self.create_campaign(interrupt_root, captures=captures, prefix_end=1)
        exp_int, ext_int = self.host_expectations_for(
            interrupt_root, 'timeout-cmd-interrupt', event)
        base_int = self.fake_probe_launch([])

        def int_launch(argv, attempt_dir, env, timeout):
            child = base_int(argv, attempt_dir, env, timeout)
            if len(argv) == 3 and argv[1] == '-c' and argv[2] == 'sleep 30':
                child.update({'timed_out': False, 'signaled': False,
                              'exit_status': -15})
            return child
        with self.synthetic_locks(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT',
                                  str(self.host_proc)), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp_int), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext_int.run), \
                mock.patch.object(self.pilot, '_launch_child',
                                  side_effect=int_launch):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_qualify_host(interrupt_root, {})
        self.assertEqual(cm.exception.code, 'qualification_failed')
        int_dir = pathlib.Path(exp_int['host_probe_dir'])
        self.assertIn('outcome=incomplete', (int_dir / 'result.txt').read_text())
        int_receipts = list(
            (pathlib.Path(interrupt_root) / 'qualification').glob(
                'host-qualification-*.txt'))
        self.assertEqual(len(int_receipts), 1)
        self.assertIn('outcome=incomplete', int_receipts[0].read_text())

        malformed_cmd_cases = (
            ('terminated-with-survivors', {
                'state': 'terminated', 'reused_numeric_pid': False,
                'survivors': [valid_member]}),
            ('malformed-survivor', {
                'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{}]}),
            ('incomplete-member', {
                'state': 'survivor', 'reused_numeric_pid': False,
                'survivors': [{'pid': 2147480001,
                               'role': 'member'}]}),
        )
        for label, bad_gt in malformed_cmd_cases:
            bad_root = self.new_root('timeout-cmd-bad-' + label)
            self.create_campaign(bad_root, captures=captures, prefix_end=1)
            exp_bad, ext_bad = self.host_expectations_for(
                bad_root, 'timeout-cmd-bad-' + label, event)
            base_bad = self.fake_probe_launch([])

            def bad_launch(change, base=base_bad):
                def launch(argv, attempt_dir, env, timeout):
                    child = base(argv, attempt_dir, env, timeout)
                    if len(argv) == 3 and argv[1] == '-c' and \
                            argv[2] == 'sleep 30':
                        child.update(change)
                    return child
                return launch

            def run_bad(launch, root=bad_root, exp=exp_bad, ext=ext_bad):
                with self.synthetic_locks(), \
                        mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                        mock.patch.object(self.pilot, 'PROC_ROOT',
                                          str(self.host_proc)), \
                        mock.patch.object(
                            self.pilot, '_current_qualification_expectations',
                            return_value=exp), \
                        mock.patch.object(self.pilot, '_run_process',
                                          side_effect=ext.run), \
                        mock.patch.object(self.pilot, '_launch_child',
                                          side_effect=launch):
                    return self.capture_stdout(
                        self.pilot.command_qualify_host, root, {})

            with self.assertRaises(self.pilot.PilotError) as cm:
                run_bad(bad_launch({'group_termination': bad_gt}))
            self.assertEqual(cm.exception.code,
                             'host_timeout_probe_state_indeterminate')
            bad_dir = pathlib.Path(exp_bad['host_probe_dir'])
            self.assertFalse(
                (pathlib.Path(bad_root) / 'qualification').exists())
            self.assertTrue((bad_dir / 'refusal.txt').is_file())
            self.assertFalse((bad_dir / 'result.txt').exists())
            self.assertFalse(
                (bad_dir / 'timeout-probe' / 'timeout.txt').exists())
            timeout_snap_bad = self.snapshot_tree(
                str(bad_dir / 'timeout-probe'))
            rc, out = run_bad(bad_launch({}))
            self.assertEqual(rc, 0, out)
            self.assertIn('gate_passed=true', out)
            self.assertEqual(
                self.snapshot_tree(
                    str(pathlib.Path(str(bad_dir) + '.refused') /
                        'archive-0001' / 'probe' / 'timeout-probe')),
                timeout_snap_bad)
            receipts_bad = list(
                (pathlib.Path(bad_root) / 'qualification').glob(
                    'host-qualification-*.txt'))
            self.assertEqual(len(receipts_bad), 1)
            self.assertIn('outcome=success', receipts_bad[0].read_text())

    def _make_ext_no_stacks(self, event):
        ext = FakeExternal(self.root)
        ext.perf_header, ext.perf_script, ext.perf_raw = \
            self.synthetic_perf_outputs(
                event, self.fake_sh_build_id, no_stacks=True)
        return ext

    def test_u2_lifecycle_prerequisite_guard_controls(self):
        refusal_code = self.pilot.PROCESS_LIFECYCLE_UNSUPPORTED
        guard = self.pilot._require_process_lifecycle_prerequisites
        guard()

        def check_guard_refusal(reason):
            with self.assertRaises(self.pilot.PilotError) as cm:
                guard()
            self.assertEqual(cm.exception.exit_class, 3)
            self.assertEqual(cm.exception.code, refusal_code)
            self.assertEqual(cm.exception.details.get('reason'), reason)

        with mock.patch.object(self.pilot.sys, 'platform', 'darwin'):
            check_guard_refusal('platform_unsupported')
        with mock.patch.object(self.pilot.os, 'killpg', None):
            check_guard_refusal('signalling_primitives_missing')
        with mock.patch.object(self.pilot.signal, 'SIGKILL', None):
            check_guard_refusal('signalling_primitives_missing')

        no_self = self.new_root('guard-no-self')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(no_self)):
            check_guard_refusal('proc_metadata_unavailable')

        malformed = self._write_proc_root('guard-proc-malformed', [])
        (malformed / 'self' / 'status').write_text(
            f'Name:\tpython3\nPid:\t{os.getpid()}\n')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(malformed)):
            check_guard_refusal('proc_metadata_malformed')
        write_synthetic_self_proc(malformed, pid=os.getpid() + 1)
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(malformed)):
            check_guard_refusal('proc_metadata_malformed')
        write_synthetic_self_proc(malformed)
        (malformed / 'self' / 'stat').write_text('malformed\n')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(malformed)):
            check_guard_refusal('proc_metadata_malformed')

        with mock.patch.object(
                self.pilot.signal, 'getsignal',
                return_value=self.pilot.signal.SIG_IGN) as getsignal, \
                mock.patch.object(self.pilot.signal, 'signal') as setsignal:
            check_guard_refusal('sigchld_ignored')
            setsignal.assert_not_called()
        with mock.patch.object(
                self.pilot.signal, 'getsignal',
                return_value=lambda *_: None):
            check_guard_refusal('sigchld_handler_unexpected')
        with mock.patch.object(
                self.pilot.signal, 'getsignal', return_value=None):
            check_guard_refusal('sigchld_handler_unexpected')
        with mock.patch.object(
                self.pilot.signal, 'getsignal',
                side_effect=OSError('synthetic getsignal failure')):
            check_guard_refusal('sigchld_disposition_unavailable')

        bits = 1 << (int(self.pilot.signal.SIGCHLD) - 1)
        status_root = self._write_proc_root('guard-proc-status-bits', [])
        write_synthetic_self_proc(status_root, sig_ign=f'{bits:016x}')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(status_root)):
            check_guard_refusal('sigchld_status_ignored')
        write_synthetic_self_proc(status_root, sig_cgt=f'{bits:016x}')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(status_root)):
            check_guard_refusal('sigchld_status_caught')
        write_synthetic_self_proc(status_root, threads='2')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(status_root)):
            check_guard_refusal('threads_unsupported')
        write_synthetic_self_proc(status_root, threads='0')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(status_root)):
            check_guard_refusal('proc_metadata_malformed')

        def raise_guard(*_args, **_kwargs):
            raise self.pilot.PilotError(
                3, refusal_code, details={'reason': 'platform_unsupported'})

        refused_attempt = pathlib.Path(self.new_root('guard-spawn-refused'))
        with mock.patch.object(
                self.pilot, '_require_process_lifecycle_prerequisites',
                side_effect=raise_guard), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  side_effect=AssertionError('must not spawn')), \
                mock.patch.object(self.pilot.subprocess, 'run',
                                  side_effect=AssertionError('must not run')):
            for invoke in (
                    lambda: self.pilot._run_process(['synthetic-helper']),
                    lambda: self.pilot._run_parser_argv(['synthetic-parser']),
                    lambda: self.pilot._launch_child(
                        ['synthetic-child'], str(refused_attempt),
                        {'PATH': '/usr/bin:/bin'}, 5),
                    lambda: self.pilot._spawn_child_process(
                        ['synthetic-child'], str(refused_attempt),
                        {'PATH': '/usr/bin:/bin'}, 5)):
                with self.assertRaises(self.pilot.PilotError) as cm:
                    invoke()
                self.assertEqual(cm.exception.exit_class, 3)
                self.assertEqual(cm.exception.code, refusal_code)
        self.assertEqual(list(refused_attempt.iterdir()), [])

        verify_root = str(self.root / 'guard-verify-refused')
        self.assertFalse(os.path.exists(verify_root))
        with mock.patch.object(
                self.pilot, '_require_process_lifecycle_prerequisites',
                side_effect=raise_guard), \
                mock.patch.object(
                    self.pilot, '_collect_project_source_hashes',
                    side_effect=AssertionError('guard must precede verify work')):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot.command_verify(verify_root, str(self.project_root))
        self.assertEqual(cm.exception.code, refusal_code)
        self.assertFalse(os.path.exists(verify_root))

        with mock.patch.object(
                self.pilot, '_verify_child_group_termination',
                side_effect=AssertionError('direct helpers must not group scan')), \
                mock.patch.object(
                    self.pilot.subprocess, 'run',
                    return_value=subprocess.CompletedProcess(
                        ['synthetic'], 0, 'out\n', 'err\n')):
            self.assertEqual(
                self.pilot._run_process(['synthetic']).returncode, 0)
            self.assertEqual(
                self.pilot._run_parser_argv(['synthetic-parser']),
                (0, 'out\n', 'err\n'))

        authority_root = self.new_root('guard-authority-only')
        with self.build_patches():
            self.assertEqual(
                self.pilot.command_verify(
                    authority_root, str(self.project_root)), 0)
        with mock.patch.object(
                self.pilot, '_require_process_lifecycle_prerequisites',
                side_effect=raise_guard):
            self.assertEqual(self.pilot.command_preregister(
                authority_root, 1, None,
                ('measurement_invalid', 'attempt_incomplete')), 0)
            self.assertEqual(
                self.pilot.command_approve(authority_root, 1), 0)
            rc, out = self.capture_stdout(
                self.pilot.command_status, authority_root,
                {'observation_file': None})
        self.assertEqual(rc, 0, out)

    def test_child_identity_group_termination_and_signal_evidence(self):
        class FakeProc:
            def __init__(self, pid, script, on_wait=None):
                self.pid = pid
                self._script = list(script)
                self.returncode = None
                self._on_wait = on_wait
                self.wait_calls = []

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                item = self._script.pop(0)
                if isinstance(item, BaseException):
                    raise item
                self.returncode = item
                if self._on_wait is not None:
                    self._on_wait(item)
                return item

        # Identity captured before reap and retained after /proc disappearance.
        retain_proc = self._write_proc_root(
            'identity-retain-proc',
            [{'pid': 9001, 'ppid': 0, 'cmdline': ['synthetic'],
              'start_time': '111'}])
        attempt = pathlib.Path(self.root) / 'identity-retain-attempt'
        attempt.mkdir()
        pid_dir = retain_proc / '9001'
        proc = FakeProc(9001, [0],
                        on_wait=lambda _rc: shutil.rmtree(str(pid_dir)))
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(retain_proc)), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  return_value=proc):
            child = self.pilot._spawn_child_process(
                ['synthetic'], str(attempt), {'PATH': '/usr/bin:/bin'}, 5)
        self.assertTrue(child['identity_verified'])
        self.assertEqual(child['start_time'], '111')
        self.assertEqual(child['pgid'], 9001)
        self.assertEqual(child['sid'], 9001)
        self.assertFalse(child['signaled'])
        self.assertFalse(child['signal_attempted'])

        # Unavailable initial identity: ordinary execution still succeeds.
        empty_proc = self._write_proc_root('identity-empty-proc', [])
        attempt2 = pathlib.Path(self.root) / 'identity-unavailable-attempt'
        attempt2.mkdir()
        proc2 = FakeProc(9002, [0])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(empty_proc)), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  return_value=proc2):
            child2 = self.pilot._spawn_child_process(
                ['synthetic'], str(attempt2), {'PATH': '/usr/bin:/bin'}, 5)
        self.assertFalse(child2['identity_verified'])
        self.assertEqual(child2['identity_error'], 'child_identity_unavailable')
        self.assertEqual(child2['start_time'], 'unknown')

        # Incorrect PGID/SID relation: timeout must fail closed without signal.
        mismatch_proc = self._write_proc_root(
            'identity-mismatch-proc',
            [{'pid': 9003, 'ppid': 0, 'pgrp': 9003, 'session': 9999,
              'cmdline': ['synthetic'], 'start_time': '222'}])
        attempt3 = pathlib.Path(self.root) / 'identity-mismatch-attempt'
        attempt3.mkdir()
        proc3 = FakeProc(9003, [subprocess.TimeoutExpired(['x'], 1)])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(mismatch_proc)), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  return_value=proc3), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._spawn_child_process(
                    ['synthetic'], str(attempt3),
                    {'PATH': '/usr/bin:/bin'}, 1)
        self.assertEqual(cm.exception.code,
                         'child_identity_indeterminate_no_signal')
        killpg.assert_not_called()

        # Pre-signal identity verification using preserved identity.
        signal_proc = self._write_proc_root(
            'signal-identity-proc',
            [{'pid': 9005, 'ppid': 0, 'pgrp': 9005, 'session': 9005,
              'cmdline': ['synthetic'], 'start_time': '500'}])
        stat_path = pathlib.Path(signal_proc) / '9005' / 'stat'
        proc5 = types.SimpleNamespace(pid=9005, returncode=None)
        identity5 = {'pid': 9005, 'pgid': 9005, 'sid': 9005,
                     'start_time': '500'}
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(signal_proc)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            self.assertTrue(self.pilot._signal_verified_child_group(
                proc5, signal.SIGTERM, identity5))
            killpg.assert_called_once_with(9005, signal.SIGTERM)
        stat_path.write_text(
            '9005 (comm) S 0 9005 9005 ' + ' '.join(['0'] * 15) +
            ' 501\n')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(signal_proc)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc5, signal.SIGTERM, identity5)
        self.assertEqual(cm.exception.code, 'child_identity_changed_no_signal')
        killpg.assert_not_called()
        stat_path.write_text(
            '9005 (comm) S 0 9005 9006 ' + ' '.join(['0'] * 15) +
            ' 500\n')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(signal_proc)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc5, signal.SIGTERM, identity5)
        self.assertEqual(
            cm.exception.code, 'child_group_identity_indeterminate_no_signal')
        killpg.assert_not_called()
        stat_path.unlink()
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(signal_proc)), \
                mock.patch.object(self.pilot.os, 'killpg') as killpg:
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._signal_verified_child_group(
                    proc5, signal.SIGTERM, identity5)
        self.assertEqual(cm.exception.code,
                         'child_identity_indeterminate_no_signal')
        killpg.assert_not_called()

        # ProcessLookupError is not signal proof.
        lookup_proc = self._write_proc_root(
            'signal-lookup-proc',
            [{'pid': 9006, 'ppid': 0, 'pgrp': 9006, 'session': 9006,
              'cmdline': ['synthetic'], 'start_time': '600'}])
        attempt6 = pathlib.Path(self.root) / 'signal-lookup-attempt'
        attempt6.mkdir()
        proc6 = FakeProc(
            9006, [subprocess.TimeoutExpired(['x'], 1), -15])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(lookup_proc)), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  return_value=proc6), \
                mock.patch.object(self.pilot.os, 'killpg',
                                  side_effect=ProcessLookupError) as killpg:
            child6 = self.pilot._spawn_child_process(
                ['synthetic'], str(attempt6), {'PATH': '/usr/bin:/bin'}, 1)
        self.assertTrue(child6['timed_out'])
        self.assertTrue(child6['signal_attempted'])
        self.assertFalse(child6['signal_verified'])
        self.assertFalse(child6['signaled'])
        self.assertEqual(child6['signal_outcome'], 'term_not_found')
        killpg.assert_called_once_with(9006, signal.SIGTERM)

        # Group termination classification: survivor, unrelated, reused PID.
        group_proc = self._write_proc_root(
            'group-term-proc',
            [{'pid': 9102, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['sleep', '30'], 'start_time': '702'},
             {'pid': 9103, 'ppid': 0, 'cmdline': ['unrelated'],
              'start_time': '703'}])
        identity = {'pid': 9101, 'pgid': 9101, 'sid': 9101,
                    'start_time': '700'}
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(group_proc)):
            survivor = self.pilot._verify_child_group_termination(identity)
            self.assertEqual(survivor['state'], 'survivor')
            self.assertEqual(survivor['survivors'][0]['pid'], 9102)
        clean_proc = self._write_proc_root(
            'group-term-clean-proc',
            [{'pid': 9103, 'ppid': 0, 'cmdline': ['unrelated'],
              'start_time': '703'}])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(clean_proc)):
            terminated = self.pilot._verify_child_group_termination(identity)
            self.assertEqual(terminated['state'], 'terminated')
            self.assertFalse(terminated['reused_numeric_pid'])
        reuse_proc = self._write_proc_root(
            'group-term-reuse-proc',
            [{'pid': 9101, 'ppid': 0, 'cmdline': ['unrelated-reused-pid'],
              'start_time': '999'}])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(reuse_proc)):
            reused = self.pilot._verify_child_group_termination(identity)
            self.assertEqual(reused['state'], 'terminated')
            self.assertTrue(reused['reused_numeric_pid'])
        malformed_proc = self._write_proc_root(
            'group-term-malformed-proc',
            [{'pid': 9999, 'ppid': 0, 'cmdline': ['unrelated'],
              'start_time': '0'}])
        (pathlib.Path(malformed_proc) / '9999' / 'stat').write_text(
            '9999 (comm)\n')
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(malformed_proc)):
            indeterminate = self.pilot._verify_child_group_termination(
                identity)
            self.assertEqual(indeterminate['state'], 'indeterminate')

        # Integrated production path: Popen -> _spawn_child_process ->
        # synthetic /proc identity -> signal verification -> group scan ->
        # timeout qualification success.
        root = self.new_root('timeout-integrated')
        authority = self.create_campaign(
            root, captures=['seq=01 kind=legacy mode=timing'], prefix_end=1)
        event = 'synthetic-event'
        exp, ext = self.host_expectations_for(
            root, 'timeout-integrated-prod', event)
        proc_root = self._write_proc_root('proc-timeout-integrated', [])
        signals = []

        def make_proc_dir(pid, pgrp, sid, start, argv):
            d = pathlib.Path(proc_root) / str(pid)
            d.mkdir()
            stat_fields = ['S', '0', str(pgrp), str(sid)] + \
                ['0'] * 15 + [start]
            (d / 'stat').write_text(
                f'{pid} (comm) ' + ' '.join(stat_fields) + '\n')
            (d / 'cmdline').write_bytes(
                b'\x00'.join(a.encode('utf-8') for a in argv) + b'\x00')

        class IntegratedProc:
            def __init__(self, pid, script, pid_dir):
                self.pid = pid
                self._script = list(script)
                self.returncode = None
                self._pid_dir = pid_dir

            def wait(self, timeout=None):
                item = self._script.pop(0)
                if isinstance(item, BaseException):
                    raise item
                self.returncode = item
                if self._pid_dir and self._pid_dir.exists():
                    shutil.rmtree(str(self._pid_dir))
                return item

        orig_popen = subprocess.Popen

        def popen(argv, **kwargs):
            if len(argv) >= 3 and argv[1] == '-c' and argv[2] == 'sleep 30':
                pid = 8002
                make_proc_dir(pid, pid, pid, '202', list(argv))
                return IntegratedProc(
                    pid, [subprocess.TimeoutExpired(argv, 1), -15],
                    pathlib.Path(proc_root) / str(pid))
            if any(str(arg).endswith('host-probe.perf.data')
                   for arg in argv):
                pid = 8001
                for idx, arg in enumerate(argv[:-1]):
                    if arg == '-o':
                        pathlib.Path(argv[idx + 1]).write_bytes(
                            b'SYNTHETIC_PERFDATA')
                make_proc_dir(pid, pid, pid, '101', list(argv))
                return IntegratedProc(
                    pid, [0], pathlib.Path(proc_root) / str(pid))
            return orig_popen(argv, **kwargs)

        def killpg(pgid, sig):
            signals.append((pgid, sig))
            d = pathlib.Path(proc_root) / str(pgid)
            if d.exists():
                shutil.rmtree(str(d))
        with self.synthetic_locks(), \
                mock.patch.object(self.pilot, 'PROFILE_EVENT', event), \
                mock.patch.object(self.pilot, 'PROC_ROOT', str(proc_root)), \
                mock.patch.object(self.pilot.subprocess, 'Popen',
                                  side_effect=popen), \
                mock.patch.object(self.pilot.os, 'killpg',
                                  side_effect=killpg), \
                mock.patch.object(
                    self.pilot, '_current_qualification_expectations',
                    return_value=exp), \
                mock.patch.object(self.pilot, '_run_process',
                                  side_effect=ext.run):
            rc, out = self.capture_stdout(
                self.pilot.command_qualify_host, root, {})
        self.assertEqual(rc, 0, out)
        self.assertIn('gate_passed=true', out)
        self.assertEqual(signals, [(8002, signal.SIGTERM)])
        timeout_dir = pathlib.Path(
            exp['host_probe_dir']) / 'timeout-probe'
        self.assertIn('timeout_group_kill=pass',
                      (timeout_dir / 'timeout.txt').read_text())
        receipts = list(
            (pathlib.Path(root) / 'qualification').glob(
                'host-qualification-*.txt'))
        self.assertEqual(len(receipts), 1)
        self.assertIn('outcome=success', receipts[0].read_text())

        # A surviving timeout-probe process remains quiescence-relevant.
        qroot = self.new_root('quiescence-timeout-survivor')
        probe_fd = qroot + '.qualification-probe/host/timeout-probe/' \
                           'stdout.log'
        qproc = self._write_proc_root(
            'proc-quiescence-timeout-survivor',
            [{'pid': 9200, 'ppid': 0,
              'cmdline': ['/bin/sh', '-c', 'sleep 30'],
              'exe': '/bin/sh', 'start_time': '800',
              'fds': {3: probe_fd}}])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(qproc)):
            with self.assertRaises(self.pilot.PilotError) as cm:
                self.pilot._build_quiescence_observation(qroot)
        self.assertEqual(cm.exception.code, 'host_not_quiescent')

    def test_verify_child_group_termination_producer_branches(self):
        identity = {'pid': 9101, 'pgid': 9101, 'sid': 9101,
                    'start_time': '700'}

        ambiguous_proc = self._write_proc_root(
            'verifier-ambiguous-proc',
            [{'pid': 9101, 'ppid': 0, 'cmdline': ['reused-leader'],
              'start_time': '999'},
             {'pid': 9102, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['member'], 'start_time': '703'}])
        with mock.patch.object(
                self.pilot, 'PROC_ROOT', str(ambiguous_proc)):
            ambiguous = self.pilot._verify_child_group_termination(identity)
        self.assertEqual(ambiguous, {
            'state': 'indeterminate',
            'reason': 'numeric_identity_reused_membership_ambiguous',
            'reused_numeric_pid': True})

        with mock.patch.object(
                self.pilot, 'PROC_ROOT', str(ambiguous_proc)), \
                mock.patch.object(
                    self.pilot.os, 'listdir',
                    side_effect=PermissionError('synthetic namespace denial')):
            unreadable = self.pilot._verify_child_group_termination(identity)
        self.assertEqual(unreadable, {
            'state': 'indeterminate',
            'reason': 'process_namespace_unreadable'})

        for state in ('Z', 'X', 'x'):
            dead_proc = self._write_proc_root(
                'verifier-nonlive-' + state,
                [{'pid': 9101, 'ppid': 0, 'cmdline': ['leader'],
                  'start_time': '700', 'state': state},
                 {'pid': 9103, 'ppid': 0, 'cmdline': ['unrelated'],
                  'start_time': '704'}])
            with mock.patch.object(self.pilot, 'PROC_ROOT', str(dead_proc)):
                dead = self.pilot._verify_child_group_termination(identity)
            self.assertEqual(dead, {
                'state': 'terminated', 'reused_numeric_pid': False})

        mixed_proc = self._write_proc_root(
            'verifier-nonlive-mixed-proc',
            [{'pid': 9101, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['leader'], 'start_time': '700', 'state': 'Z'},
             {'pid': 9104, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['dead-x'], 'start_time': '701', 'state': 'X'},
             {'pid': 9105, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['dead-lower-x'], 'start_time': '702',
              'state': 'x'},
             {'pid': 9102, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['live-member'], 'start_time': '703',
              'state': 'S'}])
        with mock.patch.object(
                self.pilot, 'PROC_ROOT', str(mixed_proc)):
            mixed = self.pilot._verify_child_group_termination(identity)
        self.assertEqual(mixed, {
            'state': 'survivor',
            'survivors': [{'pid': 9102, 'role': 'member', 'pgrp': 9101,
                           'session': 9101, 'start_time': '703'}],
            'reused_numeric_pid': False})

        leader_proc = self._write_proc_root(
            'verifier-leader-survivor-proc',
            [{'pid': 9101, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['leader-live'], 'start_time': '700',
              'state': 'S'}])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(leader_proc)):
            leader_survivor = self.pilot._verify_child_group_termination(
                identity)
        self.assertEqual(leader_survivor, {
            'state': 'survivor',
            'survivors': [{'pid': 9101, 'role': 'leader',
                           'start_time': '700'}],
            'reused_numeric_pid': False})

        member_proc = self._write_proc_root(
            'verifier-member-survivor-proc',
            [{'pid': 9102, 'ppid': 0, 'pgrp': 9101, 'session': 9101,
              'cmdline': ['member-live'], 'start_time': '703',
              'state': 'S'}])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(member_proc)):
            member_survivor = self.pilot._verify_child_group_termination(
                identity)

        clean_proc = self._write_proc_root(
            'verifier-terminated-proc',
            [{'pid': 9103, 'ppid': 0, 'cmdline': ['unrelated'],
              'start_time': '704'}])
        with mock.patch.object(self.pilot, 'PROC_ROOT', str(clean_proc)):
            terminated = self.pilot._verify_child_group_termination(identity)
        self.assertEqual(terminated, {
            'state': 'terminated', 'reused_numeric_pid': False})

        producer_cases = (
            ('terminated', terminated, 'success'),
            ('member-survivor', member_survivor, 'failed'),
            ('leader-survivor', leader_survivor, 'failed'),
            ('ambiguous', ambiguous, 'refusal'),
        )
        for label, verification, expected in producer_cases:
            root = self.new_root('producer-consumer-' + label)
            authority = self.create_campaign(
                root, captures=['seq=01 kind=legacy mode=timing'],
                prefix_end=1)
            exp, ext = self.host_expectations_for(
                root, 'producer-consumer-' + label, 'synthetic-event')
            base = self.fake_probe_launch([])

            def launch(argv, attempt_dir, env, timeout, gt=verification):
                child = base(argv, attempt_dir, env, timeout)
                if len(argv) == 3 and argv[1] == '-c' and \
                        argv[2] == 'sleep 30':
                    child.update({
                        'pid': 9101, 'pgid': 9101, 'sid': 9101,
                        'start_time': '700', 'group_termination': gt})
                return child

            pdir = pathlib.Path(exp['host_probe_dir'])
            if expected == 'refusal':
                with self.assertRaises(self.pilot.PilotError) as cm:
                    self.run_host_probe_direct(
                        root, authority, exp, launch, ext,
                        event='synthetic-event')
                self.assertEqual(
                    cm.exception.code,
                    'host_timeout_probe_state_indeterminate')
                self.assertFalse((pdir / 'result.txt').exists())
                self.assertIn(
                    'schema=gb-scaling-pilot-probe-refusal-v1',
                    (pdir / 'refusal.txt').read_text())
                self.assertFalse(
                    (pdir / 'timeout-probe' / 'timeout.txt').exists())
            else:
                res = self.run_host_probe_direct(
                    root, authority, exp, launch, ext,
                    event='synthetic-event')
                self.assertEqual(res['outcome'], expected)
                result_text = (pdir / 'result.txt').read_text()
                if expected == 'success':
                    self.assertIn('outcome=success', result_text)
                else:
                    self.assertIn('reason=timeout_group_kill_failed',
                                  result_text)
                    self.assertFalse(
                        (pdir / 'timeout-probe' / 'timeout.txt').exists())

    def snapshot_tree(self, root):
        root = str(root)
        out = {}
        for dp, dns, fns in os.walk(root):
            for name in sorted(dns + fns):
                p = os.path.join(dp, name)
                rel = os.path.relpath(p, root)
                if os.path.isdir(p) and not os.path.islink(p):
                    out[rel + '/'] = None
                elif os.path.isfile(p) and not os.path.islink(p):
                    with open(p, 'rb') as f:
                        out[rel] = hashlib.sha256(f.read()).hexdigest()
                else:
                    out[rel] = 'special'
        return out


if __name__ == '__main__':
    unittest.main()
