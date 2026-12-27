#!/usr/bin/env python3
import base64
import hashlib
import json
import os
import pwd
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import types

OPERATIONAL_FILES = ('run-pilot.sh', 'pilot.py', 'evidence.py', 'profile_parser.py')
ALLOWED_TOP_DIRS = {'tests'}
ALLOWED_DOCUMENTATION_FILES = frozenset({'README.md'})
PERF_BIN = 'perf'
PROFILE_EVENT = 'pending-maintainer'
PROFILE_FREQ = '4000'
PROFILE_FITS = 30
DEFAULT_ROWS = (1536, 6144, 24576, 49152)
DEFAULT_PROFILES = ('A', 'C')
TIMEOUT_SECONDS = 1800
MAX_WORK = 4294967296
FIXTURE_F32_SHA256 = 'f815ccc2cd8542edddd19a1d057fb1dea03fd0fcf80925916003d23c5bd30260'
FIXTURE_F64_SHA256 = '1c4357e1e1aadc7c4799d6d8cb118b0bd810787dbe3beb647325517926a60f8b'
QUIESCENCE_SCHEMA = 'gb-scaling-pilot-quiescence-v1'
TERMINATION_GRACE_SECONDS = 10
PROCESS_LIFECYCLE_UNSUPPORTED = 'process_lifecycle_prerequisites_unsupported'
PROC_ROOT = '/proc'
HOST_PROBE_SCRIPT = 'i=0; while [ $i -lt 400000 ]; do i=$((i+1)); done'
BUILD_METADATA_SCHEMA = 'gb-scaling-pilot-candidate-build-v1'
VALIDATOR_IDENTITY = 'seqvex-pilot-capture-validator-v1'

_EV = None
_PP = None
_BOOT = None
_LOADED_MODULE_PATHS = {}
_DEFAULT_CAPTURES_BASE = [
    'kind=legacy mode=timing',
    'kind=legacy mode=memory',
    'kind=timing block=1 rows=1536 profile=A',
    'kind=timing block=1 rows=1536 profile=C',
    'kind=timing block=1 rows=6144 profile=A',
    'kind=timing block=1 rows=6144 profile=C',
    'kind=timing block=1 rows=24576 profile=A',
    'kind=timing block=1 rows=24576 profile=C',
    'kind=timing block=1 rows=49152 profile=A',
    'kind=timing block=1 rows=49152 profile=C',
    'kind=timing block=2 rows=49152 profile=C',
    'kind=timing block=2 rows=49152 profile=A',
    'kind=timing block=2 rows=24576 profile=C',
    'kind=timing block=2 rows=24576 profile=A',
    'kind=timing block=2 rows=6144 profile=C',
    'kind=timing block=2 rows=6144 profile=A',
    'kind=timing block=2 rows=1536 profile=C',
    'kind=timing block=2 rows=1536 profile=A',
    'kind=timing block=3 rows=6144 profile=A',
    'kind=timing block=3 rows=6144 profile=C',
    'kind=timing block=3 rows=24576 profile=A',
    'kind=timing block=3 rows=24576 profile=C',
    'kind=timing block=3 rows=49152 profile=A',
    'kind=timing block=3 rows=49152 profile=C',
    'kind=timing block=3 rows=1536 profile=A',
    'kind=timing block=3 rows=1536 profile=C',
]
for _rows in DEFAULT_ROWS:
    for _profile in DEFAULT_PROFILES:
        for _rep in (1, 2):
            _DEFAULT_CAPTURES_BASE.append(
                f'kind=memory rep={_rep} rows={_rows} profile={_profile}')
for _rows in (1536, 49152):
    for _profile in DEFAULT_PROFILES:
        _DEFAULT_CAPTURES_BASE.append(
            f'kind=profile rows={_rows} profile={_profile} fits={PROFILE_FITS}')
for _rows in (1536, 49152):
    for _profile in DEFAULT_PROFILES:
        _DEFAULT_CAPTURES_BASE.append(
            f'kind=replay rows={_rows} profile={_profile}')
del _rows, _profile, _rep


class PilotError(Exception):
    def __init__(self, exit_class, code, message='', details=None):
        super().__init__(f'{code}: {message}' if message else code)
        self.exit_class = exit_class
        self.code = code
        self.message = message
        self.details = details or {}
        self.kind = 'pilot'


class BootstrapError(PilotError):
    def __init__(self, code, message='', details=None):
        super().__init__(4, code, message, details)


def _now_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def _check_value(value, label):
    return _EV._check_value(value, label)


def _require_seq_id(seq_id):
    return _EV.require_seq_id(seq_id)


def _safe_scalar(value):
    if isinstance(value, str):
        return repr(value[:160])
    return 'type=' + type(value).__name__


def _safe_message(text):
    if not isinstance(text, str):
        return _safe_scalar(text)
    return repr(text[:240])


def _emit(mapping):
    for key in sorted(mapping):
        value = mapping[key]
        if isinstance(value, bool):
            rendered = 'true' if value else 'false'
        elif value is None:
            rendered = ''
        elif isinstance(value, int):
            if abs(value) > 10 ** 18:
                rendered = 'type=int'
            else:
                rendered = str(value)
        elif isinstance(value, (list, tuple)):
            rendered = ','.join(_safe_scalar(v) for v in value)
        else:
            rendered = str(value).replace('\n', ' ').replace('\r', ' ')
        sys.stdout.write(f'{key}={rendered}\n')
    sys.stdout.flush()


def _read_regular_nofollow(path, label='file'):
    try:
        lst = os.lstat(path)
    except OSError as exc:
        raise PilotError(4, 'file_unreadable', label, {'path': path})
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise PilotError(4, 'file_unsupported_object', label, {'path': path})
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise PilotError(4, 'file_open_failed', label, {'path': path})
    try:
        fst = os.fstat(fd)
        if fst.st_dev != lst.st_dev or fst.st_ino != lst.st_ino or \
                not stat.S_ISREG(fst.st_mode):
            raise PilotError(4, 'file_identity_changed', label, {'path': path})
        chunks = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        return b''.join(chunks)
    except PilotError:
        raise
    except OSError as exc:
        raise PilotError(4, 'file_read_failed', label, {'path': path})
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _load_module(name, path, data):
    existing = sys.modules.get(name)
    if existing is not None:
        owner = _LOADED_MODULE_PATHS.get(name)
        if owner is None or getattr(existing, '__file__', None) != owner:
            raise BootstrapError('module_origin_conflict', name,
                                 {'path': path})
    module = types.ModuleType(name)
    module.__file__ = path
    module.__loader__ = None
    module.__spec__ = None
    module.__cached__ = None
    module.__package__ = ''
    try:
        code = compile(data, path, 'exec', dont_inherit=True)
    except (SyntaxError, ValueError) as exc:
        raise BootstrapError('source_compile_failed', name,
                             {'path': path, 'type': type(exc).__name__})
    try:
        exec(code, module.__dict__)
    except Exception as exc:
        raise BootstrapError('source_execution_failed', name,
                             {'path': path, 'type': type(exc).__name__})
    sys.modules[name] = module
    _LOADED_MODULE_PATHS[name] = path
    return module


def load_operational_sources(operational_dir, expected_bundle_sha=None):
    global _EV, _PP, _BOOT
    if not isinstance(operational_dir, str) or not os.path.isabs(operational_dir):
        raise BootstrapError('operational_dir_invalid')
    base = os.path.normpath(operational_dir)
    try:
        base_lst = os.lstat(base)
    except OSError:
        raise BootstrapError('operational_dir_missing', '', {'path': base})
    if stat.S_ISLNK(base_lst.st_mode) or not stat.S_ISDIR(base_lst.st_mode):
        raise BootstrapError('operational_dir_unsupported', '', {'path': base})
    if os.path.realpath(base) != base:
        raise BootstrapError('operational_dir_symlink_component', '', {'path': base})
    try:
        entries = sorted(os.listdir(base))
    except OSError:
        raise BootstrapError('operational_dir_unreadable', '', {'path': base})
    for name in entries:
        if name == '__pycache__' or name.endswith(('.pyc', '.pyo')):
            raise BootstrapError('bytecode_or_cache_present', name)
        if name in OPERATIONAL_FILES:
            continue
        if name in ALLOWED_TOP_DIRS:
            continue
        if name in ALLOWED_DOCUMENTATION_FILES:
            doc_path = os.path.join(base, name)
            try:
                doc_lst = os.lstat(doc_path)
            except OSError:
                raise BootstrapError('nonoperational_file_unsupported', name,
                                     {'path': doc_path})
            if stat.S_ISLNK(doc_lst.st_mode) or \
                    not stat.S_ISREG(doc_lst.st_mode):
                raise BootstrapError('nonoperational_file_unsupported', name,
                                     {'path': doc_path})
            continue
        raise BootstrapError('unexpected_operational_entry', name,
                             {'path': os.path.join(base, name)})
    for name in sorted(ALLOWED_TOP_DIRS):
        p = os.path.join(base, name)
        if os.path.lexists(p):
            lst = os.lstat(p)
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
                raise BootstrapError('nonoperational_dir_unsupported', name)
    raw = {}
    for name in OPERATIONAL_FILES:
        path = os.path.join(base, name)
        if not os.path.lexists(path):
            raise BootstrapError('operational_file_missing', name)
        lst = os.lstat(path)
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            raise BootstrapError('operational_file_unsupported', name)
        if name == 'run-pilot.sh' and not (lst.st_mode & 0o111):
            raise BootstrapError('launcher_not_executable', name)
        data = _read_regular_nofollow(path, name)
        if len(data) != lst.st_size:
            raise BootstrapError('operational_source_changed', name)
        raw[name] = data
    ev_path = os.path.join(base, 'evidence.py')
    pp_path = os.path.join(base, 'profile_parser.py')
    ev = _load_module('evidence', ev_path, raw['evidence.py'])
    pp = _load_module('profile_parser', pp_path, raw['profile_parser.py'])
    bundle_bytes, bundle_sha = ev.serialize_source_bundle(
        [(name, raw[name]) for name in OPERATIONAL_FILES])
    for name in OPERATIONAL_FILES:
        fresh = _read_regular_nofollow(os.path.join(base, name), name)
        if fresh != raw[name]:
            raise BootstrapError('operational_source_changed', name)
    if expected_bundle_sha is not None and bundle_sha != expected_bundle_sha:
        raise BootstrapError('source_bundle_mismatch', '',
                             {'expected': expected_bundle_sha,
                              'actual': bundle_sha})
    _EV = ev
    _PP = pp
    _BOOT = {
        'base': base,
        'paths': {name: os.path.join(base, name)
                  for name in OPERATIONAL_FILES},
        'raw': raw,
        'sha256': {name: hashlib.sha256(raw[name]).hexdigest()
                   for name in OPERATIONAL_FILES},
        'bundle_bytes': bundle_bytes,
        'source_bundle_sha256': bundle_sha,
        'interpreter': _interpreter_identity(),
    }
    return _BOOT


def ev_lstat(path):
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError:
        raise PilotError(4, 'filesystem_inspection_failed')


def _require_loaded():
    if _EV is None or _PP is None or _BOOT is None:
        raise PilotError(4, 'operational_sources_not_loaded')
    return _EV, _PP, _BOOT


def _interpreter_identity():
    return {
        'python_executable': os.path.realpath(sys.executable),
        'python_version': sys.version.split()[0],
        'python_build': ' '.join(sys.version.split()),
    }


def _parse_options(args, value=(), flag=(), multi=()):
    opts = {name: None for name in value}
    opts.update({name: False for name in flag})
    opts.update({name: [] for name in multi})
    i = 0
    positional = []
    while i < len(args):
        token = args[i]
        if token == '--':
            positional.extend(args[i + 1:])
            break
        if token.startswith('--'):
            body = token[2:]
            if '=' in body:
                name, inline_value = body.split('=', 1)
                has_inline = True
            else:
                name, inline_value = body, None
                has_inline = False
            if name in value or name in multi:
                if has_inline:
                    val = inline_value
                else:
                    i += 1
                    if i >= len(args):
                        raise PilotError(2, 'missing_option_value', name)
                    val = args[i]
                if name in multi:
                    opts[name].append(val)
                else:
                    if opts[name] is not None:
                        raise PilotError(2, 'duplicate_option', name)
                    opts[name] = val
            elif name in flag:
                if has_inline:
                    raise PilotError(2, 'unexpected_option_value', name)
                opts[name] = True
            else:
                raise PilotError(2, 'unknown_option', name)
        else:
            positional.append(token)
        i += 1
    if positional:
        raise PilotError(2, 'unexpected_argument', positional[0])
    return opts


def _root_from(opts):
    root = opts.get('root')
    if root is None:
        root = os.environ.get('PILOT_ROOT')
    if not root or not isinstance(root, str):
        raise PilotError(2, 'root_required')
    if not os.path.isabs(root) or os.path.normpath(root) != root:
        raise PilotError(2, 'root_not_canonical')
    if any(ord(ch) < 32 for ch in root):
        raise PilotError(2, 'root_invalid')
    return root


def _load_observations_file(path, *, single=False):
    if path is None:
        return None
    try:
        data = _read_regular_nofollow(path, 'observation file')
    except PilotError as exc:
        raise PilotError(2, 'observation_file_unreadable', exc.code)
    try:
        obj = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise PilotError(2, 'observation_file_malformed')
    if single:
        if not isinstance(obj, dict) or obj.get('schema') is None:
            raise PilotError(2, 'observation_file_malformed')
        return obj
    if obj is None:
        return None
    if isinstance(obj, dict) and obj.get('schema') is not None:
        seq = obj.get('seq_id')
        attempt = obj.get('attempt_id')
        if not isinstance(seq, str) or not isinstance(attempt, str):
            raise PilotError(2, 'observation_file_malformed')
        return {f'capture-{seq}/{attempt}': obj}
    if not isinstance(obj, dict):
        raise PilotError(2, 'observation_file_malformed')
    out = {}
    for key, value in obj.items():
        if not isinstance(key, str):
            raise PilotError(2, 'observation_file_malformed')
        if re.fullmatch(r'[0-9]{2}/attempt-[1-9][0-9]*', key):
            key = 'capture-' + key
        out[key] = value
    return out


def _validate_candidate_binding(candidate):
    _, _, boot = _require_loaded()
    if candidate['source_bundle_sha256'] != boot['source_bundle_sha256']:
        raise PilotError(3, 'source_bundle_changed_reverify')
    bundle = candidate['source_bundle']
    expected = {
        name: {'size': len(boot['raw'][name]),
               'sha256': boot['sha256'][name]}
        for name in OPERATIONAL_FILES
    }
    if bundle.get('files') != expected:
        raise PilotError(3, 'source_bundle_mismatch',
                         details={'candidate_files':
                                  sorted(bundle.get('files', {}).keys())})
    fp = candidate['fingerprint']
    interp = boot['interpreter']
    if fp.get('python_executable') != interp['python_executable'] or \
            fp.get('python_version') != interp['python_version']:
        raise PilotError(3, 'interpreter_changed_reverify',
                         details={'expected_executable':
                                  fp.get('python_executable'),
                                  'expected_version':
                                  fp.get('python_version')})


def _load_candidate_state(root):
    ev, _, _ = _require_loaded()
    try:
        candidate = ev.validate_candidate_evidence(root)
    except ev.EvidenceError as exc:
        raise _map_evidence_error(exc, 4)
    _validate_candidate_binding(candidate)
    return {'root': root, 'candidate': candidate}


def _validate_established_identity(root, *, require_approved=True):
    ev, pp, boot = _require_loaded()
    try:
        authority = ev.load_campaign_authority(root)
    except ev.EvidenceError as exc:
        raise PilotError(4, _ev_code(exc), 'campaign authority invalid')
    if authority.get('empty'):
        raise PilotError(3, 'campaign_not_approved')
    if require_approved and not authority.get('approved'):
        raise PilotError(3, 'campaign_not_approved')
    candidate = authority.get('candidate')
    if not candidate:
        raise PilotError(3, 'candidate_missing')
    _validate_candidate_binding(candidate)
    return authority


def _ev_code(exc):
    return getattr(exc, 'code', type(exc).__name__)


def _map_evidence_error(exc, default_class=4):
    ev, _, _ = _require_loaded()
    if isinstance(exc, ev.LockRefusal):
        return PilotError(3, _ev_code(exc), str(exc))
    if isinstance(exc, ev.ValidationError):
        code = _ev_code(exc)
        if code in ('verify_bootstrap_validation_deferred',) or \
                code.startswith('prereg') or code.startswith('approval') or \
                code.startswith('authorization') or code.startswith('decision') or \
                code.startswith('objective_criterion') or \
                code.startswith('raw_result_observation') or \
                code.startswith('qualification_gate_refused'):
            return PilotError(3, code, str(exc))
        return PilotError(default_class, code, str(exc))
    if isinstance(exc, ev.AuthorityCorruption):
        return PilotError(3, _ev_code(exc), str(exc))
    if isinstance(exc, (ev.PublicationError,
                        ev.ReservationPersistenceError)):
        return PilotError(4, _ev_code(exc), str(exc))
    if isinstance(exc, ev.IndeterminateError):
        return PilotError(4, _ev_code(exc), str(exc))
    return PilotError(default_class, _ev_code(exc), str(exc))


def _safe_evidence_call(fn, *args, **kwargs):
    ev, _, _ = _require_loaded()
    try:
        return fn(*args, **kwargs)
    except PilotError:
        raise
    except ev.EvidenceError as exc:
        raise _map_evidence_error(exc)


def _collect_project_source_hashes(project_root):
    if not isinstance(project_root, str) or not os.path.isabs(project_root):
        raise PilotError(2, 'project_root_invalid')
    project_root = os.path.normpath(project_root)
    paths = {
        'design_sha256': '.kilo/plans/1797083295535-gb-exact-split-scaling-assessment.md',
        'plan_sha256': '.kilo/plans/1797776945689-gb-scaling-rev4-implementation-plan.md',
        'harness_sha256': 'benches/gradient_boosting.rs',
        'cargo_toml_sha256': 'Cargo.toml',
        'cargo_lock_sha256': 'Cargo.lock',
    }
    result = {}
    for key, rel in paths.items():
        p = os.path.join(project_root, rel)
        data = _read_regular_nofollow(p, rel)
        result[key] = hashlib.sha256(data).hexdigest()
    return result


def _elf_inspect(path):
    data = _read_regular_nofollow(path, 'executable')
    if len(data) < 64 or data[:4] != b'\x7fELF':
        raise PilotError(4, 'executable_not_elf', details={'path': path})
    if data[4] != 2 or data[5] != 1:
        raise PilotError(4, 'executable_elf_unsupported', details={'path': path})
    import struct
    (e_phoff,) = struct.unpack_from('<Q', data, 32)
    (e_shoff,) = struct.unpack_from('<Q', data, 40)
    (e_phentsize,) = struct.unpack_from('<H', data, 54)
    (e_phnum,) = struct.unpack_from('<H', data, 56)
    (e_shentsize,) = struct.unpack_from('<H', data, 58)
    (e_shnum,) = struct.unpack_from('<H', data, 60)
    (e_shstrndx,) = struct.unpack_from('<H', data, 62)
    build_id = None
    if e_phnum and e_phentsize == 56 and e_phoff + e_phnum * 56 <= len(data):
        for idx in range(e_phnum):
            off = e_phoff + idx * 56
            (p_type,) = struct.unpack_from('<I', data, off)
            if p_type != 4:
                continue
            (p_offset,) = struct.unpack_from('<Q', data, off + 8)
            (p_filesz,) = struct.unpack_from('<Q', data, off + 32)
            if p_offset + p_filesz > len(data):
                raise PilotError(4, 'executable_note_truncated',
                                 details={'path': path})
            pos = p_offset
            end = p_offset + p_filesz
            while pos + 12 <= end:
                namesz, descsz, ntype = struct.unpack_from('<III', data, pos)
                pos += 12
                name_end = pos + namesz
                if name_end > end:
                    break
                name = data[pos:name_end].rstrip(b'\x00')
                pos = (name_end + 3) & ~3
                desc_end = pos + descsz
                if desc_end > end:
                    break
                desc = data[pos:desc_end]
                pos = (desc_end + 3) & ~3
                if name == b'GNU' and ntype == 3:
                    build_id = desc.hex()
                    break
            if build_id is not None:
                break
    if not build_id:
        raise PilotError(4, 'executable_build_id_missing',
                         details={'path': path})
    names = set()
    if e_shnum and e_shentsize == 64 and e_shstrndx < e_shnum and \
            e_shoff + e_shnum * 64 <= len(data):
        sh_off = e_shoff + e_shstrndx * 64
        (str_off,) = struct.unpack_from('<Q', data, sh_off + 24)
        (str_size,) = struct.unpack_from('<Q', data, sh_off + 32)
        if str_off + str_size <= len(data):
            strtab = data[str_off:str_off + str_size]
            for idx in range(e_shnum):
                so = e_shoff + idx * 64
                (sh_name,) = struct.unpack_from('<I', data, so)
                if sh_name < len(strtab):
                    end = strtab.find(b'\x00', sh_name)
                    if end < 0:
                        end = len(strtab)
                    try:
                        names.add(strtab[sh_name:end].decode('ascii'))
                    except UnicodeDecodeError:
                        pass
    return {
        'sha256': hashlib.sha256(data).hexdigest(),
        'size': len(data),
        'build_id': build_id,
        'has_debug_info': any(n in names for n in ('.debug_info', '.zdebug_info')),
        'sections_observed': bool(names),
    }


def _validate_executable_artifact(path, profile):
    if not isinstance(path, str) or not os.path.isabs(path):
        raise PilotError(4, 'executable_path_invalid')
    if os.path.realpath(path) != path:
        raise PilotError(4, 'executable_path_symlink_component',
                         details={'path': path})
    info = _elf_inspect(path)
    if profile == 'ordinary':
        if info['has_debug_info']:
            raise PilotError(4, 'executable_profile_mismatch',
                             details={'path': path, 'profile': profile})
        if info['sections_observed'] is False:
            raise PilotError(4, 'executable_profile_unverifiable',
                             details={'path': path})
    elif profile == 'symbolized':
        if not info['has_debug_info']:
            raise PilotError(4, 'executable_profile_mismatch',
                             details={'path': path, 'profile': profile})
    else:
        raise PilotError(4, 'executable_profile_invalid')
    return info


def _run_process(argv, *, cwd=None, env=None, timeout=None):
    _require_process_lifecycle_prerequisites()
    try:
        return subprocess.run(argv, cwd=cwd, env=env, timeout=timeout,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, close_fds=True, shell=False)
    except subprocess.TimeoutExpired:
        raise PilotError(4, 'process_timeout')
    except OSError as exc:
        raise PilotError(4, 'process_launch_failed',
                         details={'type': type(exc).__name__})


def _lifecycle_refusal(reason):
    raise PilotError(3, PROCESS_LIFECYCLE_UNSUPPORTED,
                     details={'reason': reason})


def _require_process_lifecycle_prerequisites():
    if sys.platform != 'linux':
        _lifecycle_refusal('platform_unsupported')
    if not callable(getattr(os, 'killpg', None)) or any(
            getattr(signal, name, None) is None
            for name in ('SIGCHLD', 'SIGTERM', 'SIGKILL')):
        _lifecycle_refusal('signalling_primitives_missing')
    try:
        if not isinstance(signal.SIGCHLD, int) or \
                not 0 < signal.SIGCHLD <= 65:
            raise ValueError
        chld_bit = 1 << (signal.SIGCHLD - 1)
        handler = signal.getsignal(signal.SIGCHLD)
    except ValueError:
        _lifecycle_refusal('signalling_primitives_missing')
    except Exception:
        _lifecycle_refusal('sigchld_disposition_unavailable')
    if handler == signal.SIG_IGN:
        _lifecycle_refusal('sigchld_ignored')
    if handler != signal.SIG_DFL:
        _lifecycle_refusal('sigchld_handler_unexpected')
    try:
        with open(os.path.join(PROC_ROOT, 'self', 'status'),
                  encoding='utf-8') as statusf:
            status_text = statusf.read()
        with open(os.path.join(PROC_ROOT, 'self', 'stat'),
                  encoding='utf-8') as statf:
            stat_text = statf.read()
    except OSError:
        _lifecycle_refusal('proc_metadata_unavailable')
    fields = {}
    for line in status_text.splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            if key in ('Pid', 'Threads', 'SigIgn', 'SigCgt'):
                fields[key] = value.strip()
    if set(fields) != {'Pid', 'Threads', 'SigIgn', 'SigCgt'}:
        _lifecycle_refusal('proc_metadata_malformed')
    try:
        if int(fields['Pid']) != os.getpid():
            raise ValueError
        threads = int(fields['Threads'])
        sig_ign = int(fields['SigIgn'], 16)
        sig_cgt = int(fields['SigCgt'], 16)
        if int(stat_text.split(' ', 1)[0]) != os.getpid():
            raise ValueError
        tokens = stat_text.rsplit(')', 1)[1].split()
        if len(tokens) < 20 or tokens[0] in ('Z', 'X', 'x'):
            raise ValueError
        for index in (1, 2, 3, 19):
            if int(tokens[index]) < 0:
                raise ValueError
    except (ValueError, IndexError, TypeError):
        _lifecycle_refusal('proc_metadata_malformed')
    if threads < 1:
        _lifecycle_refusal('proc_metadata_malformed')
    if threads != 1:
        _lifecycle_refusal('threads_unsupported')
    if sig_ign & chld_bit:
        _lifecycle_refusal('sigchld_status_ignored')
    if sig_cgt & chld_bit:
        _lifecycle_refusal('sigchld_status_caught')


def _require_profile_event_configured():
    if not isinstance(PROFILE_EVENT, str) or not PROFILE_EVENT or \
            PROFILE_EVENT == 'pending-maintainer':
        raise PilotError(3, 'profile_event_pending_approval')


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _trusted_toolchain_realpath(realpath, cargo_home_real):
    trusted = [cargo_home_real, os.path.realpath('/usr/local'),
               os.path.realpath('/usr/bin'), os.path.realpath('/bin')]
    return any(realpath == t or realpath.startswith(t + os.sep)
               for t in trusted)


def _resolve_toolchain():
    try:
        entry = pwd.getpwuid(os.geteuid())
    except KeyError:
        raise PilotError(4, 'toolchain_home_unresolved')
    home = entry.pw_dir
    if not isinstance(home, str) or not os.path.isabs(home) or \
            not os.path.isdir(home):
        raise PilotError(4, 'toolchain_home_unresolved')
    home = os.path.realpath(home)
    cargo_home = os.path.join(home, '.cargo')
    rustup_home = os.path.join(home, '.rustup')
    bin_dir = os.path.join(cargo_home, 'bin')
    for path, code in ((cargo_home, 'cargo_home_missing'),
                       (rustup_home, 'rustup_home_missing'),
                       (bin_dir, 'cargo_bin_missing')):
        if os.path.islink(path) or not os.path.isdir(path):
            raise PilotError(4, code)
    cargo_home_real = os.path.realpath(cargo_home)

    def resolve_tool(name):
        path = os.path.join(bin_dir, name)
        if not os.path.lexists(path):
            raise PilotError(4, 'toolchain_missing', details={'tool': name})
        real = os.path.realpath(path)
        try:
            lst = os.lstat(real)
        except OSError:
            raise PilotError(4, 'toolchain_unresolvable',
                             details={'tool': name})
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode) or \
                not (lst.st_mode & 0o111):
            raise PilotError(4, 'toolchain_unexecutable',
                             details={'tool': name})
        if not _trusted_toolchain_realpath(real, cargo_home_real):
            raise PilotError(4, 'toolchain_path_escape',
                             details={'tool': name})
        return {'path': path, 'realpath': real,
                'sha256': _file_sha256(real)}

    cargo = resolve_tool('cargo')
    rustc = resolve_tool('rustc')
    rustup_path = os.path.join(bin_dir, 'rustup')
    rustup = None
    if os.path.lexists(rustup_path):
        rustup = resolve_tool('rustup')
    if cargo['realpath'] != rustc['realpath'] and \
            os.path.basename(cargo['realpath']) == 'rustup' and \
            rustup is None:
        raise PilotError(4, 'rustup_missing')
    return {
        'home': home,
        'cargo_home': cargo_home,
        'rustup_home': rustup_home,
        'cargo_bin_dir': bin_dir,
        'cargo_path': cargo['path'],
        'cargo_realpath': cargo['realpath'],
        'cargo_sha256': cargo['sha256'],
        'rustc_path': rustc['path'],
        'rustc_realpath': rustc['realpath'],
        'rustc_sha256': rustc['sha256'],
        'rustup_realpath': rustup['realpath'] if rustup else None,
        'rustup_sha256': rustup['sha256'] if rustup else None,
        'rustup_shim': bool(rustup and cargo['realpath'] == rustup['realpath']),
    }


def _cargo_environment(toolchain, target_dir=None, symbolized=False):
    env = {
        'HOME': toolchain['home'],
        'PATH': toolchain['cargo_bin_dir'] + ':/usr/local/bin:/usr/bin:/bin',
        'CARGO_HOME': toolchain['cargo_home'],
        'RUSTUP_HOME': toolchain['rustup_home'],
        'LC_ALL': 'C',
        'LANG': 'C',
        'CARGO_TERM_COLOR': 'never',
        'CARGO_PROFILE_BENCH_DEBUG': '2' if symbolized else '0',
        'CARGO_PROFILE_BENCH_DEBUG_ASSERTIONS': 'false',
    }
    if target_dir is not None:
        env['CARGO_TARGET_DIR'] = target_dir
    return env


def _toolchain_versions(toolchain, env):
    out = {}
    cmd_cargo = [toolchain['cargo_path'], '--version']
    res = _run_process(cmd_cargo, env=env, timeout=60)
    out['cargo_version'] = {'command': cmd_cargo, 'rc': res.returncode,
                            'stdout': res.stdout, 'stderr': res.stderr}
    if res.returncode != 0:
        raise PilotError(4, 'toolchain_version_failed',
                         details={'tool': 'cargo'})
    if not res.stdout.strip():
        raise PilotError(4, 'toolchain_version_empty',
                         details={'tool': 'cargo'})
    cmd_rustc = [toolchain['rustc_path'], '-vV']
    res = _run_process(cmd_rustc, env=env, timeout=60)
    out['rustc_version'] = {'command': cmd_rustc, 'rc': res.returncode,
                            'stdout': res.stdout, 'stderr': res.stderr}
    if res.returncode != 0 or not res.stdout.strip():
        raise PilotError(4, 'toolchain_version_failed',
                         details={'tool': 'rustc'})
    out['cargo_version_line'] = out['cargo_version']['stdout'].strip().splitlines()[0]
    out['rustc_version_line'] = out['rustc_version']['stdout'].strip().splitlines()[0]
    return out


def _parse_cargo_artifact(stdout, target_dir, expected_debuginfo):
    found = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get('reason') != 'compiler-artifact':
            continue
        target = obj.get('target')
        if not isinstance(target, dict) or \
                target.get('kind') != ['bench'] or \
                target.get('name') != 'gradient_boosting' or \
                not str(target.get('src_path', '')).endswith(
                    'benches/gradient_boosting.rs'):
            continue
        found.append(obj)
    if len(found) != 1:
        raise PilotError(4, 'cargo_artifact_selection_failed',
                         details={'matches': len(found)})
    obj = found[0]
    exe = obj.get('executable')
    if not isinstance(exe, str) or not os.path.isabs(exe):
        raise PilotError(4, 'cargo_artifact_executable_invalid')
    target_real = os.path.realpath(target_dir)
    try:
        lst = os.lstat(exe)
    except OSError:
        raise PilotError(4, 'cargo_artifact_executable_missing')
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise PilotError(4, 'cargo_artifact_executable_unsupported')
    exe_real = os.path.realpath(exe)
    if not exe_real.startswith(target_real + os.sep):
        raise PilotError(4, 'cargo_artifact_outside_target')
    profile = obj.get('profile')
    if not isinstance(profile, dict):
        raise PilotError(4, 'cargo_profile_missing')
    required = ('opt_level', 'debuginfo', 'debug_assertions', 'test')
    for key in required:
        if key not in profile:
            raise PilotError(4, 'cargo_profile_missing',
                             details={'field': key})
    if 'test' not in target:
        raise PilotError(4, 'cargo_target_missing',
                         details={'field': 'test'})
    opt_level = profile.get('opt_level')
    debuginfo = profile.get('debuginfo')
    debug_assertions = profile.get('debug_assertions')
    test_flag = profile.get('test')
    target_test = target.get('test')
    if not isinstance(opt_level, str) or opt_level != '3':
        raise PilotError(4, 'cargo_profile_mismatch',
                         details={'field': 'opt_level',
                                  'value': str(opt_level)[:40]})
    if isinstance(debuginfo, bool) or not isinstance(debuginfo, int) or \
            debuginfo != int(expected_debuginfo):
        raise PilotError(4, 'cargo_profile_mismatch',
                         details={'field': 'debuginfo',
                                  'value': repr(debuginfo)[:40]})
    if debug_assertions is not False:
        raise PilotError(4, 'cargo_profile_mismatch',
                         details={'field': 'debug_assertions'})
    # Cargo compiles bench targets under `cargo bench` in CompileMode::Test
    # (ArtifactProfile.test = unit_mode.is_any_test()), while target.test
    # remains false for harness=false benches. Retained real compiler
    # artifacts establish this distinct pair of fields.
    if test_flag is not True:
        raise PilotError(4, 'cargo_profile_mismatch',
                         details={'field': 'test',
                                  'value': repr(test_flag)[:40]})
    if target_test is not False:
        raise PilotError(4, 'cargo_target_test_mismatch',
                         details={'field': 'test',
                                  'value': repr(target_test)[:40]})
    normalized = {
        'opt_level': opt_level,
        'debuginfo': debuginfo,
        'debug_assertions': debug_assertions,
        'overflow_checks': profile.get('overflow_checks'),
        'test': test_flag,
        'target_test': target_test,
    }
    return exe_real, normalized


def _run_cargo_build(toolchain, target_dir, project_root, symbolized):
    env = _cargo_environment(toolchain, target_dir, symbolized)
    command = [toolchain['cargo_path'], 'bench', '--bench',
               'gradient_boosting', '--no-run', '--locked',
               '--message-format=json']
    res = _run_process(command, cwd=project_root, env=env, timeout=3600)
    return {
        'command': command,
        'cwd': project_root,
        'rc': res.returncode,
        'stdout': res.stdout,
        'stderr': res.stderr,
        'env_effective': {
            k: env[k] for k in sorted(env)},
        'target_dir': target_dir,
    }


def _run_candidate_builds(build_root, project_root, evidence=None):
    toolchain = _resolve_toolchain()
    versions = _toolchain_versions(toolchain, _cargo_environment(toolchain))
    if evidence is not None:
        evidence['toolchain'] = toolchain
        evidence['toolchain_versions'] = versions
    if os.path.exists(build_root):
        raise PilotError(4, 'build_root_exists')
    os.makedirs(build_root)
    ordinary_target = os.path.join(build_root, 'target-ordinary')
    symbolized_target = os.path.join(build_root, 'target-symbolized')
    ordinary = _run_cargo_build(toolchain, ordinary_target, project_root, False)
    if evidence is not None:
        evidence['ordinary'] = ordinary
    if ordinary['rc'] != 0:
        raise PilotError(4, 'cargo_ordinary_build_failed',
                         details={'rc': ordinary['rc']})
    exe_ord, ord_profile = _parse_cargo_artifact(
        ordinary['stdout'], ordinary_target, '0')
    if evidence is not None:
        evidence['ordinary']['executable'] = exe_ord
        evidence['ordinary']['profile'] = ord_profile
    symbolized = _run_cargo_build(
        toolchain, symbolized_target, project_root, True)
    if evidence is not None:
        evidence['symbolized'] = symbolized
    if symbolized['rc'] != 0:
        raise PilotError(4, 'cargo_symbolized_build_failed',
                         details={'rc': symbolized['rc']})
    exe_sym, sym_profile = _parse_cargo_artifact(
        symbolized['stdout'], symbolized_target, '2')
    if evidence is not None:
        evidence['symbolized']['executable'] = exe_sym
        evidence['symbolized']['profile'] = sym_profile
    return {
        'exe_ord_path': exe_ord,
        'exe_sym_path': exe_sym,
        'exe_ord_profile_fields': ord_profile,
        'exe_sym_profile_fields': sym_profile,
        'toolchain': toolchain,
        'toolchain_versions': versions,
    }


def _run_dry_run_checks(exe_ord, exe_sym, evidence=None):
    results = {}
    for label, exe, args, marker in (
            ('ordinary', exe_ord,
             ['fit', '--rows', '1536', '--profile', 'A', '--dry-run'],
             'gb_verify mode=fit'),
            ('symbolized', exe_sym,
             ['profile-validate', '--rows', '1536', '--profile', 'A',
              '--dry-run'], 'gb_verify mode=profile-validate')):
        command = [exe] + args
        res = _run_process(command, timeout=120)
        rec = {'command': command, 'rc': res.returncode,
               'stdout': res.stdout, 'stderr': res.stderr}
        if evidence is not None:
            evidence.setdefault('dry_run', {})[label] = rec
        if res.returncode != 0 or marker not in res.stdout or \
                'dry_run=true' not in res.stdout:
            raise PilotError(4, label + '_dry_run_failed',
                             details={'rc': res.returncode})
        results[label] = 'pass'
    return {'ordinary_dry_run': results['ordinary'],
            'symbolized_dry_run': results['symbolized']}


def _write_build_evidence(candidate_dir, evidence):
    ev, _, _ = _require_loaded()
    build_dir = os.path.join(candidate_dir, 'build-evidence')
    if not os.path.exists(build_dir):
        _safe_evidence_call(ev.create_directory_exclusive,
                            candidate_dir, 'build-evidence')
    files = {}
    files['toolchain.json'] = json.dumps(
        evidence.get('toolchain'), sort_keys=True, indent=2).encode('utf-8') + b'\n'
    files['toolchain-versions.json'] = json.dumps(
        evidence.get('toolchain_versions'), sort_keys=True, indent=2).encode('utf-8') + b'\n'
    for label in ('ordinary', 'symbolized'):
        rec = evidence.get(label, {})
        files[label + '.json'] = (rec.get('stdout') or '').encode('utf-8')
        files[label + '.stderr'] = (rec.get('stderr') or '').encode('utf-8')
    summary = {
        'schema': 'gb-scaling-pilot-candidate-build-evidence-v1',
        'error': evidence.get('error'),
        'toolchain': evidence.get('toolchain'),
        'toolchain_versions': evidence.get('toolchain_versions'),
        'ordinary': {k: v for k, v in evidence.get('ordinary', {}).items()
                     if k not in ('stdout', 'stderr')},
        'symbolized': {k: v for k, v in evidence.get('symbolized', {}).items()
                       if k not in ('stdout', 'stderr')},
        'dry_run': evidence.get('dry_run', {}),
    }
    files['summary.json'] = json.dumps(
        summary, sort_keys=True, indent=2).encode('utf-8') + b'\n'
    manifest_lines = []
    for name in sorted(files):
        data = files[name]
        _safe_evidence_call(
            ev.publish_new_file, os.path.join(build_dir, name), data,
            sync_parent=True)
        manifest_lines.append(
            f'{hashlib.sha256(data).hexdigest()}  {len(data)}  {name}')
    manifest_data = ('\n'.join(manifest_lines) + '\n').encode('utf-8')
    _safe_evidence_call(
        ev.publish_new_file, os.path.join(build_dir, 'MANIFEST.txt'),
        manifest_data, sync_parent=True)
    _safe_evidence_call(
        ev.reestablish_file_durability,
        os.path.join(build_dir, 'MANIFEST.txt'))
    return hashlib.sha256(manifest_data).hexdigest()


def _validate_build_evidence(candidate_dir, expected_sha):
    try:
        listdir = sorted(os.listdir(candidate_dir))
    except OSError:
        raise PilotError(4, 'candidate_build_evidence_unreadable')
    if 'build-evidence' not in listdir:
        raise PilotError(4, 'candidate_build_evidence_missing')
    bdir = os.path.join(candidate_dir, 'build-evidence')
    lst = ev_lstat(bdir)
    if lst is None or stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise PilotError(4, 'candidate_build_evidence_unsupported')
    manifest_path = os.path.join(bdir, 'MANIFEST.txt')
    data = _read_regular_nofollow(manifest_path, 'build evidence manifest')
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise PilotError(3, 'candidate_build_evidence_hash_mismatch')
    seen = set()
    for line in data.decode('utf-8').splitlines():
        parts = line.split('  ', 2)
        if len(parts) != 3:
            raise PilotError(4, 'candidate_build_evidence_malformed')
        sha, size, name = parts
        if name in seen or '/' in name or name in ('.', '..'):
            raise PilotError(4, 'candidate_build_evidence_malformed')
        seen.add(name)
        fp = os.path.join(bdir, name)
        blob = _read_regular_nofollow(fp, 'build evidence ' + name)
        if len(blob) != int(size) or \
                hashlib.sha256(blob).hexdigest() != sha:
            raise PilotError(3, 'candidate_build_evidence_hash_mismatch')
    if 'summary.json' not in seen or 'toolchain.json' not in seen:
        raise PilotError(4, 'candidate_build_evidence_malformed')
    return True


def _prepare_candidate_artifacts(root, project_root):
    candidate_dir = os.path.join(root, 'candidate')
    build_root = root + '.build'
    evidence = {}
    try:
        paths = _run_candidate_builds(
            build_root, project_root, evidence)
        exe_ord = paths['exe_ord_path']
        exe_sym = paths['exe_sym_path']
        ord_info = _validate_executable_artifact(exe_ord, 'ordinary')
        sym_info = _validate_executable_artifact(exe_sym, 'symbolized')
        if ord_info['sha256'] == sym_info['sha256']:
            raise PilotError(4, 'executable_profiles_not_distinct')
        dry = _run_dry_run_checks(exe_ord, exe_sym, evidence)
        evidence_sha = _write_build_evidence(candidate_dir, evidence)
        toolchain = paths['toolchain']
        versions = paths['toolchain_versions']
        ord_profile = paths.get('exe_ord_profile_fields', {})
        sym_profile = paths.get('exe_sym_profile_fields', {})
        return {
            'exe_ord_path': exe_ord,
            'exe_sym_path': exe_sym,
            'exe_ord_sha256': ord_info['sha256'],
            'exe_sym_sha256': sym_info['sha256'],
            'exe_ord_build_id': ord_info['build_id'],
            'exe_sym_build_id': sym_info['build_id'],
            'exe_ord_profile': 'ordinary',
            'exe_sym_profile': 'symbolized',
            'ordinary_dry_run': dry['ordinary_dry_run'],
            'symbolized_dry_run': dry['symbolized_dry_run'],
            'build_root': build_root,
            'build_evidence_manifest_sha256': evidence_sha,
            'cargo_path': toolchain['cargo_path'],
            'cargo_realpath': toolchain['cargo_realpath'],
            'cargo_sha256': toolchain['cargo_sha256'],
            'rustc_path': toolchain['rustc_path'],
            'rustc_realpath': toolchain['rustc_realpath'],
            'rustc_sha256': toolchain['rustc_sha256'],
            'rustup_realpath': toolchain['rustup_realpath'] or '',
            'rustup_sha256': toolchain['rustup_sha256'] or '',
            'cargo_version_line':
                versions['cargo_version_line'][:120],
            'rustc_version_line':
                versions['rustc_version_line'][:120],
            'ordinary_profile_fields': json.dumps(
                ord_profile, sort_keys=True, separators=(',', ':')),
            'symbolized_profile_fields': json.dumps(
                sym_profile, sort_keys=True, separators=(',', ':')),
        }
    except PilotError as exc:
        evidence['error'] = {
            'code': exc.code, 'message': exc.message,
            'details': {k: _safe_scalar(v) for k, v in exc.details.items()},
        }
        try:
            _write_build_evidence(candidate_dir, evidence)
        except PilotError:
            pass
        raise


def _encode_build_metadata(info, source_bundle_sha, interpreter, created_utc):
    ev, _, _ = _require_loaded()
    fields = [
        ('schema', BUILD_METADATA_SCHEMA),
        ('source_bundle_sha256', source_bundle_sha),
        ('exe_ord_path', info['exe_ord_path']),
        ('exe_sym_path', info['exe_sym_path']),
        ('exe_ord_sha256', info['exe_ord_sha256']),
        ('exe_sym_sha256', info['exe_sym_sha256']),
        ('exe_ord_build_id', info['exe_ord_build_id']),
        ('exe_sym_build_id', info['exe_sym_build_id']),
        ('exe_ord_profile', info['exe_ord_profile']),
        ('exe_sym_profile', info['exe_sym_profile']),
        ('ordinary_dry_run', info['ordinary_dry_run']),
        ('symbolized_dry_run', info['symbolized_dry_run']),
        ('python_executable', interpreter['python_executable']),
        ('python_version', interpreter['python_version']),
        ('python_build', interpreter['python_build']),
        ('created_utc', created_utc),
        ('build_evidence_manifest_sha256',
         info['build_evidence_manifest_sha256']),
        ('cargo_path', info['cargo_path']),
        ('cargo_realpath', info['cargo_realpath']),
        ('cargo_sha256', info['cargo_sha256']),
        ('rustc_path', info['rustc_path']),
        ('rustc_realpath', info['rustc_realpath']),
        ('rustc_sha256', info['rustc_sha256']),
        ('rustup_realpath', info['rustup_realpath']),
        ('rustup_sha256', info['rustup_sha256']),
        ('cargo_version_line', info['cargo_version_line']),
        ('rustc_version_line', info['rustc_version_line']),
        ('ordinary_profile_fields', info['ordinary_profile_fields']),
        ('symbolized_profile_fields', info['symbolized_profile_fields']),
    ]
    return ev.serialize_checksummed_fields(fields)


def _parse_kv(data):
    out = {}
    text = data.decode('utf-8') if isinstance(data, (bytes, bytearray)) else data
    for line in text.splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            out[key.strip()] = value.strip()
    return out


def _load_candidate_build_metadata(root, authority):
    ev, _, boot = _require_loaded()
    path = os.path.join(root, 'candidate', 'build-metadata.txt')
    data = _read_regular_nofollow(path, 'candidate build metadata')
    try:
        fields = ev.parse_checksummed_fields(data)
        d = ev.fields_to_dict(fields)
    except ev.EvidenceError:
        raise PilotError(4, 'candidate_build_metadata_malformed')
    required = [
        'schema', 'source_bundle_sha256', 'exe_ord_path', 'exe_sym_path',
        'exe_ord_sha256', 'exe_sym_sha256', 'exe_ord_build_id',
        'exe_sym_build_id', 'exe_ord_profile', 'exe_sym_profile',
        'ordinary_dry_run', 'symbolized_dry_run', 'python_executable',
        'python_version', 'python_build', 'created_utc',
        'build_evidence_manifest_sha256', 'cargo_path', 'cargo_realpath',
        'cargo_sha256', 'rustc_path', 'rustc_realpath', 'rustc_sha256',
        'rustup_realpath', 'rustup_sha256', 'cargo_version_line',
        'rustc_version_line', 'ordinary_profile_fields',
        'symbolized_profile_fields',
    ]
    if sorted(d.keys()) != sorted(required) or \
            d.get('schema') != BUILD_METADATA_SCHEMA:
        raise PilotError(4, 'candidate_build_metadata_malformed')
    fp = authority['candidate']['fingerprint']
    cand = authority['candidate']
    if d['source_bundle_sha256'] != cand['source_bundle_sha256']:
        raise PilotError(3, 'candidate_build_bundle_mismatch')
    if d['exe_ord_sha256'] != fp['exe_ord_sha256'] or \
            d['exe_sym_sha256'] != fp['exe_sym_sha256']:
        raise PilotError(3, 'candidate_executable_digest_mismatch')
    if d['python_executable'] != fp['python_executable'] or \
            d['python_version'] != fp['python_version']:
        raise PilotError(3, 'candidate_interpreter_mismatch')
    _validate_build_evidence(
        os.path.join(root, 'candidate'),
        d['build_evidence_manifest_sha256'])
    ord_info = _validate_executable_artifact(
        d['exe_ord_path'], d['exe_ord_profile'])
    sym_info = _validate_executable_artifact(
        d['exe_sym_path'], d['exe_sym_profile'])
    if ord_info['sha256'] != fp['exe_ord_sha256'] or \
            sym_info['sha256'] != fp['exe_sym_sha256']:
        raise PilotError(3, 'approved_executable_changed_refuse_rebuild')
    if ord_info['build_id'] != d['exe_ord_build_id'] or \
            sym_info['build_id'] != d['exe_sym_build_id']:
        raise PilotError(3, 'approved_executable_build_id_mismatch')
    if d['ordinary_dry_run'] != 'pass' or \
            d['symbolized_dry_run'] != 'pass':
        raise PilotError(3, 'candidate_dry_run_evidence_invalid')
    return d


def _default_captures():
    return [f'seq={idx:02d} {body}'
            for idx, body in enumerate(_DEFAULT_CAPTURES_BASE, start=1)]


def _parse_capture_tokens(cell):
    if not isinstance(cell, str):
        raise PilotError(4, 'capture_cell_invalid')
    tokens = {}
    for part in cell.split(' '):
        if not part or '=' not in part:
            raise PilotError(4, 'capture_cell_malformed')
        key, value = part.split('=', 1)
        if not key or key in tokens or not value:
            raise PilotError(4, 'capture_cell_malformed')
        tokens[key] = value
    return tokens


def command_verify(root, project_root):
    ev, pp, boot = _require_loaded()
    _require_process_lifecycle_prerequisites()
    source_hashes = _collect_project_source_hashes(project_root)
    lock = None
    try:
        try:
            lock = ev.initialize_campaign_root(root)
        except ev.EvidenceError as exc:
            raise _map_evidence_error(exc, 3)
        candidate_dir = _safe_evidence_call(
            ev.create_directory_exclusive, root, 'candidate')
        info = _prepare_candidate_artifacts(root, project_root)
        created = _now_utc()
        bundle_bytes = boot['bundle_bytes']
        bundle_sha = boot['source_bundle_sha256']
        fp_bytes = ev.build_fingerprint_bytes(
            design_sha256=source_hashes['design_sha256'],
            plan_sha256=source_hashes['plan_sha256'],
            source_bundle_sha256=bundle_sha,
            harness_sha256=source_hashes['harness_sha256'],
            cargo_toml_sha256=source_hashes['cargo_toml_sha256'],
            cargo_lock_sha256=source_hashes['cargo_lock_sha256'],
            exe_ord_sha256=info['exe_ord_sha256'],
            exe_sym_sha256=info['exe_sym_sha256'],
            python_executable=boot['interpreter']['python_executable'],
            python_version=boot['interpreter']['python_version'],
            created_utc=created)
        build_bytes = _encode_build_metadata(
            info, bundle_sha, boot['interpreter'], created)
        _safe_evidence_call(
            ev.publish_new_file,
            os.path.join(candidate_dir, 'source-bundle.txt'),
            bundle_bytes, sync_parent=True)
        _safe_evidence_call(
            ev.publish_new_file,
            os.path.join(candidate_dir, 'fingerprint.txt'),
            fp_bytes, sync_parent=True)
        _safe_evidence_call(
            ev.publish_new_file,
            os.path.join(candidate_dir, 'build-metadata.txt'),
            build_bytes, sync_parent=True)
        for name in ('source-bundle.txt', 'fingerprint.txt',
                     'build-metadata.txt'):
            _safe_evidence_call(
                ev.reestablish_file_durability,
                os.path.join(candidate_dir, name))
        _safe_evidence_call(
            ev.reestablish_authority_durability,
            root, ['candidate/source-bundle.txt',
                   'candidate/fingerprint.txt'],
            expected_sha256={
                'candidate/source-bundle.txt': bundle_sha,
                'candidate/fingerprint.txt':
                    hashlib.sha256(fp_bytes).hexdigest(),
            })
        _emit({
            'result': 'candidate_verified',
            'source_bundle_sha256': bundle_sha,
            'candidate_fingerprint_sha256':
                hashlib.sha256(fp_bytes).hexdigest(),
            'exe_ord_sha256': info['exe_ord_sha256'],
            'exe_sym_sha256': info['exe_sym_sha256'],
        })
        return 0
    finally:
        if lock is not None:
            lock.release()


def command_preregister(root, prefix_end, captures, criteria):
    ev, _, _ = _require_loaded()
    authority = _load_candidate_state(root)
    candidate = authority['candidate']
    fp = candidate['fingerprint']
    if ev_lstat(os.path.join(root, 'preregistration.txt')) is not None:
        raise PilotError(3, 'preregistration_already_exists')
    if captures is None:
        captures = _default_captures()
    if len(captures) < prefix_end:
        raise PilotError(2, 'captures_count_insufficient')
    lock = None
    try:
        lock = _safe_evidence_call(ev.acquire_campaign_lock, root, 'exclusive')
        prereg = _safe_evidence_call(
            ev.build_preregistration_bytes,
            design_sha256=fp['design_sha256'],
            plan_sha256=fp['plan_sha256'],
            candidate_fingerprint_sha256=candidate['fingerprint_sha256'],
            source_bundle_sha256=candidate['source_bundle_sha256'],
            approved_prefix_end=prefix_end,
            captures=captures,
            objective_criteria=criteria)
        rec = _safe_evidence_call(
            ev.publish_preregistration_record, root, prereg, lock=lock)
        _emit({'result': 'preregistration_published',
               'preregistration_sha256': rec['sha256'],
               'approved_prefix_end': prefix_end})
        return 0
    finally:
        if lock is not None:
            lock.release()


def command_approve(root, prefix_end):
    ev, _, _ = _require_loaded()
    authority = _load_candidate_state(root)
    candidate = authority['candidate']
    fp = candidate['fingerprint']
    prereg_path = os.path.join(root, 'preregistration.txt')
    if ev_lstat(prereg_path) is None:
        raise PilotError(3, 'preregistration_missing')
    if ev_lstat(os.path.join(root, 'RELEASE_APPROVED')) is not None:
        raise PilotError(3, 'approval_already_exists')
    prereg_bytes = _read_regular_nofollow(prereg_path, 'preregistration')
    try:
        prereg = ev.parse_preregistration_bytes(prereg_bytes)
    except ev.EvidenceError as exc:
        raise PilotError(4, _ev_code(exc), 'preregistration invalid')
    if prefix_end is None:
        prefix_end = prereg['approved_prefix_end']
    lock = None
    try:
        lock = _safe_evidence_call(ev.acquire_campaign_lock, root, 'exclusive')
        approval = _safe_evidence_call(
            ev.build_approval_bytes,
            preregistration_bytes=prereg_bytes,
            candidate_fingerprint_sha256=candidate['fingerprint_sha256'],
            source_bundle_sha256=candidate['source_bundle_sha256'],
            exe_ord_sha256=fp['exe_ord_sha256'],
            exe_sym_sha256=fp['exe_sym_sha256'],
            campaign_root=root,
            design_sha256=fp['design_sha256'],
            plan_sha256=fp['plan_sha256'],
            approved_prefix_end=prefix_end)
        rec = _safe_evidence_call(
            ev.publish_approval_record, root, approval, lock=lock)
        _emit({'result': 'approval_published',
               'approval_sha256': rec['sha256'],
               'approved_prefix_end': prefix_end})
        return 0
    finally:
        if lock is not None:
            lock.release()


def _cell_spec_for(authority, seq_id):
    ev, _, _ = _require_loaded()
    return ev._prereg_capture_spec(authority['prereg'], seq_id)


def command_authorize(root, opts):
    ev, _, _ = _require_loaded()
    authority = _validate_established_identity(root)
    seq_id = opts['seq']
    if seq_id is None:
        raise PilotError(2, 'seq_required')
    _require_seq_id(seq_id)
    spec = _cell_spec_for(authority, seq_id)
    observation = _load_observations_file(opts['observation_file'], single=True)
    if observation is not None:
        _validate_observation_semantics(root, authority, observation)
    lock = None
    try:
        lock = _safe_evidence_call(ev.acquire_campaign_lock, root, 'exclusive')
        auth = _safe_evidence_call(
            ev.build_authorization_bytes,
            approval_bytes=authority['approval_bytes'],
            campaign_root=root,
            seq_id=seq_id,
            cell_sha256=spec['cell_sha256'],
            prior_attempt_id=opts['prior_attempt'],
            prior_evidence_binding=opts['prior_evidence_binding'],
            authorization_kind=opts['kind'],
            reason_code=opts['reason_code'],
            authorization_ref=opts['authorization_ref'],
            replacement_attempt_id=opts['replacement_attempt'],
            created_utc=_now_utc())
        rec = _safe_evidence_call(
            ev.publish_authorization_record, root, auth, lock=lock,
            raw_result_observation=observation)
        _emit({'result': 'authorization_published',
               'authorization_sha256': rec['sha256'],
               'seq_id': seq_id})
        return 0
    finally:
        if lock is not None:
            lock.release()


def command_decision(root, opts):
    ev, _, _ = _require_loaded()
    authority = _validate_established_identity(root)
    auth_sha = opts['authorization_sha']
    auth_path = opts['authorization_path']
    if auth_sha is None and auth_path is None:
        raise PilotError(2, 'authorization_reference_required')
    if auth_sha is not None and auth_path is not None:
        raise PilotError(2, 'authorization_reference_ambiguous')
    if auth_sha is not None:
        _safe_evidence_call(ev.require_hex64, auth_sha,
                            'authorization digest')
        auth_path = os.path.join(
            root, 'authorizations', f'authorization-{auth_sha}.txt')
    observation = _load_observations_file(opts['observation_file'], single=True)
    if observation is not None:
        _validate_observation_semantics(root, authority, observation)
    auth_bytes = _read_regular_nofollow(auth_path, 'authorization record')
    if os.path.dirname(os.path.realpath(auth_path)) != os.path.realpath(
            os.path.join(root, 'authorizations')):
        raise PilotError(3, 'authorization_path_outside_namespace')
    lock = None
    try:
        lock = _safe_evidence_call(ev.acquire_campaign_lock, root, 'exclusive')
        decision = _safe_evidence_call(
            ev.build_decision_bytes, auth_bytes,
            approval_bytes=authority['approval_bytes'],
            expected_root=root, created_utc=_now_utc())
        rec = _safe_evidence_call(
            ev.publish_decision_record, root, decision, lock=lock,
            raw_result_observation=observation)
        _emit({'result': 'decision_published',
               'decision_sha256': rec['sha256']})
        return 0
    finally:
        if lock is not None:
            lock.release()


def _assessment_summary(assessment):
    next_cap = assessment.get('next_admissible_capture')
    authorized = assessment.get('authorized_replacement_admission')
    terminal = assessment.get('terminal')
    first_unresolved = assessment['first_unresolved_cell']
    first_state = ''
    if first_unresolved is not None:
        first_state = assessment['cells'].get(first_unresolved, {}).get(
            'state', '')
    conflict_codes = sorted({c.get('code', c.get('kind', 'conflict'))
                             for c in assessment['conflicts']})
    authority_codes = sorted({c.get('code', c.get('kind', 'error'))
                              for c in assessment['authority_errors']})
    summary = {
        'state': assessment['state'],
        'campaign_approved': assessment['campaign_approved'],
        'contiguous_prefix': ','.join(assessment['contiguous_prefix']),
        'contiguous_prefix_end': assessment['contiguous_prefix_end'] or '',
        'first_unresolved_cell': first_unresolved or '',
        'first_unresolved_state': first_state,
        'post_gap_conflict': assessment['post_gap_conflict'],
        'predecessor_status': assessment['predecessor_status'] or '',
        'exclusion_only_terminal':
            assessment['exclusion_only_terminal'],
        'terminal_status': terminal['status'] if terminal else '',
        'next_admissible_seq': next_cap['seq_id'] if next_cap else '',
        'next_admissible_attempt':
            next_cap['attempt_id'] if next_cap else '',
        'authorized_replacement_seq':
            authorized['seq_id'] if authorized else '',
        'authorized_replacement_attempt':
            authorized['attempt_id'] if authorized else '',
        'authorized_replacement_prior_attempt':
            authorized['prior_attempt_id'] if authorized else '',
        'conflict_count': len(assessment['conflicts']),
        'conflict_codes': ','.join(conflict_codes),
        'authority_error_count': len(assessment['authority_errors']),
        'authority_error_codes': ','.join(authority_codes),
    }
    return summary


def _acquire_shared_lock(root):
    ev, _, _ = _require_loaded()
    return _safe_evidence_call(ev.acquire_campaign_lock, root, 'shared')


def command_status(root, opts):
    ev, _, _ = _require_loaded()
    authority = _validate_established_identity(root, require_approved=False)
    observations = _load_observations_file(opts['observation_file'], single=False)
    _validate_supplied_observations(root, authority, observations)
    lock = _acquire_shared_lock(root)
    try:
        assessment = _safe_evidence_call(
            ev.reconstruct_campaign, root, lock,
            raw_result_observations=observations)
    finally:
        lock.release()
    out = {'result': 'status_report'}
    out.update(_assessment_summary(assessment))
    _emit(out)
    return 0


def _observe_host_processes(root):
    excluded = set()
    pid = os.getpid()
    while pid > 1 and pid not in excluded:
        excluded.add(pid)
        try:
            with open(f'{PROC_ROOT}/{pid}/stat', encoding='utf-8') as f:
                fields = f.read().rsplit(')', 1)[1].split()
            pid = int(fields[1])
        except (OSError, ValueError, IndexError):
            break
    relevant = []
    indeterminate = False
    try:
        names = os.listdir(PROC_ROOT)
    except OSError as exc:
        raise PilotError(3, 'process_observation_indeterminate',
                         details={'reason': 'proc_unreadable'})
    scanned = 0
    records = []
    for name in names:
        if not name.isdigit():
            continue
        proc_pid = int(name)
        if proc_pid in excluded:
            continue
        proc_dir = f'{PROC_ROOT}/{proc_pid}'
        try:
            lst = os.lstat(proc_dir)
        except FileNotFoundError:
            continue
        except OSError:
            indeterminate = True
            continue
        if lst.st_uid != os.geteuid():
            continue
        try:
            with open(f'{proc_dir}/cmdline', 'rb') as cmdf:
                raw = cmdf.read()
        except FileNotFoundError:
            continue
        except OSError:
            indeterminate = True
            continue
        if not raw:
            continue
        argv = [part.decode('utf-8', 'replace') for part in raw.split(b'\x00') if part]
        if not argv:
            continue
        scanned += 1
        try:
            cwd = os.readlink(f'{proc_dir}/cwd')
        except OSError:
            cwd = ''
        try:
            exe = os.readlink(f'{proc_dir}/exe')
        except OSError:
            exe = ''
        pgrp = session = None
        try:
            with open(f'{proc_dir}/stat', encoding='utf-8') as statf:
                fields = statf.read().rsplit(')', 1)[1].split()
            pgrp = int(fields[2])
            session = int(fields[3])
        except (OSError, ValueError, IndexError):
            indeterminate = True
            continue
        record = {
            'pid': proc_pid,
            'argv': argv,
            'exe': exe,
            'cwd': cwd,
            'pgrp': pgrp,
            'session': session,
            'relevant': _is_relevant_process(argv, exe, cwd, root),
        }
        records.append(record)
    groups = set()
    for rec in records:
        if rec['relevant']:
            groups.add((rec['pgrp'], rec['session']))
    root_abs = os.path.abspath(root)
    probe_prefix = root_abs + '.qualification-probe'
    root_hint = os.path.basename(root)
    for rec in records:
        if not rec['relevant'] and (rec['pgrp'], rec['session']) in groups:
            rec['relevant'] = True
        if not rec['relevant']:
            cwd = rec.get('cwd') or ''
            if cwd == root_abs or cwd.startswith(root_abs + os.sep) or \
                    cwd == probe_prefix or \
                    cwd.startswith(probe_prefix + os.sep):
                rec['relevant'] = True
        if not rec['relevant']:
            joined = ' '.join(rec['argv'])
            exe_name = os.path.basename(rec['exe']) if rec['exe'] else ''
            argv_name = os.path.basename(rec['argv'][0])
            candidate = (
                any(tok in joined for tok in
                    ('perf', 'gradient_boosting', 'gb-scaling-pilot',
                     'seqvex', root_hint)) or
                exe_name in ('python3', 'python', 'perf', 'gradient_boosting'))
            shell_candidate = (
                exe_name in ('sh', 'dash', 'bash', 'busybox', 'sleep') or
                argv_name in ('sh', 'dash', 'bash', 'busybox', 'sleep'))
            if candidate or shell_candidate:
                try:
                    fds = os.listdir(f'{PROC_ROOT}/{rec["pid"]}/fd')
                except FileNotFoundError:
                    fds = []
                except OSError:
                    indeterminate = True
                    fds = []
                for fd in fds:
                    try:
                        target = os.readlink(f'{PROC_ROOT}/{rec["pid"]}/fd/{fd}')
                    except FileNotFoundError:
                        continue
                    except OSError:
                        indeterminate = True
                        continue
                    if root in target or 'gb-scaling-pilot' in target or \
                            target.endswith('/perf.data') or \
                            (shell_candidate and (
                                target == root_abs or
                                target.startswith(root_abs + os.sep) or
                                target == probe_prefix or
                                target.startswith(probe_prefix + os.sep))):
                        rec['relevant'] = True
                        break
        if rec['relevant']:
            relevant.append({
                'pid': rec['pid'],
                'comm': os.path.basename(rec['argv'][0]),
                'mode': _process_mode(rec['argv']),
            })
    if indeterminate:
        raise PilotError(3, 'process_observation_indeterminate',
                         details={'scanned': scanned})
    return {'relevant': relevant, 'scanned': scanned,
            'indeterminate': False, 'source': 'proc-scan'}


def _is_relevant_process(argv, exe, cwd, root):
    names = [os.path.basename(a) for a in argv if a]
    joined = ' '.join(argv)
    targets = set(names)
    if exe:
        targets.add(os.path.basename(exe))
    for name in targets:
        if name == 'gradient_boosting' or \
                name.startswith('gradient_boosting-') or \
                name.startswith('gradient_boosting_'):
            return True
    if any(a.endswith('gradient_boosting.rs') for a in argv):
        return True
    if 'gradient_boosting' in joined and '--bench' in argv:
        return True
    if targets & {'perf'}:
        if any(a in argv for a in ('record', 'script', 'report', 'inject')):
            if 'seqvex' in joined or 'gradient_boosting' in joined or \
                    any(a.endswith('perf.data') for a in argv):
                return True
    return False


def _process_mode(argv):
    for mode in ('profile-validate', 'mem-fit', 'profile', 'replay', 'fit'):
        if mode in argv:
            return mode
    if any(os.path.basename(a).startswith('gradient_boosting') for a in argv):
        return 'benchmark'
    if os.path.basename(argv[0]) == 'perf':
        return 'perf-probe'
    return 'relevant'


def _build_quiescence_observation(root):
    ev, _, _ = _require_loaded()
    obs = _observe_host_processes(root)
    if obs.get('indeterminate'):
        raise PilotError(3, 'quiescence_observation_indeterminate')
    if obs.get('relevant'):
        raise PilotError(3, 'host_not_quiescent',
                         details={'relevant': len(obs['relevant'])})
    result = {
        'status': 'positive_quiescent',
        'observed_utc': _now_utc(),
        'source': obs.get('source') or 'proc-scan',
    }
    try:
        ev.validate_quiescence_observation(result)
    except ev.EvidenceError as exc:
        raise _map_evidence_error(exc, 3)
    return result


def _acquire_ordered_locks(root):
    ev, _, _ = _require_loaded()
    return _safe_evidence_call(ev.acquire_ordered_locks, root)


def _probe_child_environment():
    return {
        'PATH': '/usr/local/bin:/usr/bin:/bin',
        'LC_ALL': 'C',
        'LANG': 'C',
        'PILOT_MAX_WORK': str(MAX_WORK),
        'PYTHONDONTWRITEBYTECODE': '1',
    }


def _require_executable_file(path, label, *, allow_symlink=False):
    if not isinstance(path, str) or not os.path.isabs(path):
        raise PilotError(4, label + '_invalid')
    try:
        lst = os.lstat(path)
    except OSError:
        raise PilotError(4, label + '_missing')
    if stat.S_ISLNK(lst.st_mode):
        if not allow_symlink:
            raise PilotError(4, label + '_symlink')
        try:
            st = os.stat(path)
        except OSError:
            raise PilotError(4, label + '_missing')
        if not stat.S_ISREG(st.st_mode) or not (st.st_mode & 0o111):
            raise PilotError(4, label + '_unsupported')
    elif not stat.S_ISREG(lst.st_mode) or not (lst.st_mode & 0o111):
        raise PilotError(4, label + '_unsupported')
    return os.path.realpath(path)


def _current_qualification_expectations(root, authority):
    ev, _, _ = _require_loaded()
    _require_profile_event_configured()
    meta = _load_candidate_build_metadata(root, authority)
    host_identity = _safe_evidence_call(ev._machine_id_digest)
    perf_path = shutil.which(PERF_BIN)
    if not perf_path:
        raise PilotError(4, 'perf_missing')
    perf_path = _require_executable_file(
        perf_path, 'perf', allow_symlink=True)
    res = _run_process([perf_path, '--version'], timeout=30)
    if res.returncode != 0 or not res.stdout.strip():
        raise PilotError(4, 'perf_version_unavailable')
    perf_version = res.stdout.strip().splitlines()[0]
    shell_path = shutil.which('sh')
    if not shell_path:
        raise PilotError(4, 'host_probe_shell_missing')
    shell_real = _require_executable_file(
        shell_path, 'host_probe_shell', allow_symlink=True)
    shell_info = _elf_inspect(shell_real)
    probe_base = root + '.qualification-probe'
    host_dir = os.path.join(probe_base, 'host')
    attr_dir = os.path.join(probe_base, 'attribution')
    host_perfdata = os.path.join(host_dir, 'host-probe.perf.data')
    attr_perfdata = os.path.join(attr_dir, 'validate.perf.data')
    host_command = [
        perf_path, 'record', '-k', 'CLOCK_MONOTONIC', '-T',
        '-e', PROFILE_EVENT, '-F', PROFILE_FREQ, '--strict-freq',
        '--call-graph', 'dwarf', '-o', host_perfdata, '--',
        shell_real, '-c', HOST_PROBE_SCRIPT]
    attr_command = [
        perf_path, 'record', '-k', 'CLOCK_MONOTONIC', '-T',
        '-e', PROFILE_EVENT, '-F', PROFILE_FREQ, '--strict-freq',
        '--call-graph', 'dwarf', '-o', attr_perfdata, '--',
        meta['exe_sym_path'], 'profile-validate', '--rows', '1536',
        '--profile', 'A']
    return {
        'host_identity': host_identity,
        'perf_identity': perf_path,
        'perf_version': perf_version,
        'perf_event': PROFILE_EVENT,
        'perf_frequency': PROFILE_FREQ,
        'host_command_argv': host_command,
        'attribution_command_argv': attr_command,
        'host_probe_dir': host_dir,
        'attribution_probe_dir': attr_dir,
        'host_probe_shell': shell_real,
        'host_probe_build_id': shell_info['build_id'],
        'exe_sym_path': meta['exe_sym_path'],
    }


def _gate_expectation_kwargs(expectations, kind):
    if kind == 'host-qualification':
        command_argv = expectations.get(
            'host_command_argv', expectations.get('command_argv'))
    else:
        command_argv = expectations.get(
            'attribution_command_argv', expectations.get('command_argv'))
    if command_argv is None:
        raise PilotError(4, 'qualification_command_expectation_missing')
    return {
        'expected_host_identity': expectations['host_identity'],
        'expected_perf_identity': expectations['perf_identity'],
        'expected_perf_version': expectations['perf_version'],
        'expected_perf_event': expectations['perf_event'],
        'expected_perf_frequency': expectations['perf_frequency'],
        'expected_command_argv': command_argv,
    }


def _find_qualification_digests(root, kind):
    qdir = os.path.join(root, 'qualification')
    lst = ev_lstat(qdir)
    if lst is None:
        return []
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise PilotError(4, 'qualification_namespace_unsupported')
    try:
        names = sorted(os.listdir(qdir))
    except OSError:
        raise PilotError(4, 'qualification_namespace_unreadable')
    prefix = kind + '-'
    found = []
    for name in names:
        if name.startswith(prefix) and name.endswith('.txt'):
            digest = name[len(prefix):-4]
            if re.fullmatch(r'[0-9a-f]{64}', digest):
                found.append(digest)
    return found


def _validate_qualification_for_kind(root, kind, expectations):
    ev, _, _ = _require_loaded()
    digests = _find_qualification_digests(root, kind)
    if not digests:
        raise PilotError(3, kind + '_missing')
    kwargs = _gate_expectation_kwargs(expectations, kind)
    last_code = 'qualification_missing'
    for digest in digests:
        try:
            result = ev.validate_qualification_gate(
                root, kind, qualification_sha256=digest, **kwargs)
            if result.get('ok'):
                return result
            last_code = result.get('reason', last_code)
        except ev.EvidenceError as exc:
            last_code = _ev_code(exc)
    raise PilotError(3, kind + '_gate_refused', details={
        'cause_code': last_code})


def _publish_qualification(root, kind, context, expectations, lock=None):
    ev, _, _ = _require_loaded()
    own_lock = None
    try:
        if lock is None:
            own_lock = _safe_evidence_call(
                ev.acquire_campaign_lock, root, 'exclusive')
            use_lock = own_lock
        else:
            use_lock = lock
        receipt = _safe_evidence_call(
            ev.build_qualification_receipt_bytes, kind,
            approval_bytes=context['approval_bytes'],
            campaign_root=root,
            host_identity=context['host_identity'],
            perf_identity=context['perf_identity'],
            perf_version=context['perf_version'],
            perf_event=context['perf_event'],
            perf_frequency=context['perf_frequency'],
            command_argv=context['command_argv'],
            outcome=context['outcome'],
            created_utc=_now_utc())
        rec = _safe_evidence_call(
            ev.publish_qualification_receipt, root, kind, receipt,
            lock=use_lock)
        return rec
    finally:
        if own_lock is not None:
            own_lock.release()


def _write_probe_file(path, data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                     os.O_NOFOLLOW, 0o644)
    except OSError:
        raise PilotError(4, 'probe_evidence_write_failed')
    try:
        os.write(fd, data)
        os.fsync(fd)
    except OSError:
        raise PilotError(4, 'probe_evidence_write_failed')
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


PROBE_REFUSAL_SCHEMA = 'gb-scaling-pilot-probe-refusal-v1'
_PROBE_REFUSAL_TOKEN = re.compile(r'^[A-Za-z0-9_.:-]{1,160}$')
_HOST_REFUSAL_FILES = frozenset({
    'command.txt', 'refusal.txt', 'dryrun.txt', 'start.txt', 'end.txt',
    'exit-status.txt', 'stdout.log', 'stderr.log', 'host-probe.perf.data',
    'perf.version', 'perf.max_sample_rate', 'perf.header', 'perf.raw',
    'perf.script', 'metadata.txt', 'samples.txt', 'evidence.txt'})
_HOST_TIMEOUT_REFUSAL_FILES = frozenset({
    'command.txt', 'exit-status.txt', 'stdout.log', 'stderr.log',
    'start.txt', 'end.txt'})
_ATTRIBUTION_REFUSAL_FILES = frozenset({
    'command.txt', 'refusal.txt', 'start.txt', 'end.txt', 'exit-status.txt',
    'stdout.log', 'stderr.log', 'validate.perf.data', 'perf.version',
    'perf.max_sample_rate', 'perf.header', 'perf.raw', 'perf.script',
    'metadata.txt', 'samples.txt'})


def _probe_prefix(kind):
    if kind == 'host':
        return 'host_probe'
    if kind == 'attribution':
        return 'attribution_probe'
    raise PilotError(4, 'probe_kind_unsupported')


def _probe_state_indeterminate(kind, cause):
    return PilotError(4, _probe_prefix(kind) + '_state_indeterminate',
                      details={'cause': cause})


def _probe_refusal_bytes(kind, reason, cause=None):
    _probe_prefix(kind)
    if not isinstance(reason, str) or \
            not _PROBE_REFUSAL_TOKEN.fullmatch(reason):
        raise PilotError(4, 'probe_refusal_marker_invalid')
    lines = ['schema=' + PROBE_REFUSAL_SCHEMA, 'kind=' + kind,
             'reason=' + reason]
    if cause is not None:
        if not isinstance(cause, str) or \
                not _PROBE_REFUSAL_TOKEN.fullmatch(cause):
            raise PilotError(4, 'probe_refusal_marker_invalid')
        lines.append('cause=' + cause)
    return ('\n'.join(lines) + '\n').encode('utf-8')


def _write_probe_refusal(probe_dir, kind, reason, cause=None):
    _write_probe_file(os.path.join(probe_dir, 'refusal.txt'),
                      _probe_refusal_bytes(kind, reason, cause))


def _try_write_probe_refusal(probe_dir, kind, reason, cause=None):
    if not probe_dir:
        return
    try:
        lst = os.lstat(probe_dir)
    except OSError:
        return
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode) or \
            lst.st_uid != os.geteuid():
        return
    try:
        _write_probe_refusal(probe_dir, kind, reason, cause)
    except PilotError:
        pass


def _parse_probe_refusal_marker(raw, kind):
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise _probe_state_indeterminate(kind, 'refusal_marker_not_utf8')
    if not text or not text.endswith('\n'):
        raise _probe_state_indeterminate(kind, 'refusal_marker_malformed')
    fields = {}
    for line in text.splitlines():
        if '=' not in line:
            raise _probe_state_indeterminate(kind, 'refusal_marker_malformed')
        key, value = line.split('=', 1)
        if key in fields or key not in ('schema', 'kind', 'reason', 'cause'):
            raise _probe_state_indeterminate(kind, 'refusal_marker_malformed')
        fields[key] = value
    if fields.get('schema') != PROBE_REFUSAL_SCHEMA or \
            fields.get('kind') != kind:
        raise _probe_state_indeterminate(kind, 'refusal_marker_mismatch')
    if not _PROBE_REFUSAL_TOKEN.fullmatch(fields.get('reason', '')):
        raise _probe_state_indeterminate(kind, 'refusal_marker_malformed')
    if 'cause' in fields and \
            not _PROBE_REFUSAL_TOKEN.fullmatch(fields['cause']):
        raise _probe_state_indeterminate(kind, 'refusal_marker_malformed')
    return fields


def _validate_refusal_evidence_tree(probe_dir, kind, expected_command):
    try:
        names = sorted(os.listdir(probe_dir))
    except OSError:
        raise _probe_state_indeterminate(kind, 'probe_dir_unreadable')
    if 'result.txt' in names:
        raise PilotError(4, _probe_prefix(kind) + '_exists')
    if 'command.txt' not in names or 'refusal.txt' not in names:
        raise _probe_state_indeterminate(kind, 'refusal_evidence_incomplete')
    allowed = _HOST_REFUSAL_FILES if kind == 'host' \
        else _ATTRIBUTION_REFUSAL_FILES
    for name in names:
        path = os.path.join(probe_dir, name)
        try:
            lst = os.lstat(path)
        except OSError:
            raise _probe_state_indeterminate(kind, 'refusal_entry_unreadable')
        if stat.S_ISLNK(lst.st_mode) or lst.st_uid != os.geteuid():
            raise _probe_state_indeterminate(kind, 'refusal_entry_unsupported')
        if stat.S_ISREG(lst.st_mode):
            if name not in allowed:
                raise _probe_state_indeterminate(
                    kind, 'refusal_entry_unexpected_' + name)
        elif stat.S_ISDIR(lst.st_mode):
            if kind != 'host' or name != 'timeout-probe':
                raise _probe_state_indeterminate(
                    kind, 'refusal_directory_unexpected_' + name)
            try:
                subnames = sorted(os.listdir(path))
            except OSError:
                raise _probe_state_indeterminate(
                    kind, 'timeout_probe_dir_unreadable')
            for sub in subnames:
                spath = os.path.join(path, sub)
                try:
                    slst = os.lstat(spath)
                except OSError:
                    raise _probe_state_indeterminate(
                        kind, 'timeout_probe_entry_unreadable')
                if stat.S_ISLNK(slst.st_mode) or \
                        slst.st_uid != os.geteuid() or \
                        not stat.S_ISREG(slst.st_mode) or \
                        sub not in _HOST_TIMEOUT_REFUSAL_FILES:
                    raise _probe_state_indeterminate(
                        kind, 'timeout_probe_entry_unexpected_' + sub)
        else:
            raise _probe_state_indeterminate(kind, 'refusal_entry_unsupported')
    try:
        cmd_raw = _read_regular_nofollow(
            os.path.join(probe_dir, 'command.txt'), 'probe command')
        parsed = json.loads(cmd_raw.decode('utf-8'))
    except (PilotError, UnicodeDecodeError, ValueError):
        raise _probe_state_indeterminate(kind, 'command_evidence_invalid')
    if not isinstance(parsed, list) or parsed != list(expected_command):
        raise _probe_state_indeterminate(kind, 'command_evidence_mismatch')
    try:
        marker_raw = _read_regular_nofollow(
            os.path.join(probe_dir, 'refusal.txt'), 'probe refusal')
    except PilotError:
        raise _probe_state_indeterminate(kind, 'refusal_marker_unreadable')
    _parse_probe_refusal_marker(marker_raw, kind)


def _probe_has_applicable_qualification_receipt(
        root, authority, kind, expectations):
    ev, _, _ = _require_loaded()
    qualification_kind = ('host-qualification' if kind == 'host'
                          else 'attribution-validation')
    qdir = os.path.join(root, 'qualification')
    lst = ev_lstat(qdir)
    if lst is None:
        return False
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise _probe_state_indeterminate(
            kind, 'qualification_namespace_unsupported')
    try:
        names = sorted(os.listdir(qdir))
    except OSError:
        raise _probe_state_indeterminate(
            kind, 'qualification_namespace_unreadable')
    approval = authority.get('approval')
    if not isinstance(approval, dict):
        raise _probe_state_indeterminate(kind, 'campaign_authority_invalid')
    command_argv = expectations[
        'host_command_argv' if kind == 'host'
        else 'attribution_command_argv']
    expected_record = {
        'campaign_id': approval['campaign_id'],
        'campaign_root': authority['root'],
        'approval_sha256': approval['sha256'],
        'candidate_fingerprint_sha256':
            approval['candidate_fingerprint_sha256'],
        'source_bundle_sha256': approval['source_bundle_sha256'],
        'exe_ord_sha256': approval['exe_ord_sha256'],
        'exe_sym_sha256': approval['exe_sym_sha256'],
        'host_identity': expectations['host_identity'],
        'perf_identity': expectations['perf_identity'],
        'perf_version': expectations['perf_version'],
        'perf_event': expectations['perf_event'],
        'perf_frequency': expectations['perf_frequency'],
        'command_b64': ev.encode_command_argv(command_argv),
    }
    expected_key = ev._qualification_applicability_key(
        qualification_kind, expected_record)
    other_kind = ('attribution-validation' if kind == 'host'
                  else 'host-qualification')
    same_pattern = re.compile(
        r'^' + re.escape(qualification_kind) + r'-[0-9a-f]{64}\.txt$')
    other_pattern = re.compile(
        r'^' + re.escape(other_kind) + r'-[0-9a-f]{64}\.txt$')
    for name in names:
        path = os.path.join(qdir, name)
        if other_pattern.fullmatch(name):
            continue
        if not same_pattern.fullmatch(name):
            raise _probe_state_indeterminate(
                kind, 'qualification_record_unidentifiable')
        try:
            data = _read_regular_nofollow(path, 'qualification receipt')
            parsed = ev.parse_qualification_receipt_bytes(
                qualification_kind, data,
                approval_bytes=authority['approval_bytes'],
                expected_root=authority['root'])
        except (PilotError, ev.EvidenceError):
            raise _probe_state_indeterminate(
                kind, 'qualification_receipt_indeterminate')
        if ev._qualification_applicability_key(
                qualification_kind, parsed) == expected_key:
            return True
    return False


def _fsync_directory(path):
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _archive_refusal_probe(probe_dir):
    archive_root = probe_dir + '.refused'
    if os.path.lexists(archive_root):
        try:
            lst = os.lstat(archive_root)
        except OSError:
            raise PilotError(4, 'probe_archive_failed',
                             details={'cause': 'archive_parent_unreadable'})
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode) or \
                lst.st_uid != os.geteuid():
            raise PilotError(4, 'probe_archive_failed',
                             details={'cause': 'archive_parent_unsupported'})
    else:
        try:
            os.mkdir(archive_root, 0o700)
        except OSError:
            raise PilotError(4, 'probe_archive_failed',
                             details={'cause': 'archive_parent_create_failed'})
    dest_parent = None
    for idx in range(1, 10000):
        candidate = os.path.join(archive_root, 'archive-%04d' % idx)
        try:
            os.mkdir(candidate, 0o700)
        except FileExistsError:
            continue
        except OSError:
            raise PilotError(4, 'probe_archive_failed',
                             details={'cause': 'archive_dir_create_failed'})
        dest_parent = candidate
        break
    if dest_parent is None:
        raise PilotError(4, 'probe_archive_failed',
                         details={'cause': 'archive_slot_exhausted'})
    dest = os.path.join(dest_parent, 'probe')
    if os.path.lexists(dest):
        try:
            os.rmdir(dest_parent)
        except OSError:
            pass
        raise PilotError(4, 'probe_archive_failed',
                         details={'cause': 'archive_destination_exists'})
    try:
        os.rename(probe_dir, dest)
    except OSError:
        try:
            os.rmdir(dest_parent)
        except OSError:
            pass
        raise PilotError(4, 'probe_archive_failed',
                         details={'cause': 'archive_rename_failed'})
    try:
        _fsync_directory(dest_parent)
        _fsync_directory(archive_root)
        _fsync_directory(os.path.dirname(archive_root))
    except OSError:
        raise PilotError(4, 'probe_archive_failed',
                         details={'cause': 'archive_fsync_failed'})


def _prepare_probe_location(root, authority, kind, expectations):
    probe_dir = expectations[
        'host_probe_dir' if kind == 'host' else 'attribution_probe_dir']
    command = expectations[
        'host_command_argv' if kind == 'host'
        else 'attribution_command_argv']
    parent = os.path.dirname(probe_dir)
    if not parent:
        raise PilotError(4, 'probe_evidence_parent_unsupported')
    if os.path.lexists(parent):
        try:
            plst = os.lstat(parent)
        except OSError:
            raise PilotError(4, 'probe_evidence_parent_unsupported')
        if stat.S_ISLNK(plst.st_mode) or not stat.S_ISDIR(plst.st_mode) or \
                plst.st_uid != os.geteuid():
            raise PilotError(4, 'probe_evidence_parent_unsupported')
    if os.path.lexists(probe_dir):
        try:
            dlst = os.lstat(probe_dir)
        except OSError:
            raise _probe_state_indeterminate(kind, 'probe_dir_unreadable')
        if stat.S_ISLNK(dlst.st_mode) or not stat.S_ISDIR(dlst.st_mode) or \
                dlst.st_uid != os.geteuid():
            raise _probe_state_indeterminate(kind, 'probe_dir_unsupported')
        _validate_refusal_evidence_tree(probe_dir, kind, command)
        if _probe_has_applicable_qualification_receipt(
                root, authority, kind, expectations):
            raise PilotError(4, _probe_prefix(kind) + '_exists')
        _archive_refusal_probe(probe_dir)
    if not os.path.lexists(parent):
        try:
            os.makedirs(parent)
        except FileExistsError:
            pass
        except OSError:
            raise PilotError(4, 'probe_evidence_parent_unsupported')
        try:
            plst = os.lstat(parent)
        except OSError:
            raise PilotError(4, 'probe_evidence_parent_unsupported')
        if stat.S_ISLNK(plst.st_mode) or not stat.S_ISDIR(plst.st_mode) or \
                plst.st_uid != os.geteuid():
            raise PilotError(4, 'probe_evidence_parent_unsupported')
    try:
        os.mkdir(probe_dir, 0o755)
    except FileExistsError:
        raise PilotError(4, _probe_prefix(kind) + '_exists')
    except OSError:
        raise PilotError(4, 'probe_evidence_dir_failed')
    return probe_dir


def _parse_probe_samples(samples_path):
    data = _read_regular_nofollow(samples_path, 'probe samples').decode(
        'utf-8', 'replace')
    samples = 0
    stacks = 0
    for line in data.splitlines():
        line = line.strip()
        if not line.startswith('sample '):
            continue
        samples += 1
        fields = {}
        for token in line.split():
            if '=' in token:
                key, value = token.split('=', 1)
                fields[key] = value
        if fields.get('frames_b64'):
            try:
                frames = json.loads(base64.b64decode(
                    fields['frames_b64']).decode('utf-8'))
            except Exception:
                raise PilotError(4, 'host_probe_frames_malformed')
            if isinstance(frames, list) and len(frames) > 1:
                stacks += 1
        elif '|' in fields.get('stack', ''):
            stacks += 1
    return samples, stacks


def _host_probe_validate_evidence(probe_dir, expectations, samples_path,
                                  meta_path):
    meta_bytes = _read_regular_nofollow(meta_path, 'host probe metadata')
    meta = _parse_kv(meta_bytes)
    if meta.get('clockid') != 'CLOCK_MONOTONIC':
        return 'host_probe_clockid_mismatch'
    if (meta.get('build_id') or '').lower() != \
            (expectations['host_probe_build_id'] or '').lower():
        return 'host_probe_build_id_mismatch'
    if meta.get('lost_events') in (None, ''):
        return 'host_probe_lost_events_missing'
    try:
        lost = int(meta['lost_events'])
        if lost < 0:
            raise ValueError
    except (TypeError, ValueError):
        return 'host_probe_lost_events_malformed'
    if meta.get('loss_error'):
        return 'host_probe_loss_evidence_incomplete'
    if lost != 0:
        return 'host_probe_lost_events_nonzero'
    for key in ('requested_event', 'recorded_event'):
        if meta.get(key) != expectations['perf_event']:
            return 'host_probe_event_mismatch'
    try:
        req_freq = float(expectations['perf_frequency'])
    except (TypeError, ValueError):
        return 'host_probe_requested_freq_malformed'
    for key in ('requested_freq_hz', 'recorded_freq_hz'):
        try:
            value = float(meta.get(key, ''))
        except (TypeError, ValueError):
            return 'host_probe_freq_malformed'
        if abs(value - req_freq) > 1e-6:
            return 'host_probe_freq_mismatch'
    unit = meta.get('period_units')
    if unit not in ('cycles', 'ns'):
        return 'host_probe_period_units_missing'
    event_l = str(expectations['perf_event']).lower()
    if 'cycles' in event_l and unit != 'cycles':
        return 'host_probe_period_units_mismatch'
    if ('cpu-clock' in event_l or 'task-clock' in event_l) and unit != 'ns':
        return 'host_probe_period_units_mismatch'
    if meta.get('max_sample_rate_hz') not in (None, ''):
        try:
            max_rate = float(meta['max_sample_rate_hz'])
        except (TypeError, ValueError):
            return 'host_probe_max_sample_rate_malformed'
        if req_freq > max_rate:
            return 'host_probe_freq_exceeds_max_rate'
    samples, stacks = _parse_probe_samples(samples_path)
    if samples <= 0:
        return 'host_probe_no_samples'
    if stacks <= 0:
        return 'host_probe_no_callchain_stacks'
    _write_probe_file(
        os.path.join(probe_dir, 'evidence.txt'),
        f'host_probe_samples={samples}\nhost_probe_stacks={stacks}\n'
        f'host_probe_lost_events={lost}\nhost_probe_metadata=ok\n')
    return None


def _proc_stat_tokens(pid):
    with open(f'{PROC_ROOT}/{pid}/stat', encoding='utf-8') as statf:
        return statf.read().rsplit(')', 1)[1].split()


def _capture_process_identity(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError('child pid invalid')
    start_time = _proc_start_time(pid)
    pgid, sid = _proc_group_ids(pid)
    if not isinstance(start_time, str) or not start_time or \
            start_time == 'unknown':
        raise ValueError('child start time invalid')
    if isinstance(pgid, bool) or isinstance(sid, bool) or \
            not isinstance(pgid, int) or not isinstance(sid, int) or \
            pgid <= 0 or sid <= 0:
        raise ValueError('child group identity invalid')
    return {'pid': pid, 'start_time': start_time, 'pgid': pgid, 'sid': sid}


def _valid_child_identity(identity, pid=None):
    if not isinstance(identity, dict):
        return False
    proc_pid = identity.get('pid')
    pgid = identity.get('pgid')
    sid = identity.get('sid')
    start_time = identity.get('start_time')
    if isinstance(proc_pid, bool) or not isinstance(proc_pid, int) or \
            proc_pid <= 0:
        return False
    if isinstance(pgid, bool) or not isinstance(pgid, int) or pgid <= 0:
        return False
    if isinstance(sid, bool) or not isinstance(sid, int) or sid <= 0:
        return False
    if pgid != proc_pid or sid != proc_pid:
        return False
    if pid is not None and proc_pid != pid:
        return False
    if not isinstance(start_time, str) or not start_time or \
            start_time == 'unknown':
        return False
    return True


def _verify_child_group_termination(identity):
    if not _valid_child_identity(identity):
        return {'state': 'indeterminate',
                'reason': 'child_identity_unavailable'}
    pid = identity['pid']
    pgid = identity['pgid']
    sid = identity['sid']
    start = identity['start_time']
    try:
        names = sorted(os.listdir(PROC_ROOT))
    except OSError:
        return {'state': 'indeterminate',
                'reason': 'process_namespace_unreadable'}
    survivors = []
    leader_reused = False
    indeterminate = False
    for name in names:
        if not name.isdigit():
            continue
        proc_pid = int(name)
        if proc_pid <= 0:
            continue
        proc_dir = os.path.join(PROC_ROOT, name)
        try:
            lst = os.lstat(proc_dir)
        except FileNotFoundError:
            continue
        except OSError:
            indeterminate = True
            continue
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
            indeterminate = True
            continue
        try:
            with open(os.path.join(proc_dir, 'stat'),
                      encoding='utf-8') as statf:
                fields = statf.read().rsplit(')', 1)[1].split()
        except FileNotFoundError:
            continue
        except OSError:
            indeterminate = True
            continue
        try:
            pstate = fields[0]
            pgrp = int(fields[2])
            session = int(fields[3])
            pstart = fields[19]
        except (ValueError, IndexError):
            indeterminate = True
            continue
        if pstate in ('Z', 'X', 'x'):
            continue
        if proc_pid == pid:
            if pstart == start:
                survivors.append({'pid': proc_pid, 'role': 'leader',
                                  'start_time': pstart})
            else:
                leader_reused = True
            continue
        if pgrp == pgid or session == sid:
            if lst.st_uid != os.geteuid():
                indeterminate = True
            else:
                survivors.append({'pid': proc_pid, 'role': 'member',
                                  'pgrp': pgrp, 'session': session,
                                  'start_time': pstart})
    if survivors:
        if leader_reused:
            return {'state': 'indeterminate',
                    'reason': 'numeric_identity_reused_membership_ambiguous',
                    'reused_numeric_pid': True}
        return {'state': 'survivor', 'survivors': survivors,
                'reused_numeric_pid': False}
    if indeterminate:
        return {'state': 'indeterminate',
                'reason': 'process_evidence_indeterminate'}
    return {'state': 'terminated', 'reused_numeric_pid': leader_reused}


_GROUP_TERMINATION_REASONS = frozenset({
    'child_identity_unavailable',
    'process_namespace_unreadable',
    'numeric_identity_reused_membership_ambiguous',
    'process_evidence_indeterminate',
})
_START_TIME_TOKEN = re.compile(r'[0-9]+')


def _validate_group_termination_result(verification, identity):
    if not isinstance(verification, dict):
        return None, 'group_termination_malformed'
    state = verification.get('state')
    if state == 'terminated':
        if set(verification) != {'state', 'reused_numeric_pid'} or \
                not isinstance(verification.get('reused_numeric_pid'), bool):
            return None, 'group_termination_malformed'
        return 'terminated', None
    if state == 'indeterminate':
        reason = verification.get('reason')
        if not isinstance(reason, str) or \
                reason not in _GROUP_TERMINATION_REASONS:
            return None, 'group_termination_malformed'
        keys = set(verification)
        if keys == {'state', 'reason', 'reused_numeric_pid'}:
            if reason != 'numeric_identity_reused_membership_ambiguous' or \
                    verification.get('reused_numeric_pid') is not True:
                return None, 'group_termination_malformed'
        elif keys != {'state', 'reason'}:
            return None, 'group_termination_malformed'
        if reason == 'numeric_identity_reused_membership_ambiguous' and \
                keys != {'state', 'reason', 'reused_numeric_pid'}:
            return None, 'group_termination_malformed'
        return 'indeterminate', reason
    if state == 'survivor':
        if set(verification) != {'state', 'survivors',
                                 'reused_numeric_pid'} or \
                verification.get('reused_numeric_pid') is not False:
            return None, 'group_termination_malformed'
        survivors = verification.get('survivors')
        if not isinstance(survivors, list) or not survivors:
            return None, 'group_termination_malformed'
        seen = set()
        for record in survivors:
            if not isinstance(record, dict):
                return None, 'group_termination_malformed'
            role = record.get('role')
            pid = record.get('pid')
            if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                return None, 'group_termination_malformed'
            start_time = record.get('start_time')
            if not isinstance(start_time, str) or \
                    _START_TIME_TOKEN.fullmatch(start_time) is None:
                return None, 'group_termination_malformed'
            if role == 'leader':
                if set(record) != {'pid', 'role', 'start_time'} or \
                        pid != identity['pid'] or \
                        start_time != identity['start_time']:
                    return None, 'group_termination_malformed'
            elif role == 'member':
                if set(record) != {'pid', 'role', 'pgrp', 'session',
                                   'start_time'} or pid == identity['pid']:
                    return None, 'group_termination_malformed'
                pgrp = record.get('pgrp')
                session = record.get('session')
                if isinstance(pgrp, bool) or not isinstance(pgrp, int) or \
                        pgrp <= 0 or isinstance(session, bool) or \
                        not isinstance(session, int) or session <= 0:
                    return None, 'group_termination_malformed'
                if pgrp != identity['pgid'] and session != identity['sid']:
                    return None, 'group_termination_malformed'
            else:
                return None, 'group_termination_malformed'
            if pid in seen:
                return None, 'group_termination_malformed'
            seen.add(pid)
        return 'survivor', None
    return None, ('group_termination_unknown_state'
                  if isinstance(state, str) and state
                  else 'group_termination_malformed')


def _run_host_timeout_probe(root, expectations, probe_dir):
    timeout_dir = os.path.join(probe_dir, 'timeout-probe')
    os.makedirs(timeout_dir, exist_ok=False)
    command = [expectations['host_probe_shell'], '-c', 'sleep 30']
    try:
        child = _launch_child(command, timeout_dir,
                              _probe_child_environment(), 1)
    except PilotError as exc:
        if exc.code == PROCESS_LIFECYCLE_UNSUPPORTED:
            raise
        raise PilotError(4, 'host_timeout_probe_launch_failed',
                         details={'cause_code': exc.code})
    _write_probe_file(
        os.path.join(timeout_dir, 'command.txt'),
        json.dumps(command, separators=(',', ':')) + '\n')
    timed_out = child.get('timed_out')
    signaled = child.get('signaled')
    exit_status = child.get('exit_status')
    _write_probe_file(
        os.path.join(timeout_dir, 'exit-status.txt'),
        f"{exit_status}\n")
    if not isinstance(timed_out, bool) or not isinstance(signaled, bool):
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'timeout_flags_malformed'})
    if isinstance(exit_status, bool) or not isinstance(exit_status, int):
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'exit_status_ambiguous'})
    if not timed_out:
        if signaled:
            raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                             details={'cause': 'signaled_without_timeout'})
        if exit_status < 0:
            return {'status': 'incomplete',
                    'reason': 'timeout_probe_signal_terminated_rc_' +
                              str(exit_status)}
        if exit_status == 0:
            return {'status': 'failed',
                    'reason': 'timeout_probe_not_timed_out'}
        raise PilotError(4, 'host_timeout_probe_process_failed',
                         details={'exit_status': exit_status})
    if signaled is not True or child.get('signal_verified') is not True:
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'signal_not_verified'})
    if exit_status >= 0:
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'timeout_exit_not_signal'})
    identity = {
        'pid': child.get('pid'),
        'pgid': child.get('pgid'),
        'sid': child.get('sid'),
        'start_time': child.get('start_time'),
    }
    if child.get('identity_verified') is not True or \
            not _valid_child_identity(identity):
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'child_identity_unverified'})
    verification = child.get('group_termination')
    if verification is None:
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'group_termination_missing'})
    if not isinstance(verification, dict):
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'group_termination_malformed'})
    vstate, vcause = _validate_group_termination_result(verification,
                                                        identity)
    if vstate is None:
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': vcause})
    if vstate == 'survivor':
        return {'status': 'failed',
                'reason': 'timeout_group_kill_failed'}
    if vstate == 'indeterminate':
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': vcause})
    _write_probe_file(
        os.path.join(timeout_dir, 'timeout.txt'),
        'timeout_group_kill=pass\n'
        f"reused_numeric_pid={str(verification.get('reused_numeric_pid')).lower()}\n")
    return {'status': 'pass'}


def _run_host_qualification_probe(root, authority, expectations):
    _require_profile_event_configured()
    _require_process_lifecycle_prerequisites()
    probe_dir = _prepare_probe_location(
        root, authority, 'host', expectations)
    _write_probe_file(
        os.path.join(probe_dir, 'command.txt'),
        json.dumps(expectations['host_command_argv'],
                   separators=(',', ':')) + '\n')

    def fail(reason):
        _write_probe_file(os.path.join(probe_dir, 'result.txt'),
                          f'outcome=failed\nreason={reason}\n')
        return {'outcome': 'failed', 'reason': reason}

    def refuse(code, reason):
        _write_probe_refusal(probe_dir, 'host', code, reason)
        raise PilotError(4, code, details={'reason': reason})

    sysctl = {}
    for path, code in (
            ('sys/kernel/perf_event_paranoid', 'perf_event_paranoid'),
            ('sys/kernel/kptr_restrict', 'kptr_restrict'),
            ('sys/kernel/perf_event_max_sample_rate',
             'perf_event_max_sample_rate')):
        try:
            with open(os.path.join(PROC_ROOT, path),
                      encoding='utf-8') as f:
                value = f.read().strip()
        except OSError:
            refuse('host_probe_prerequisite_unavailable',
                   code + '_unreadable')
        if not value.isdigit():
            refuse('host_probe_prerequisite_unavailable',
                   code + '_malformed')
        sysctl[code] = int(value)
        if code == 'perf_event_paranoid' and int(value) > 2:
            return fail('perf_event_paranoid_blocks_userspace')
        if code == 'perf_event_max_sample_rate' and \
                int(PROFILE_FREQ) > int(value):
            return fail('requested_freq_exceeds_max_sample_rate')
    try:
        dry = _run_process([
            expectations['perf_identity'], 'record', '--dry-run',
            '-k', 'CLOCK_MONOTONIC', '-T', '-e',
            expectations['perf_event'], '-F', expectations['perf_frequency'],
            '--strict-freq', '--call-graph', 'dwarf', '--', '/bin/true'],
            timeout=30)
    except PilotError as exc:
        _write_probe_file(os.path.join(probe_dir, 'dryrun.txt'),
                          f'reason=perf_dryrun_unavailable\n'
                          f'cause={exc.code}\n')
        _write_probe_refusal(probe_dir, 'host', 'host_probe_dryrun_failed',
                             exc.code)
        raise PilotError(4, 'host_probe_dryrun_failed',
                         details={'cause_code': exc.code})
    if dry.returncode != 0:
        _write_probe_file(
            os.path.join(probe_dir, 'dryrun.txt'),
            f'returncode={dry.returncode}\n'
            f'stdout={dry.stdout}\nstderr={dry.stderr}\n')
        _write_probe_refusal(probe_dir, 'host', 'host_probe_dryrun_failed',
                             'perf_dryrun_rc')
        raise PilotError(4, 'host_probe_dryrun_failed',
                         details={'returncode': dry.returncode})
    try:
        child = _launch_child(expectations['host_command_argv'], probe_dir,
                              _probe_child_environment(), 30)
    except PilotError as exc:
        if exc.code == PROCESS_LIFECYCLE_UNSUPPORTED:
            raise
        _write_probe_refusal(probe_dir, 'host', 'host_probe_launch_failed',
                             exc.code)
        raise PilotError(4, 'host_probe_launch_failed',
                         details={'cause_code': exc.code})
    _write_probe_file(os.path.join(probe_dir, 'start.txt'),
                      f"start_utc={child['started_utc']}\n")
    _write_probe_file(os.path.join(probe_dir, 'end.txt'),
                      f"end_utc={child['ended_utc']}\n")
    _write_probe_file(os.path.join(probe_dir, 'exit-status.txt'),
                      f"{child['exit_status']}\n")
    if child.get('timed_out'):
        _write_probe_file(os.path.join(probe_dir, 'result.txt'),
                          'outcome=incomplete\nreason=host_probe_timeout\n')
        return {'outcome': 'incomplete', 'reason': 'host_probe_timeout'}
    exit_status = child.get('exit_status')
    if isinstance(exit_status, bool) or not isinstance(exit_status, int):
        refuse('host_probe_exit_status_ambiguous', 'exit_status_not_integer')
    if exit_status < 0:
        reason = 'host_probe_signal_terminated_rc_' + str(exit_status)
        _write_probe_file(os.path.join(probe_dir, 'result.txt'),
                          f'outcome=incomplete\nreason={reason}\n')
        return {'outcome': 'incomplete', 'reason': reason}
    if exit_status != 0:
        refuse('host_probe_process_failed',
               'host_probe_capture_rc_' + str(exit_status))
    def mark_refusal(exc):
        if exc.code == PROCESS_LIFECYCLE_UNSUPPORTED or \
                exc.code == 'probe_evidence_write_failed':
            return
        cause = None
        if exc.details:
            cause = exc.details.get('cause_code') or exc.details.get('cause')
        if isinstance(cause, str) and \
                _PROBE_REFUSAL_TOKEN.fullmatch(cause):
            _write_probe_refusal(probe_dir, 'host', exc.code, cause)
        else:
            _write_probe_refusal(probe_dir, 'host', exc.code)

    try:
        perfdata = None
        argv = expectations['host_command_argv']
        for idx, arg in enumerate(argv[:-1]):
            if arg == '-o':
                perfdata = argv[idx + 1]
                break
        if not perfdata or not os.path.isfile(perfdata) or \
                os.path.islink(perfdata) or os.path.getsize(perfdata) <= 0:
            raise PilotError(4, 'host_probe_perf_data_missing')
        _collect_profile_exports(probe_dir, expectations)
        meta_path = os.path.join(probe_dir, 'metadata.txt')
        samples_path = os.path.join(probe_dir, 'samples.txt')
        rc, _out, _err = _run_parser([
            'normalize', os.path.join(probe_dir, 'perf.header'),
            os.path.join(probe_dir, 'perf.script'), meta_path, samples_path,
            expectations['perf_event'], expectations['perf_frequency'],
            os.path.join(probe_dir, 'perf.raw')])
        if rc != 0:
            raise PilotError(4, 'host_probe_normalize_failed')
    except PilotError as exc:
        mark_refusal(exc)
        raise
    problem = _host_probe_validate_evidence(
        probe_dir, expectations, samples_path, meta_path)
    if problem is not None:
        return fail(problem)
    try:
        timeout_result = _run_host_timeout_probe(
            root, expectations, probe_dir)
    except PilotError as exc:
        mark_refusal(exc)
        raise
    if timeout_result['status'] == 'incomplete':
        reason = timeout_result['reason']
        _write_probe_file(
            os.path.join(probe_dir, 'result.txt'),
            f'outcome=incomplete\nreason={reason}\n')
        return {'outcome': 'incomplete', 'reason': reason}
    if timeout_result['status'] == 'failed':
        return fail(timeout_result['reason'])
    if timeout_result['status'] != 'pass':
        raise PilotError(4, 'host_timeout_probe_state_indeterminate',
                         details={'cause': 'timeout_status_unknown'})
    _write_probe_file(os.path.join(probe_dir, 'result.txt'),
                      'outcome=success\n')
    return {'outcome': 'success', 'reason': 'host_probe_complete'}


def _acquire_host_qualification_context(root, authority, expectations):
    probe = _run_host_qualification_probe(root, authority, expectations)
    return {
        'approval_bytes': authority['approval_bytes'],
        'host_identity': expectations['host_identity'],
        'perf_identity': expectations['perf_identity'],
        'perf_version': expectations['perf_version'],
        'perf_event': expectations['perf_event'],
        'perf_frequency': expectations['perf_frequency'],
        'command_argv': expectations['host_command_argv'],
        'outcome': probe['outcome'],
    }


def command_qualify_host(root, opts):
    ev, _, _ = _require_loaded()
    authority = _validate_established_identity(root)
    _require_profile_event_configured()
    _require_process_lifecycle_prerequisites()
    _load_candidate_build_metadata(root, authority)
    expectations = _current_qualification_expectations(root, authority)
    locks = _acquire_ordered_locks(root)
    try:
        campaign_lock = locks[0]
        _build_quiescence_observation(root)
        context = _acquire_host_qualification_context(
            root, authority, expectations)
        rec = _publish_qualification(
            root, 'host-qualification', context, expectations,
            lock=campaign_lock)
        try:
            _validate_qualification_for_kind(
                root, 'host-qualification', expectations)
        except PilotError as exc:
            _emit({'result': 'qualification_published',
                   'qualification_sha256': rec['sha256'],
                   'outcome': context['outcome'],
                   'gate_passed': False})
            cause = exc.details.get('cause_code', exc.code) \
                if exc.details else exc.code
            raise PilotError(
                4, 'qualification_failed',
                details={'cause_code': cause})
        _emit({'result': 'qualification_published',
               'qualification_sha256': rec['sha256'],
               'outcome': context['outcome'],
               'gate_passed': True})
        return 0
    finally:
        for lock in reversed(locks):
            try:
                lock.release()
            except Exception:
                pass


def _run_attribution_validation_probe(root, authority, exe_sym,
                                      expectations):
    _require_profile_event_configured()
    _require_process_lifecycle_prerequisites()
    probe_dir = _prepare_probe_location(
        root, authority, 'attribution', expectations)
    command = list(expectations['attribution_command_argv'])
    _write_probe_file(os.path.join(probe_dir, 'command.txt'),
                      json.dumps(command, separators=(',', ':')) + '\n')
    try:
        child = _launch_child(command, probe_dir,
                              _probe_child_environment(), TIMEOUT_SECONDS)
    except PilotError as exc:
        if exc.code == PROCESS_LIFECYCLE_UNSUPPORTED:
            raise
        _write_probe_refusal(probe_dir, 'attribution',
                             'attribution_probe_launch_failed', exc.code)
        raise PilotError(4, 'attribution_probe_launch_failed',
                         details={'cause_code': exc.code})
    _write_probe_file(os.path.join(probe_dir, 'start.txt'),
                      f"start_utc={child['started_utc']}\n")
    _write_probe_file(os.path.join(probe_dir, 'end.txt'),
                      f"end_utc={child['ended_utc']}\n")
    exit_status = child.get('exit_status')
    _write_probe_file(os.path.join(probe_dir, 'exit-status.txt'),
                      f"{exit_status}\n")
    if child.get('timed_out'):
        return {'outcome': 'incomplete', 'reason': 'probe_timeout'}
    if isinstance(exit_status, bool) or not isinstance(exit_status, int):
        _write_probe_refusal(probe_dir, 'attribution',
                             'attribution_probe_exit_status_ambiguous',
                             'exit_status_not_integer')
        raise PilotError(4, 'attribution_probe_exit_status_ambiguous')
    if exit_status < 0:
        return {'outcome': 'incomplete',
                'reason': 'probe_signal_terminated_rc_' + str(exit_status)}
    if exit_status != 0:
        _write_probe_refusal(probe_dir, 'attribution',
                             'attribution_probe_process_failed',
                             'probe_capture_rc_' + str(exit_status))
        raise PilotError(4, 'attribution_probe_process_failed',
                         details={'exit_status': exit_status})
    try:
        perfdata = None
        for idx, arg in enumerate(command[:-1]):
            if arg == '-o':
                perfdata = command[idx + 1]
                break
        if not perfdata or not os.path.isfile(perfdata) or \
                os.path.islink(perfdata) or os.path.getsize(perfdata) <= 0:
            raise PilotError(4, 'attribution_probe_perf_data_missing')
        _collect_profile_exports(probe_dir, expectations)
        meta_path = os.path.join(probe_dir, 'metadata.txt')
        samples_path = os.path.join(probe_dir, 'samples.txt')
        rc, _out, _err = _run_parser([
            'normalize', os.path.join(probe_dir, 'perf.header'),
            os.path.join(probe_dir, 'perf.script'), meta_path, samples_path,
            expectations['perf_event'], expectations['perf_frequency'],
            os.path.join(probe_dir, 'perf.raw')])
        if rc != 0:
            raise PilotError(4, 'attribution_probe_normalize_failed')
        info = _elf_inspect(exe_sym)
        return {'outcome': 'completed', 'markers':
                os.path.join(probe_dir, 'stdout.log'),
                'samples': samples_path, 'meta': meta_path,
                'build_id': info['build_id']}
    except PilotError as exc:
        if exc.code == PROCESS_LIFECYCLE_UNSUPPORTED or \
                exc.code == 'probe_evidence_write_failed':
            raise
        cause = None
        if exc.details:
            cause = exc.details.get('cause_code') or exc.details.get('cause')
        if isinstance(cause, str) and \
                _PROBE_REFUSAL_TOKEN.fullmatch(cause):
            _write_probe_refusal(probe_dir, 'attribution', exc.code, cause)
        else:
            _write_probe_refusal(probe_dir, 'attribution', exc.code)
        raise


def _acquire_attribution_validation_context(root, authority, expectations):
    _require_profile_event_configured()
    _require_process_lifecycle_prerequisites()
    build_meta = _load_candidate_build_metadata(root, authority)
    probe = _run_attribution_validation_probe(
        root, authority, build_meta['exe_sym_path'], expectations)
    probe_dir = expectations.get('attribution_probe_dir')
    if probe['outcome'] in ('failed', 'incomplete'):
        outcome = probe['outcome']
    else:
        try:
            rc, stdout, stderr = _run_parser([
                'validate-report', probe['markers'], probe['samples'],
                probe['meta'], probe['build_id']])
            parsed = _parse_kv(stdout)
            if rc not in (0, 4) or not parsed:
                raise PilotError(4, 'attribution_report_unavailable')
        except PilotError as exc:
            if exc.code == PROCESS_LIFECYCLE_UNSUPPORTED:
                raise
            cause = None
            if exc.details:
                cause = (exc.details.get('cause_code') or
                         exc.details.get('cause'))
            _try_write_probe_refusal(
                probe_dir, 'attribution',
                exc.code if _PROBE_REFUSAL_TOKEN.fullmatch(exc.code)
                else 'attribution_report_unavailable', cause)
            raise
        if rc == 0 and parsed.get('structural_status') == 'pass' and \
                parsed.get('lost_events') == '0' and \
                parsed.get('v2_status') == 'pass' and \
                parsed.get('attribution_status') != 'invalid':
            outcome = 'success'
        else:
            outcome = 'failed'
    context = {
        'approval_bytes': authority['approval_bytes'],
        'host_identity': expectations['host_identity'],
        'perf_identity': expectations['perf_identity'],
        'perf_version': expectations['perf_version'],
        'perf_event': expectations['perf_event'],
        'perf_frequency': expectations['perf_frequency'],
        'command_argv': expectations['attribution_command_argv'],
        'outcome': outcome,
    }
    probe_dir = expectations.get('attribution_probe_dir')
    if probe_dir and os.path.isdir(probe_dir):
        _write_probe_file(
            os.path.join(probe_dir, 'result.txt'), f'outcome={outcome}\n')
    return context


def command_validate_attribution(root, opts):
    ev, _, _ = _require_loaded()
    authority = _validate_established_identity(root)
    _require_profile_event_configured()
    _require_process_lifecycle_prerequisites()
    _load_candidate_build_metadata(root, authority)
    expectations = _current_qualification_expectations(root, authority)
    _validate_qualification_for_kind(root, 'host-qualification', expectations)
    locks = _acquire_ordered_locks(root)
    try:
        campaign_lock = locks[0]
        _build_quiescence_observation(root)
        context = _acquire_attribution_validation_context(
            root, authority, expectations)
        rec = _publish_qualification(
            root, 'attribution-validation', context, expectations,
            lock=campaign_lock)
        try:
            _validate_qualification_for_kind(
                root, 'attribution-validation', expectations)
        except PilotError as exc:
            _emit({'result': 'qualification_published',
                   'qualification_sha256': rec['sha256'],
                   'outcome': context['outcome'],
                   'gate_passed': False})
            cause = exc.details.get('cause_code', exc.code) \
                if exc.details else exc.code
            raise PilotError(
                4, 'attribution_validation_failed',
                details={'cause_code': cause})
        _emit({'result': 'qualification_published',
               'qualification_sha256': rec['sha256'],
               'outcome': context['outcome'],
               'gate_passed': True})
        return 0
    finally:
        for lock in reversed(locks):
            try:
                lock.release()
            except Exception:
                pass


def _capture_predecessor_binding(assessment, seq_id):
    ev, _, _ = _require_loaded()
    if seq_id == '01':
        return 'none'
    prev_seq = ev.canonical_seq_id(int(seq_id, 10) - 1)
    prev = assessment['cells'][prev_seq].get('accepted_record')
    if prev is None:
        raise PilotError(3, 'predecessor_missing')
    return ev.compute_predecessor_binding(
        prev_seq, prev['attempt_id'], prev['identity_sha256'],
        prev['manifest_sha256'])


def _capture_command(cell, seq_id, authority, root, meta,
                     expectations):
    ev, _, _ = _require_loaded()
    tokens = _parse_capture_tokens(cell)
    kind = tokens.get('kind')
    if kind not in ev.CAPTURE_REQUIRED_ARTIFACTS:
        raise PilotError(4, 'capture_kind_unknown')
    exe_ord = meta['exe_ord_path']
    exe_sym = meta['exe_sym_path']
    if kind == 'legacy':
        mode = tokens.get('mode')
        if mode not in ('timing', 'memory'):
            raise PilotError(4, 'legacy_mode_invalid')
        return [exe_ord, mode]
    if kind == 'timing':
        rows = tokens.get('rows')
        profile = tokens.get('profile')
        if not rows or not rows.isdigit() or profile not in DEFAULT_PROFILES:
            raise PilotError(4, 'timing_cell_invalid')
        return [exe_ord, 'fit', '--rows', rows, '--profile', profile]
    if kind == 'memory':
        rows = tokens.get('rows')
        profile = tokens.get('profile')
        if not rows or not rows.isdigit() or profile not in DEFAULT_PROFILES:
            raise PilotError(4, 'memory_cell_invalid')
        return [exe_ord, 'mem-fit', '--rows', rows, '--profile', profile]
    if kind == 'replay':
        rows = tokens.get('rows')
        profile = tokens.get('profile')
        if not rows or not rows.isdigit() or profile not in DEFAULT_PROFILES:
            raise PilotError(4, 'replay_cell_invalid')
        return [exe_ord, 'replay', '--rows', rows, '--profile', profile]
    if kind == 'profile':
        rows = tokens.get('rows')
        profile = tokens.get('profile')
        fits = tokens.get('fits') or str(PROFILE_FITS)
        if not rows or not rows.isdigit() or profile not in DEFAULT_PROFILES or \
                not fits.isdigit():
            raise PilotError(4, 'profile_cell_invalid')
        raise PilotError(4, 'profile_command_requires_attempt_path')
    raise PilotError(4, 'capture_kind_unknown')


def _profile_command_for_attempt(expectations, exe_sym, perfdata, rows,
                                 profile, fits):
    perf_bin = expectations.get('perf_identity', PERF_BIN)
    event = expectations.get('perf_event', PROFILE_EVENT)
    freq = expectations.get('perf_frequency', PROFILE_FREQ)
    return [perf_bin, 'record', '-k', 'CLOCK_MONOTONIC', '-T',
            '-e', event, '-F', freq, '--strict-freq',
            '--call-graph', 'dwarf', '-o', perfdata, '--',
            exe_sym, 'profile', '--rows', rows,
            '--profile', profile, '--fits', str(fits)]


def _workload_label(rows):
    return {'1536': 'GB-W1', '6144': 'GB-W2', '24576': 'GB-W3',
            '49152': 'GB-W4'}.get(rows, 'GB-custom')


def _point_name(rows):
    return {'1536': 'W1', '6144': 'W2', '24576': 'W3',
            '49152': 'W4'}.get(rows, 'custom')


def _capture_output_valid(cell, stdout_text):
    tokens = _parse_capture_tokens(cell)
    kind = tokens['kind']
    if not stdout_text.strip():
        raise PilotError(4, 'capture_output_empty')
    if kind == 'legacy':
        if 'gb_workload workload=GB-W1 ' not in stdout_text:
            raise PilotError(4, 'legacy_workload_missing')
        if f'fixture_f32_sha256={FIXTURE_F32_SHA256}' not in stdout_text or \
                f'fixture_f64_sha256={FIXTURE_F64_SHA256}' not in stdout_text:
            raise PilotError(4, 'legacy_fixture_hash_missing')
        if 'gb_guard name=guards status=pass' not in stdout_text:
            raise PilotError(4, 'legacy_guard_missing')
        if tokens.get('mode') == 'timing':
            if 'gb_guard name=profile_b_reference status=pass' not in stdout_text:
                raise PilotError(4, 'legacy_profile_guard_missing')
            if len(re.findall(r'gb_fit_window key=fit:', stdout_text)) != 6:
                raise PilotError(4, 'legacy_fit_windows_invalid')
            if len(re.findall(r'gb_convert_window key=convert:', stdout_text)) != 5:
                raise PilotError(4, 'legacy_convert_windows_invalid')
            if len(re.findall(r'gb_predict_window key=predict:', stdout_text)) != 120:
                raise PilotError(4, 'legacy_predict_windows_invalid')
        else:
            cases = ['a_isolated_fit', 'a_refit_replacement',
                     'c_isolated_fit', 'c_refit_replacement',
                     'b_replacement', 'all_drop']
            if len(re.findall(r'gb_mem case=', stdout_text)) != 6:
                raise PilotError(4, 'legacy_memory_case_count')
            for case in cases:
                if f'gb_mem case={case} ' not in stdout_text:
                    raise PilotError(4, 'legacy_memory_case_missing')
        return
    rows = tokens.get('rows')
    profile = tokens.get('profile')
    if kind == 'profile':
        fits = int(tokens.get('fits') or PROFILE_FITS)
        if not any('gb_profile_begin ' in line and f'profile={profile} ' in line
                   and f'fits={fits}' in line for line in stdout_text.splitlines()):
            raise PilotError(4, 'profile_begin_missing')
        if not any('gb_profile_end ' in line and f'profile={profile} ' in line
                   and f'fits={fits}' in line for line in stdout_text.splitlines()):
            raise PilotError(4, 'profile_end_missing')
        if len(re.findall(r'gb_profile_fit_begin ', stdout_text)) != fits or \
                len(re.findall(r'gb_profile_fit_end ', stdout_text)) != fits:
            raise PilotError(4, 'profile_fit_markers_invalid')
        for idx in range(fits):
            if not any('gb_profile_fit_begin ' in line and f'fit={idx} ' in line
                       for line in stdout_text.splitlines()) or \
                    not any('gb_profile_fit_end ' in line and f'fit={idx} ' in line
                            for line in stdout_text.splitlines()):
                raise PilotError(4, 'profile_fit_index_missing')
        if 'gb_fit_window ' in stdout_text:
            raise PilotError(4, 'profile_unexpected_fit_windows')
        return
    total = int(rows) + 512
    label = _workload_label(rows)
    if f'gb_workload workload={label} ' not in stdout_text or \
            f' rows={total} train={rows} probe=512 features=8 rounds=50 ' not in stdout_text or \
            f'max_work={MAX_WORK} ' not in stdout_text:
        raise PilotError(4, 'capture_workload_mismatch')
    if rows == '1536':
        if (f'gb_guard name=fixture_hashes status=pass '
                f'fixture_f32_sha256={FIXTURE_F32_SHA256} '
                f'fixture_f64_sha256={FIXTURE_F64_SHA256}') not in stdout_text:
            raise PilotError(4, 'capture_fixture_guard_missing')
    elif f'gb_guard name=fixture status=pass rows={total}' not in stdout_text:
        raise PilotError(4, 'capture_fixture_guard_missing')
    if kind == 'timing':
        gfit = 'fit_a' if profile == 'A' else 'fit_c'
        gserve = 'serving_a' if profile == 'A' else 'serving_c'
        if f'gb_guard name={gfit} status=pass' not in stdout_text or \
                f'gb_guard name={gserve} status=pass' not in stdout_text:
            raise PilotError(4, 'timing_guard_missing')
        if len(re.findall(r'gb_fit_window key=fit:', stdout_text)) != 3:
            raise PilotError(4, 'timing_fit_windows_invalid')
        for w in range(3):
            if not any(f'gb_fit_window key=fit:{profile}:{w} ' in line and
                       f'rows={rows} rounds=50 nodes=' in line
                       for line in stdout_text.splitlines()):
                raise PilotError(4, 'timing_fit_window_missing')
    elif kind == 'memory':
        if (f'gb_mem case=a_isolated_fit profile={profile} ' not in stdout_text
                and f'gb_mem case=c_isolated_fit profile={profile} '
                not in stdout_text):
            raise PilotError(4, 'memory_case_missing')
        if f'gb_workspace_estimate profile={profile} ' not in stdout_text:
            raise PilotError(4, 'memory_workspace_estimate_missing')
        if 'gb_fit_window ' in stdout_text:
            raise PilotError(4, 'memory_unexpected_fit_windows')
    elif kind == 'replay':
        if f'gb_replay profile={profile} point={_point_name(rows)} ' not in stdout_text or \
                'status=pass' not in stdout_text:
            raise PilotError(4, 'replay_marker_missing')
        if 'gb_fit_window ' in stdout_text:
            raise PilotError(4, 'replay_unexpected_fit_windows')


def _launch_child(argv, attempt_dir, env, timeout):
    return _spawn_child_process(argv, attempt_dir, env, timeout)


def _spawn_child_process(argv, attempt_dir, env, timeout):
    _require_process_lifecycle_prerequisites()
    out_path = os.path.join(attempt_dir, 'stdout.log')
    err_path = os.path.join(attempt_dir, 'stderr.log')
    out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o644)
    try:
        err_fd = os.open(err_path,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o644)
    except OSError:
        os.close(out_fd)
        raise
    start = _now_utc()
    try:
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=out_fd, stderr=err_fd,
            start_new_session=True, close_fds=True, pass_fds=(), env=env,
            shell=False)
    except OSError:
        os.close(out_fd)
        os.close(err_fd)
        raise PilotError(4, 'capture_launch_failed')
    os.close(out_fd)
    os.close(err_fd)
    pid = proc.pid
    identity = None
    identity_error = None
    try:
        candidate = _capture_process_identity(pid)
    except OSError:
        identity_error = 'child_identity_unavailable'
    except (ValueError, TypeError, IndexError):
        identity_error = 'child_identity_malformed'
    else:
        if candidate['pgid'] != pid or candidate['sid'] != pid:
            identity_error = 'child_group_relation_mismatch'
        else:
            identity = candidate
    timed_out = False
    signal_attempted = False
    signal_verified = False
    signal_outcome = 'not_attempted'
    group_termination = None
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        if identity is None:
            raise PilotError(3, 'child_identity_indeterminate_no_signal')
        signal_attempted = True
        term_verified = _signal_verified_child_group(
            proc, signal.SIGTERM, identity)
        if term_verified:
            signal_verified = True
            signal_outcome = 'term_verified'
        else:
            signal_outcome = 'term_not_found'
        try:
            rc = proc.wait(timeout=TERMINATION_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            kill_verified = _signal_verified_child_group(
                proc, signal.SIGKILL, identity)
            if kill_verified and signal_verified:
                signal_outcome = 'kill_verified'
            else:
                signal_verified = False
                signal_outcome = ('kill_not_verified' if not kill_verified
                                  else 'term_not_verified')
            try:
                rc = proc.wait(timeout=TERMINATION_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                raise PilotError(
                    4, 'child_reap_failed',
                    details={'cause': 'reap_timeout', 'pid': pid})
            except OSError as exc:
                raise PilotError(
                    4, 'child_reap_failed',
                    details={'cause': 'wait_failed',
                             'type': type(exc).__name__, 'pid': pid})
        except OSError as exc:
            raise PilotError(
                4, 'child_reap_failed',
                details={'cause': 'wait_failed',
                         'type': type(exc).__name__, 'pid': pid})
        group_termination = _verify_child_group_termination(identity)
    except OSError as exc:
        raise PilotError(
            4, 'child_reap_failed',
            details={'cause': 'wait_failed',
                     'type': type(exc).__name__, 'pid': pid})
    end = _now_utc()
    if _valid_child_identity(identity, pid):
        start_time = identity['start_time']
        pgid = identity['pgid']
        sid = identity['sid']
        identity_ok = True
    else:
        start_time = 'unknown'
        pgid = 'unknown'
        sid = 'unknown'
        identity_ok = False
        if identity_error is None:
            identity_error = 'child_identity_invalid'
    return {
        'pid': pid,
        'pgid': pgid,
        'sid': sid,
        'start_time': start_time,
        'identity_verified': identity_ok,
        'identity_error': identity_error,
        'exit_status': rc,
        'timed_out': timed_out,
        'signal_attempted': signal_attempted,
        'signal_verified': signal_verified,
        'signal_outcome': signal_outcome,
        'signaled': signal_verified,
        'group_termination': group_termination,
        'started_utc': start,
        'ended_utc': end,
        'stdout_path': out_path,
        'stderr_path': err_path,
    }


def _proc_start_time(pid):
    return _proc_stat_tokens(pid)[19]


def _proc_group_ids(pid):
    fields = _proc_stat_tokens(pid)
    return int(fields[2]), int(fields[3])


def _signal_verified_child_group(proc, sig, identity=None):
    if proc.returncode is not None:
        return False
    try:
        start = _proc_start_time(proc.pid)
        pgid, sid = _proc_group_ids(proc.pid)
    except (OSError, ValueError, IndexError):
        raise PilotError(3, 'child_identity_indeterminate_no_signal')
    if pgid != proc.pid or sid != proc.pid:
        raise PilotError(3, 'child_group_identity_indeterminate_no_signal')
    if identity is not None:
        if not _valid_child_identity(identity, proc.pid):
            raise PilotError(3, 'child_identity_indeterminate_no_signal')
        if identity.get('pgid') != pgid or identity.get('sid') != sid:
            raise PilotError(3, 'child_group_identity_indeterminate_no_signal')
        if identity.get('start_time') != start:
            raise PilotError(3, 'child_identity_changed_no_signal')
    else:
        try:
            if _proc_start_time(proc.pid) != start:
                raise PilotError(3, 'child_identity_changed_no_signal')
        except OSError:
            raise PilotError(3, 'child_identity_indeterminate_no_signal')
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return False
    except OSError:
        raise PilotError(3, 'child_signal_failed')
    return True


def _collect_profile_exports(attempt_dir, expectations):
    candidates = []
    try:
        names = sorted(os.listdir(attempt_dir))
    except OSError:
        names = []
    for name in names:
        path = os.path.join(attempt_dir, name)
        if name.endswith('perf.data') and os.path.isfile(path) and                 not os.path.islink(path):
            candidates.append(path)
    if len(candidates) != 1:
        raise PilotError(4, 'profile_perf_data_missing')
    perfdata = candidates[0]
    perf_bin = expectations['perf_identity']
    res = _run_process([perf_bin, '--version'], timeout=30)
    if res.returncode != 0:
        raise PilotError(4, 'perf_version_failed')
    _write_attempt_artifact(attempt_dir, 'perf.version',
                            res.stdout.encode('utf-8'))
    try:
        with open(os.path.join(PROC_ROOT,
                               'sys/kernel/perf_event_max_sample_rate'),
                  encoding='utf-8') as ratef:
            rate = ratef.read().strip()
    except OSError:
        rate = 'unreadable'
    _write_attempt_artifact(attempt_dir, 'perf.max_sample_rate',
                            (rate + '\n').encode('utf-8'))
    res = _run_process([perf_bin, 'script', '--header-only', '-i', perfdata],
                       timeout=60)
    if res.returncode != 0:
        raise PilotError(4, 'perf_header_export_failed')
    _write_attempt_artifact(attempt_dir, 'perf.header',
                            res.stdout.encode('utf-8'))
    res = _run_process([perf_bin, 'script', '-i', perfdata,
                        '--dump-raw-trace'], timeout=120)
    if res.returncode != 0:
        raise PilotError(4, 'perf_raw_export_failed')
    _write_attempt_artifact(attempt_dir, 'perf.raw',
                            res.stdout.encode('utf-8'))
    res = _run_process([
        perf_bin, 'script', '-i', perfdata, '--ns', '--show-lost-events',
        '-F', 'time,pid,tid,comm,cpu,event,ip,sym,dso,srcline,period',
        '--inline'], timeout=120)
    if res.returncode != 0:
        raise PilotError(4, 'perf_script_export_failed')
    _write_attempt_artifact(attempt_dir, 'perf.script',
                            res.stdout.encode('utf-8'))


def _run_parser(args):
    ev, pp, boot = _require_loaded()
    parser_path = boot['paths']['profile_parser.py']
    return _run_parser_argv([sys.executable, '-I', '-B', '-S',
                             parser_path] + list(args))


def _run_parser_argv(argv):
    _require_process_lifecycle_prerequisites()
    env = {'PATH': '/usr/local/bin:/usr/bin:/bin', 'LC_ALL': 'C',
           'LANG': 'C', 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONWARNINGS': 'always'}
    try:
        res = subprocess.run(argv, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             close_fds=True, shell=False, timeout=300)
    except subprocess.TimeoutExpired:
        raise PilotError(4, 'parser_timeout')
    except OSError as exc:
        raise PilotError(4, 'parser_launch_failed',
                         details={'type': type(exc).__name__})
    return res.returncode, res.stdout, res.stderr


def _write_attempt_artifact(attempt_dir, name, data):
    ev, _, _ = _require_loaded()
    if not isinstance(data, bytes):
        data = str(data).encode('utf-8')
    try:
        return ev.write_attempt_artifact(attempt_dir, name, data)
    except ev.EvidenceError as exc:
        raise _map_evidence_error(exc)


def _complete_profile_attempt(root, authority, meta, attempt_dir,
                              expectations, state=None):
    tokens = _parse_capture_tokens(
        _cell_spec_for(authority, _attempt_seq(attempt_dir))['capture'])
    _collect_profile_exports(attempt_dir, expectations)
    meta_path = os.path.join(attempt_dir, 'metadata.txt')
    samples_path = os.path.join(attempt_dir, 'samples.txt')
    rc, out, err = _run_parser([
        'normalize',
        os.path.join(attempt_dir, 'perf.header'),
        os.path.join(attempt_dir, 'perf.script'), meta_path,
        samples_path, expectations['perf_event'],
        expectations['perf_frequency'],
        os.path.join(attempt_dir, 'perf.raw')])
    if rc != 0:
        raise PilotError(4, 'profile_normalize_failed')
    rc, out, err = _run_parser([
        'report', os.path.join(attempt_dir, 'stdout.log'),
        samples_path, meta_path, meta['exe_sym_build_id']])
    parsed = _parse_kv(out)
    if rc not in (0, 4) or not parsed:
        raise PilotError(4, 'profile_report_unavailable')
    if rc != 0 or parsed.get('structural_status') != 'pass':
        validation = {'validation_status': 'invalid',
                      'outcome_class': 'invalid',
                      'outcome_reason': 'profile_structural_failure'}
    else:
        attr = parsed.get('attribution_status')
        if attr == 'decision-grade':
            validation = {'validation_status': 'pass',
                          'outcome_class': 'decision_grade',
                          'outcome_reason': 'profile_decision_grade'}
        elif attr == 'inconclusive':
            reasons = parsed.get('inconclusive_reasons', '')
            validation = {
                'validation_status': 'pass',
                'outcome_class': 'valid_but_inconclusive',
                'outcome_reason': 'profile_inconclusive:' + reasons[:60]}
        else:
            validation = {'validation_status': 'invalid',
                          'outcome_class': 'invalid',
                          'outcome_reason': 'profile_attribution_invalid'}
    if state is not None:
        state['validator_completed'] = True
        state['validation'] = validation
        state['visible_valid_result'] = \
            validation['validation_status'] == 'pass'
    _write_attempt_artifact(attempt_dir, 'attribution-report.txt',
                            out.encode('utf-8'))
    _write_attempt_artifact(attempt_dir, 'attribution-report.err',
                            err.encode('utf-8'))
    return validation


def _attempt_seq(attempt_dir):
    parent = os.path.basename(os.path.dirname(attempt_dir))
    if not parent.startswith('capture-'):
        raise PilotError(4, 'attempt_path_invalid')
    return parent[len('capture-'):]


def _current_qualification_context_for_release(root, authority):
    expectations = _current_qualification_expectations(root, authority)
    _validate_qualification_for_kind(
        root, 'host-qualification', expectations)
    _validate_qualification_for_kind(
        root, 'attribution-validation', expectations)
    return expectations


def _record_partial_inventory(root, lock, seq_id, attempt_id):
    ev, _, _ = _require_loaded()
    try:
        obs = _build_quiescence_observation(root)
    except PilotError:
        return None
    try:
        return _safe_evidence_call(
            ev.record_partial_inventory, root, seq_id, attempt_id,
            lock=lock, observation_utc=_now_utc(),
            quiescence_observation=obs)
    except PilotError:
        return None


def _observe_capture_after_failure(root, lock, seq_id, attempt_id,
                                   determination, validator_identity):
    ev, _, _ = _require_loaded()
    inv = _record_partial_inventory(root, lock, seq_id, attempt_id)
    if inv is None:
        return None
    return {
        'schema': ev.RAW_RESULT_OBSERVATION_SCHEMA,
        'seq_id': seq_id,
        'attempt_id': attempt_id,
        'inventory_sha256': inv['sha256'],
        'determination': determination,
        'validator_identity': validator_identity,
        'observed_utc': _now_utc(),
    }


def _observation_output_protected_paths(root):
    root_abs = os.path.abspath(root)
    entries = []
    for base in (root_abs, root_abs + '.qualification-probe',
                 root_abs + '.build'):
        entries.append(os.path.normpath(base))
        entries.append(os.path.realpath(base))
    return [entry.rstrip(os.sep) or os.sep for entry in entries]


def _observation_output_target(root, path):
    if not isinstance(path, str) or not path or '\x00' in path:
        raise PilotError(2, 'observation_out_invalid')
    if path.endswith(os.sep) or (os.altsep and path.endswith(os.altsep)):
        raise PilotError(2, 'observation_out_invalid')
    abs_path = os.path.abspath(path)
    parent_abs = os.path.dirname(abs_path)
    name = os.path.basename(abs_path)
    if not name or name in ('.', '..'):
        raise PilotError(2, 'observation_out_invalid')
    dest_abs = os.path.normpath(abs_path)
    parent_real = os.path.realpath(parent_abs)
    dest_real = os.path.join(parent_real, name)
    protected = _observation_output_protected_paths(root)
    for candidate in (dest_abs, dest_real):
        for base in protected:
            if candidate == base or candidate.startswith(base + os.sep):
                raise PilotError(2, 'observation_out_contained')
    try:
        pst = os.stat(parent_abs)
    except OSError:
        raise PilotError(2, 'observation_out_parent_missing')
    if not stat.S_ISDIR(pst.st_mode):
        raise PilotError(2, 'observation_out_parent_missing')
    try:
        writable = os.access(parent_real, os.W_OK | os.X_OK,
                             effective_ids=True)
    except TypeError:
        writable = os.access(parent_real, os.W_OK | os.X_OK)
    if not writable:
        raise PilotError(2, 'observation_out_unwritable')
    if os.path.lexists(dest_abs) or os.path.lexists(dest_real):
        raise PilotError(2, 'observation_out_unwritable')
    return dest_real


def _write_observation_out(root, opts, observation):
    path = opts.get('observation_out')
    if observation is None:
        return
    payload = json.dumps(observation, sort_keys=True,
                         separators=(',', ':')).encode('utf-8') + b'\n'
    if path is not None:
        try:
            target = _observation_output_target(root, path)
        except PilotError as exc:
            raise PilotError(4, 'observation_out_write_failed',
                             details={'cause_code': exc.code})
        try:
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                         os.O_NOFOLLOW, 0o644)
        except OSError:
            raise PilotError(4, 'observation_out_write_failed')
        try:
            offset = 0
            while offset < len(payload):
                written = os.write(fd, payload[offset:])
                if not isinstance(written, int) or written <= 0:
                    raise OSError('short write')
                offset += written
            os.fsync(fd)
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            raise PilotError(4, 'observation_out_write_failed')
        try:
            os.close(fd)
        except OSError:
            raise PilotError(4, 'observation_out_write_failed')
    else:
        try:
            sys.stdout.write(
                'observation=' + payload.decode('utf-8').strip() + '\n')
            sys.stdout.flush()
        except OSError:
            raise PilotError(4, 'observation_out_write_failed')


def _validator_identity_for_kind(kind):
    if kind == 'profile':
        return VALIDATOR_IDENTITY + ':profile_parser'
    return VALIDATOR_IDENTITY


class _ExamineIndeterminate(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _examine_read(root, seq_id, attempt_id, files, name, *, replace=False):
    if name not in files:
        return None
    size, sha = files[name]
    path = os.path.join(root, f'capture-{seq_id}', attempt_id, name)
    try:
        data = _read_regular_nofollow(path, name)
    except PilotError:
        raise _ExamineIndeterminate('artifact_unreadable:' + name)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise _ExamineIndeterminate('artifact_changed:' + name)
    if replace:
        return data.decode('utf-8', 'replace')
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        raise _ExamineIndeterminate('artifact_not_utf8:' + name)


def _examine_validation_status(root, seq_id, attempt_id, files):
    text = _examine_read(root, seq_id, attempt_id, files, 'validation.txt')
    if text is None:
        return None
    parsed = _parse_kv(text)
    status = parsed.get('validation_status')
    if status not in ('pass', 'invalid'):
        raise _ExamineIndeterminate('validation_summary_indeterminate')
    return status


def _examine_attempt_evidence(root, authority, seq_id, attempt_id, spec,
                              kind, inventory, state):
    ev, _, _ = _require_loaded()

    def result(det, reason):
        return {'determination': det, 'reason': reason}

    try:
        if inventory.get('observation_failures'):
            raise _ExamineIndeterminate('inventory_observation_failures')
        prefix = f'capture-{seq_id}/{attempt_id}'
        files = {}
        for entry in inventory.get('entries', []):
            path = entry.get('path', '')
            if path == prefix:
                rel = ''
            elif path.startswith(prefix + '/'):
                rel = path[len(prefix) + 1:]
            else:
                raise _ExamineIndeterminate('inventory_entry_out_of_attempt')
            if entry.get('object_type') != 'file':
                continue
            if entry.get('size') is None or entry.get('sha256') is None:
                raise _ExamineIndeterminate('inventory_file_indeterminate')
            if not rel or '/' in rel:
                raise _ExamineIndeterminate('attempt_layout_unsupported')
            files[rel] = (entry['size'], entry['sha256'])
        names = set(files)
        if state == 'reserved_identity_missing':
            if not names:
                return result('no_valid_result_established',
                              'empty_reserved_identity')
            raise _ExamineIndeterminate('reserved_identity_with_artifacts')
        if state != 'identity_present_manifest_missing':
            raise _ExamineIndeterminate('attempt_state_unsupported')
        if 'stdout.log' not in names:
            if names - {'attempt-identity.txt', 'command.txt'}:
                return result('indeterminate',
                              'stdout_missing_with_execution_artifacts')
            return result('no_valid_result_established',
                          'no_launch_output_present')
        if 'command.txt' not in names:
            return result('indeterminate', 'stdout_without_command')
        text = _examine_read(root, seq_id, attempt_id, files, 'stdout.log',
                             replace=True)
        status = _examine_validation_status(
            root, seq_id, attempt_id, files)
        try:
            _capture_output_valid(spec['capture'], text)
            markers_valid = True
            marker_failure = None
        except PilotError as exc:
            markers_valid = False
            marker_failure = exc.code
        if kind != 'profile':
            if markers_valid:
                if status == 'invalid':
                    return result('indeterminate',
                                  'validation_output_conflict')
                return result('valid_visible_result', 'capture_output_valid')
            if status == 'pass':
                return result('indeterminate', 'validation_output_conflict')
            return result('no_valid_result_established',
                          'capture_output_invalid:' + str(marker_failure))
        if not markers_valid:
            if status == 'pass':
                return result('indeterminate',
                              'profile_validation_output_conflict')
            return result('no_valid_result_established',
                          'profile_markers_invalid:' + str(marker_failure))
        required = {'perf.data', 'perf.version', 'perf.max_sample_rate',
                    'perf.header', 'perf.script', 'perf.raw',
                    'metadata.txt', 'samples.txt'}
        if required - names:
            return result('indeterminate',
                          'profile_validation_evidence_missing')
        try:
            meta = _load_candidate_build_metadata(root, authority)
        except (PilotError, ev.EvidenceError):
            return result('indeterminate', 'profile_validator_unavailable')
        attempt_dir = os.path.join(root, f'capture-{seq_id}', attempt_id)
        stdout_path = os.path.join(attempt_dir, 'stdout.log')
        meta_path = os.path.join(attempt_dir, 'metadata.txt')
        samples_path = os.path.join(attempt_dir, 'samples.txt')
        try:
            rc, out, _err = _run_parser([
                'report', stdout_path, samples_path, meta_path,
                meta.get('exe_sym_build_id') or ''])
        except (PilotError, OSError):
            return result('indeterminate', 'profile_validator_unavailable')
        rep = _parse_kv(out)
        if rc not in (0, 4) or not rep:
            return result('indeterminate', 'profile_validator_failed')
        valid = (rc == 0 and rep.get('structural_status') == 'pass' and
                 rep.get('attribution_status') in (
                     'decision-grade', 'inconclusive'))
        saved_text = _examine_read(
            root, seq_id, attempt_id, files, 'attribution-report.txt')
        if saved_text is not None:
            saved = _parse_kv(saved_text)
            if not saved:
                return result('indeterminate',
                              'profile_saved_report_unreadable')
            saved_valid = (
                saved.get('structural_status') == 'pass' and
                saved.get('attribution_status') in (
                    'decision-grade', 'inconclusive'))
            if saved_valid != valid:
                return result('indeterminate',
                              'profile_saved_report_conflict')
        expected_status = 'pass' if valid else 'invalid'
        if status is not None and status != expected_status:
            return result('indeterminate',
                          'profile_validation_summary_conflict')
        if valid:
            return result('valid_visible_result', 'profile_validation_valid')
        return result('no_valid_result_established',
                      'profile_validation_invalid')
    except _ExamineIndeterminate as exc:
        return result('indeterminate', exc.reason)


def _validate_observation_semantics(root, authority, obs):
    ev, _, _ = _require_loaded()
    try:
        parsed = ev.validate_raw_result_observation(obs)
    except ev.EvidenceError as exc:
        raise _map_evidence_error(exc, 3)
    det = parsed['determination']
    seq_id = parsed['seq_id']
    attempt_id = parsed['attempt_id']
    try:
        spec = _cell_spec_for(authority, seq_id)
        tokens = _parse_capture_tokens(spec['capture'])
    except PilotError:
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'capture_spec_invalid'})
    kind = tokens['kind']
    if parsed['validator_identity'] != _validator_identity_for_kind(kind):
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'validator_identity_mismatch'})
    if det not in ('valid_visible_result', 'no_valid_result_established'):
        return
    attempt_dir = os.path.join(root, f'capture-{seq_id}', attempt_id)
    lst = ev_lstat(attempt_dir)
    if lst is None or stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'attempt_missing'})
    try:
        state_info = ev.classify_attempt_structural_state(attempt_dir)
    except ev.EvidenceError as exc:
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'attempt_state_indeterminate:' +
                                  _ev_code(exc)})
    state = state_info.get('state')
    if state not in ('reserved_identity_missing',
                     'identity_present_manifest_missing'):
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'attempt_state_unsupported:' +
                                  str(state)})
    if state == 'identity_present_manifest_missing':
        try:
            ev.validate_attempt_campaign_binding(
                state_info.get('identity'), None, authority)
        except ev.EvidenceError as exc:
            raise PilotError(3, 'raw_result_observation_unverified',
                             details={'cause': 'attempt_binding_mismatch:' +
                                      _ev_code(exc)})
    try:
        inventory = ev._load_and_validate_inventory(
            root, authority, parsed['inventory_sha256'], seq_id, attempt_id)
    except ev.EvidenceError as exc:
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'inventory_unverified:' +
                                  _ev_code(exc)})
    finding = _examine_attempt_evidence(
        root, authority, seq_id, attempt_id, spec, kind, inventory, state)
    actual = finding['determination']
    if actual == 'indeterminate':
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': 'determination_indeterminate:' +
                                  finding['reason']})
    if actual != det:
        cause = ('visible_result_present'
                 if actual == 'valid_visible_result'
                 else 'visible_result_mismatch')
        raise PilotError(3, 'raw_result_observation_unverified',
                         details={'cause': cause})
    return finding


def _validate_supplied_observations(root, authority, observations):
    if observations is None:
        return
    if not isinstance(observations, dict):
        raise PilotError(3, 'raw_result_observation_unverified')
    for key, obs in observations.items():
        if not isinstance(obs, dict):
            raise PilotError(3, 'raw_result_observation_unverified')
        _validate_observation_semantics(root, authority, obs)


def _examine_incomplete_command(root, authority, seq_id, attempt_id, opts,
                                lock):
    ev, _, _ = _require_loaded()
    spec = _cell_spec_for(authority, seq_id)
    tokens = _parse_capture_tokens(spec['capture'])
    kind = tokens['kind']
    if int(seq_id) > authority['prereg']['approved_prefix_end']:
        raise PilotError(3, 'examine_seq_outside_approved_prefix')
    attempt_dir = os.path.join(root, f'capture-{seq_id}', attempt_id)
    lst = ev_lstat(attempt_dir)
    if lst is None:
        raise PilotError(3, 'examine_attempt_missing')
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise PilotError(3, 'examine_attempt_unsupported')
    try:
        state_info = ev.classify_attempt_structural_state(attempt_dir)
    except ev.EvidenceError as exc:
        raise PilotError(4, 'examine_attempt_indeterminate',
                         details={'cause_code': _ev_code(exc)})
    state = state_info.get('state')
    if state == 'indeterminate':
        _emit({
            'result': 'incomplete_attempt_examined',
            'seq_id': seq_id,
            'attempt_id': attempt_id,
            'attempt_state': 'indeterminate',
            'determination': 'indeterminate',
            'observation_available': False,
            'observation_required': True,
            'reason': str(state_info.get('reason', 'indeterminate')),
        })
        return 4
    if state not in ('reserved_identity_missing',
                     'identity_present_manifest_missing'):
        raise PilotError(3, 'examine_attempt_not_incomplete',
                         details={'attempt_state': str(state)})
    if state == 'identity_present_manifest_missing':
        try:
            ev.validate_attempt_campaign_binding(
                state_info.get('identity'), None, authority)
        except ev.EvidenceError as exc:
            raise PilotError(3, 'examine_attempt_binding_mismatch',
                             details={'cause_code': _ev_code(exc)})
    quiescence = _build_quiescence_observation(root)
    digest = None
    inventory = None
    try:
        inv = _safe_evidence_call(
            ev.record_partial_inventory, root, seq_id, attempt_id,
            lock=lock, observation_utc=_now_utc(),
            quiescence_observation=quiescence)
        digest = inv['sha256']
        inventory = inv['parsed']
    except PilotError as exc:
        if exc.code != 'file_exists_no_overwrite':
            raise
        namespace = os.path.join(root, 'inventories')
        try:
            names = sorted(os.listdir(namespace))
        except OSError:
            names = []
        for name in names:
            if not (name.startswith('partial-inventory-') and
                    name.endswith('.txt')):
                continue
            candidate = name[len('partial-inventory-'):-len('.txt')]
            if not re.fullmatch(r'[0-9a-f]{64}', candidate):
                continue
            try:
                parsed = ev._load_and_validate_inventory(
                    root, authority, candidate, seq_id, attempt_id)
            except ev.EvidenceError:
                continue
            digest = candidate
            inventory = parsed
            break
    if inventory is None:
        _emit({
            'result': 'incomplete_attempt_examined',
            'seq_id': seq_id,
            'attempt_id': attempt_id,
            'attempt_state': state,
            'determination': 'indeterminate',
            'observation_available': False,
            'observation_required': True,
            'reason': 'partial_inventory_conflict',
        })
        return 4
    try:
        inventory = ev._load_and_validate_inventory(
            root, authority, digest, seq_id, attempt_id)
    except ev.EvidenceError as exc:
        _emit({
            'result': 'incomplete_attempt_examined',
            'seq_id': seq_id,
            'attempt_id': attempt_id,
            'attempt_state': state,
            'determination': 'indeterminate',
            'observation_available': False,
            'observation_required': True,
            'reason': 'inventory_unverified:' + _ev_code(exc),
            'inventory_sha256': digest,
        })
        return 4
    finding = _examine_attempt_evidence(
        root, authority, seq_id, attempt_id, spec, kind, inventory, state)
    if finding['determination'] == 'indeterminate':
        _emit({
            'result': 'incomplete_attempt_examined',
            'seq_id': seq_id,
            'attempt_id': attempt_id,
            'attempt_state': state,
            'determination': 'indeterminate',
            'observation_available': False,
            'observation_required': True,
            'reason': finding['reason'],
            'inventory_sha256': digest,
        })
        return 4
    observation = {
        'schema': ev.RAW_RESULT_OBSERVATION_SCHEMA,
        'seq_id': seq_id,
        'attempt_id': attempt_id,
        'inventory_sha256': digest,
        'determination': finding['determination'],
        'validator_identity': _validator_identity_for_kind(kind),
        'observed_utc': _now_utc(),
    }
    _validate_observation_semantics(root, authority, observation)
    _write_observation_out(root, opts, observation)
    _emit({
        'result': 'incomplete_attempt_examined',
        'seq_id': seq_id,
        'attempt_id': attempt_id,
        'attempt_state': state,
        'determination': finding['determination'],
        'reason': finding['reason'],
        'inventory_sha256': digest,
        'observation_available': True,
        'observation_required': True,
        'validator_identity': observation['validator_identity'],
    })
    return 0


def command_release(root, opts):
    ev, _, _ = _require_loaded()
    authority = _validate_established_identity(root)
    observations = _load_observations_file(opts['observation_file'], single=False)
    _validate_supplied_observations(root, authority, observations)
    plan_only = bool(opts['plan_only'])
    examine_incomplete = bool(opts.get('examine_incomplete', False))
    requested_seq = opts['seq']
    requested_attempt = opts['attempt']
    if requested_seq is not None:
        _require_seq_id(requested_seq)
    if requested_attempt is not None:
        _safe_evidence_call(ev.parse_attempt_id, requested_attempt)
    if plan_only and examine_incomplete:
        raise PilotError(2, 'release_plan_only_examine_conflict')
    if not plan_only and opts.get('observation_out') is not None:
        _observation_output_target(root, opts.get('observation_out'))
    if plan_only:
        lock = _acquire_shared_lock(root)
        try:
            assessment = _safe_evidence_call(
                ev.reconstruct_campaign, root, lock,
                raw_result_observations=observations)
        finally:
            lock.release()
        plan_candidates = [assessment.get('next_admissible_capture'),
                           assessment.get('authorized_replacement_admission')]
        for candidate in plan_candidates:
            if candidate is not None:
                spec = _cell_spec_for(authority, candidate['seq_id'])
                if spec['kind'] == 'profile':
                    _current_qualification_context_for_release(root, authority)
                break
        out = {'result': 'capture_plan_ready'}
        out.update(_assessment_summary(assessment))
        _emit(out)
        return 0
    if examine_incomplete:
        if requested_seq is None or requested_attempt is None:
            raise PilotError(2, 'examine_attempt_required')
        locks = _acquire_ordered_locks(root)
        try:
            return _examine_incomplete_command(
                root, authority, requested_seq, requested_attempt, opts,
                locks[0])
        finally:
            for lock in reversed(locks):
                try:
                    lock.release()
                except Exception:
                    pass
    meta = _load_candidate_build_metadata(root, authority)
    locks = _acquire_ordered_locks(root)
    try:
        campaign_lock = locks[0]
        host_lock = locks[1]
        expectations = None
        assessment = _safe_evidence_call(
            ev.reconstruct_campaign, root, campaign_lock,
            raw_result_observations=observations)
        candidate_next = assessment.get('next_admissible_capture')
        candidate_authorized = assessment.get('authorized_replacement_admission')
        kind = None
        if candidate_next is not None:
            spec = _cell_spec_for(authority, candidate_next['seq_id'])
            kind = spec['kind']
        elif candidate_authorized is not None:
            spec = _cell_spec_for(authority, candidate_authorized['seq_id'])
            kind = spec['kind']
        if kind == 'profile':
            expectations = _current_qualification_context_for_release(
                root, authority)
        else:
            expectations = None
        quiescence = _build_quiescence_observation(root)
        admission = _safe_evidence_call(
            ev.evaluate_capture_admission, root, campaign_lock,
            quiescence_observation=quiescence,
            raw_result_observations=observations,
            requested_seq_id=requested_seq,
            requested_attempt_id=requested_attempt)
        if not admission.get('admitted'):
            out = {
                'result': admission.get('result', 'refused'),
                'admitted': False,
                'terminal': admission.get('terminal', False),
            }
            for key in ('reason', 'cause_code', 'cause_kind'):
                if admission.get(key):
                    out[key] = admission[key]
            if admission.get('authorized_replacement'):
                ar = admission['authorized_replacement']
                out['authorized_replacement_seq'] = ar['seq_id']
                out['authorized_replacement_attempt'] = ar['attempt_id']
            _emit(out)
            return int(admission.get('exit_class', 3))
        _require_process_lifecycle_prerequisites()
        seq_id = admission['seq_id']
        attempt_id = admission['attempt_id']
        spec = _cell_spec_for(authority, seq_id)
        cell = spec['capture']
        tokens = _parse_capture_tokens(cell)
        kind = tokens['kind']
        if kind == 'profile' and expectations is None:
            expectations = _current_qualification_context_for_release(
                root, authority)
        if expectations is None:
            expectations = {}
        predecessor = _capture_predecessor_binding(assessment, seq_id)
        attempt_dir = os.path.join(root, f'capture-{seq_id}', attempt_id)
        if kind == 'profile':
            perfdata = os.path.join(attempt_dir, 'perf.data')
            command = _profile_command_for_attempt(
                expectations, meta['exe_sym_path'], perfdata,
                tokens['rows'], tokens['profile'],
                tokens.get('fits') or str(PROFILE_FITS))
        else:
            command = _capture_command(cell, seq_id, authority, root, meta,
                                       expectations)
        identity_created = _now_utc()
        identity_fields = {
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
            'replacement_decision_sha256':
                admission.get('replacement_decision_sha256'),
            'predecessor_binding': predecessor,
            'command_b64': _safe_evidence_call(ev.encode_command_argv, command),
            'created_utc': identity_created,
        }
        _safe_evidence_call(
            ev.reserve_attempt, root, seq_id, attempt_id, identity_fields)
        state = {'validator_completed': False, 'validation': None,
                 'visible_valid_result': False, 'child': None}
        try:
            _write_attempt_artifact(
                attempt_dir, 'command.txt',
                (json.dumps(command, separators=(',', ':')) + '\n').encode())
            child = _launch_child(command, attempt_dir,
                                  _probe_child_environment(),
                                  TIMEOUT_SECONDS)
            state['child'] = child
            _write_attempt_artifact(
                attempt_dir, 'start.txt',
                f"start_utc={child['started_utc']}\n".encode())
            _write_attempt_artifact(
                attempt_dir, 'child.txt',
                (f"pid={child['pid']}\npgid={child['pgid']}\n"
                 f"sid={child['sid']}\nstart_time={child['start_time']}\n"
                 ).encode())
            _write_attempt_artifact(
                attempt_dir, 'end.txt',
                f"end_utc={child['ended_utc']}\n".encode())
            _write_attempt_artifact(
                attempt_dir, 'exit-status.txt',
                f"{child['exit_status']}\n".encode())
            if child['exit_status'] != 0 or child.get('timed_out'):
                _record_partial_inventory(root, campaign_lock, seq_id,
                                          attempt_id)
                _emit({
                    'result': 'capture_interrupted_indeterminate',
                    'seq_id': seq_id,
                    'attempt_id': attempt_id,
                    'timed_out': bool(child.get('timed_out')),
                    'observation_available': False,
                    'observation_required': True,
                    'determination_required': 'indeterminate',
                })
                return 4
            if kind == 'profile':
                validation = _complete_profile_attempt(
                    root, authority, meta, attempt_dir, expectations, state)
            else:
                stdout_data = _read_regular_nofollow(
                    os.path.join(attempt_dir, 'stdout.log'), 'stdout.log')
                try:
                    _capture_output_valid(
                        cell, stdout_data.decode('utf-8', 'replace'))
                    validation = {
                        'validation_status': 'pass',
                        'outcome_class': 'decision_grade',
                        'outcome_reason': 'capture_valid'}
                except PilotError as exc:
                    validation = {
                        'validation_status': 'invalid',
                        'outcome_class': 'invalid',
                        'outcome_reason': exc.code}
                state['validator_completed'] = True
                state['validation'] = validation
                state['visible_valid_result'] = \
                    validation['validation_status'] == 'pass'
            _write_attempt_artifact(
                attempt_dir, 'validation.txt',
                (f"validation_status={validation['validation_status']}\n"
                 f"outcome_class={validation['outcome_class']}\n"
                 f"outcome_reason={validation['outcome_reason']}\n").encode())
            manifest = _publish_manifest(
                root, authority, attempt_dir, seq_id, attempt_id,
                cell, child, validation, identity_fields)
            _emit({
                'result': 'capture_completed',
                'seq_id': seq_id,
                'attempt_id': attempt_id,
                'validation_status': validation['validation_status'],
                'outcome_class': validation['outcome_class'],
                'outcome_reason': validation['outcome_reason'],
                'manifest_sha256': manifest['manifest_sha256'],
            })
            return 0 if validation['validation_status'] == 'pass' else 4
        except PilotError as exc:
            determination = None
            if state['validator_completed']:
                if state['visible_valid_result']:
                    determination = 'valid_visible_result'
                elif state['validation']['validation_status'] == 'invalid':
                    determination = 'no_valid_result_established'
            observation = None
            if determination is not None:
                observation = _observe_capture_after_failure(
                    root, campaign_lock, seq_id, attempt_id,
                    determination, _validator_identity_for_kind(kind))
            else:
                _record_partial_inventory(root, campaign_lock, seq_id,
                                          attempt_id)
            child = state['child']
            delivery_error = None
            observation_available = observation is not None
            if observation is not None:
                try:
                    _write_observation_out(root, opts, observation)
                except PilotError as out_exc:
                    delivery_error = out_exc
                    observation_available = False
            payload = {
                'result': 'capture_failed_partial_evidence_preserved',
                'seq_id': seq_id,
                'attempt_id': attempt_id,
                'reason': exc.code,
                'timed_out': bool(child and child.get('timed_out')),
                'observation_available': observation_available,
                'observation_required':
                    determination is None or delivery_error is not None,
                'determination': determination or
                'indeterminate_validation_required',
            }
            if delivery_error is not None:
                payload['observation_output_failed'] = True
            _emit(payload)
            if delivery_error is not None:
                raise delivery_error
            return 4
    finally:
        for lock in reversed(locks):
            try:
                lock.release()
            except Exception:
                pass


def _publish_manifest(root, authority, attempt_dir, seq_id, attempt_id,
                      cell, child, validation, identity_fields):
    ev, _, _ = _require_loaded()
    spec = _cell_spec_for(authority, seq_id)
    identity_data = _read_regular_nofollow(
        os.path.join(attempt_dir, 'attempt-identity.txt'),
        'attempt identity')
    identity_sha = hashlib.sha256(identity_data).hexdigest()
    manifest_fields = {
        'campaign_id': authority['approval']['campaign_id'],
        'seq_id': seq_id,
        'cell_b64': spec['cell_b64'],
        'cell_sha256': spec['cell_sha256'],
        'attempt_id': attempt_id,
        'attempt_identity_sha256': identity_sha,
        'preregistration_sha256': authority['prereg_sha256'],
        'approval_sha256': authority['approval_sha256'],
        'fingerprint_sha256':
            authority['candidate']['fingerprint_sha256'],
        'source_bundle_sha256':
            authority['candidate']['source_bundle_sha256'],
        'capture_kind': spec['kind'],
        'exit_status': str(child['exit_status']),
        'validation_status': validation['validation_status'],
        'outcome_class': validation['outcome_class'],
        'outcome_reason': validation['outcome_reason'],
        'started_utc': child['started_utc'],
        'ended_utc': child['ended_utc'],
    }
    rec = _safe_evidence_call(
        ev.publish_attempt_manifest, attempt_dir,
        capture_kind=spec['kind'], manifest_fields=manifest_fields)
    return rec


def _emit_usage():
    sys.stderr.write(
        'usage: run-pilot.sh <verify|preregister|approve|authorize|decision|'
        'status|release|qualify-host|validate-attribution> --root DIR [options]\n')
    sys.stderr.flush()


def _retired_command(command):
    sys.stderr.write(f'retired_command={command}\n')
    _emit_usage()
    return 2


def _dispatch(argv):
    if not argv:
        _emit_usage()
        return 2
    command = argv[0]
    if command in ('reconcile', 'retry', 'decide'):
        return _retired_command(command)
    if command not in ('verify', 'preregister', 'approve', 'authorize',
                       'decision', 'status', 'release', 'qualify-host',
                       'validate-attribution'):
        sys.stderr.write(f'unknown_command={_safe_scalar(command)}\n')
        _emit_usage()
        return 2
    args = argv[1:]
    if command == 'verify':
        opts = _parse_options(args, value=('root', 'project-root'))
        root = _root_from(opts)
        project_root = opts['project-root']
        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(_BOOT['base']))
        return command_verify(root, project_root)
    if command == 'preregister':
        opts = _parse_options(
            args, value=('root', 'prefix-end', 'captures-file'),
            multi=('capture', 'criterion'))
        root = _root_from(opts)
        prefix_raw = opts['prefix-end'] or '42'
        if not prefix_raw.isdigit():
            raise PilotError(2, 'prefix_end_invalid')
        prefix_end = int(prefix_raw)
        captures = None
        if opts['capture']:
            captures = opts['capture']
        elif opts['captures-file']:
            data = _read_regular_nofollow(opts['captures-file'],
                                          'captures file').decode('utf-8')
            captures = [line.strip() for line in data.splitlines()
                        if line.strip()]
        if captures is not None and len(captures) < prefix_end:
            raise PilotError(2, 'captures_count_insufficient')
        criteria = tuple(opts['criterion']) if opts['criterion'] else (
            'measurement_invalid', 'attempt_incomplete')
        return command_preregister(root, prefix_end, captures, criteria)
    if command == 'approve':
        opts = _parse_options(args, value=('root', 'prefix-end'))
        root = _root_from(opts)
        prefix_end = None
        if opts['prefix-end'] is not None:
            if not opts['prefix-end'].isdigit():
                raise PilotError(2, 'prefix_end_invalid')
            prefix_end = int(opts['prefix-end'])
        return command_approve(root, prefix_end)
    if command == 'authorize':
        opts = _parse_options(
            args, value=('root', 'seq', 'prior-attempt',
                         'prior-evidence-binding', 'kind', 'reason-code',
                         'authorization-ref', 'replacement-attempt',
                         'observation-file'))
        root = _root_from(opts)
        for required in ('seq', 'prior-attempt', 'prior-evidence-binding',
                         'kind', 'reason-code', 'authorization-ref'):
            if opts[required] is None:
                raise PilotError(2, required.replace('-', '_') + '_required')
        normalized = {
            'seq': opts['seq'],
            'prior_attempt': opts['prior-attempt'],
            'prior_evidence_binding': opts['prior-evidence-binding'],
            'kind': opts['kind'],
            'reason_code': opts['reason-code'],
            'authorization_ref': opts['authorization-ref'],
            'replacement_attempt': opts['replacement-attempt'],
            'observation_file': opts['observation-file'],
        }
        return command_authorize(root, normalized)
    if command == 'decision':
        opts = _parse_options(
            args, value=('root', 'authorization-sha', 'authorization-path',
                         'observation-file'))
        root = _root_from(opts)
        normalized = {
            'authorization_sha': opts['authorization-sha'],
            'authorization_path': opts['authorization-path'],
            'observation_file': opts['observation-file'],
        }
        return command_decision(root, normalized)
    if command == 'status':
        opts = _parse_options(args, value=('root', 'observation-file'))
        root = _root_from(opts)
        return command_status(root, {
            'observation_file': opts['observation-file']})
    if command == 'release':
        opts = _parse_options(
            args, value=('root', 'seq', 'attempt', 'observation-file',
                         'observation-out'),
            flag=('plan-only', 'examine-incomplete'))
        root = _root_from(opts)
        return command_release(root, {
            'plan_only': opts['plan-only'],
            'examine_incomplete': opts['examine-incomplete'],
            'seq': opts['seq'],
            'attempt': opts['attempt'],
            'observation_file': opts['observation-file'],
            'observation_out': opts['observation-out'],
        })
    if command == 'qualify-host':
        opts = _parse_options(args, value=('root',))
        return command_qualify_host(_root_from(opts), opts)
    if command == 'validate-attribution':
        opts = _parse_options(args, value=('root',))
        return command_validate_attribution(_root_from(opts), opts)
    return 2


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        _emit_usage()
        return 2
    command = argv[0]
    if command in ('reconcile', 'retry', 'decide'):
        return _retired_command(command)
    if command not in ('verify', 'preregister', 'approve', 'authorize',
                       'decision', 'status', 'release', 'qualify-host',
                       'validate-attribution'):
        sys.stderr.write(f'unknown_command={_safe_scalar(command)}\n')
        _emit_usage()
        return 2
    script_dir = os.path.dirname(os.path.realpath(__file__))
    try:
        load_operational_sources(script_dir)
        return _dispatch(argv)
    except PilotError as exc:
        sys.stderr.write(f'exit_class={exc.exit_class}\n')
        sys.stderr.write(f'error_code={_safe_scalar(exc.code)}\n')
        if exc.message:
            sys.stderr.write(f'error_message={_safe_message(exc.message)}\n')
        for key in sorted(exc.details):
            sys.stderr.write(
                f'detail.{key}={_safe_scalar(exc.details[key])}\n')
        sys.stderr.flush()
        return exc.exit_class
    except Exception as exc:
        sys.stderr.write('exit_class=4\n')
        sys.stderr.write('error_code=unexpected_internal_failure\n')
        sys.stderr.write(f'error_type={type(exc).__name__}\n')
        sys.stderr.flush()
        return 4


if __name__ == '__main__':
    sys.exit(main())
