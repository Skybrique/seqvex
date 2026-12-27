"""Seqvex #139 Rev 4 evidence primitives (Group A Tasks 0-3, Group B Tasks 4-5).

This module contains canonical identity/serialization, lock ownership,
authority-integrity validation, attempt reservation/publication,
present-durability primitives, immutable decision/authorization/qualification
authority, partial inventories, read-only reconstruction and admission policy.
It deliberately contains no capture launcher, no CLI and no benchmark execution.
"""
from __future__ import annotations

import base64
import binascii
import datetime
import fcntl
import hashlib
import json
import os
import re
import stat


class EvidenceError(Exception):
    def __init__(self, code, message='', *, details=None, kind='operational'):
        super().__init__(message or code)
        self.code = code
        self.message = message
        self.details = details or {}
        self.kind = kind

    def __str__(self):
        return f'{self.code}: {self.message}' if self.message else self.code


class ValidationError(EvidenceError):
    def __init__(self, code, message='', **kw):
        kw.setdefault('kind', 'refused')
        super().__init__(code, message, **kw)


class AuthorityCorruption(EvidenceError):
    def __init__(self, code, message='', **kw):
        kw.setdefault('kind', 'conflict')
        super().__init__(code, message, **kw)


class IndeterminateError(EvidenceError):
    def __init__(self, code, message='', **kw):
        kw.setdefault('kind', 'indeterminate')
        super().__init__(code, message, **kw)


class PublicationError(EvidenceError):
    def __init__(self, code, message='', **kw):
        kw.setdefault('kind', 'operational')
        super().__init__(code, message, **kw)


class LockRefusal(EvidenceError):
    def __init__(self, code, message='', **kw):
        kw.setdefault('kind', 'refused')
        super().__init__(code, message, **kw)


SEQ_MIN = 1
SEQ_MAX = 50
SEQ_ID_RE = re.compile(r'^(?:0[1-9]|[1-4][0-9]|50)$')
ATTEMPT_ID_RE = re.compile(r'^attempt-([1-9][0-9]*)$')
HEX64_RE = re.compile(r'^[0-9a-f]{64}$')
UTC_TS_RE = re.compile(
    r'^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?Z$'
)
KEY_RE = re.compile(r'^[a-z][a-z0-9_]*$')

SOURCE_BUNDLE_SCHEMA = 'gb-scaling-pilot-source-bundle-v1'
FINGERPRINT_SCHEMA = 'gb-scaling-pilot-candidate-fingerprint-v1'
PREREGISTRATION_SCHEMA = 'gb-scaling-pilot-preregistration-v1'
APPROVAL_SCHEMA = 'gb-scaling-pilot-approval-v1'
AUTHORIZATION_SCHEMA = 'gb-scaling-pilot-authorization-v1'
DECISION_SCHEMA = 'gb-scaling-pilot-decision-v1'
PARTIAL_INVENTORY_SCHEMA = 'gb-scaling-pilot-partial-inventory-v1'
HOST_QUALIFICATION_SCHEMA = 'gb-scaling-pilot-host-qualification-v1'
ATTRIBUTION_VALIDATION_SCHEMA = 'gb-scaling-pilot-attribution-validation-v1'
QUALIFICATION_SCHEMAS = {
    'host-qualification': HOST_QUALIFICATION_SCHEMA,
    'attribution-validation': ATTRIBUTION_VALIDATION_SCHEMA,
}
ATTEMPT_IDENTITY_SCHEMA = 'gb-scaling-pilot-attempt-identity-v1'
MANIFEST_SCHEMA = 'gb-scaling-pilot-attempt-manifest-v1'
PREDECESSOR_SCHEMA = 'gb-scaling-pilot-predecessor-v1'

CONTENT_ADDRESSED_PATTERNS = {
    'decision': re.compile(r'^decision-([0-9a-f]{64})\.txt$'),
    'authorization': re.compile(r'^authorization-([0-9a-f]{64})\.txt$'),
    'host-qualification': re.compile(r'^host-qualification-([0-9a-f]{64})\.txt$'),
    'attribution-validation': re.compile(
        r'^attribution-validation-([0-9a-f]{64})\.txt$'
    ),
    'partial-inventory': re.compile(r'^partial-inventory-([0-9a-f]{64})\.txt$'),
}

QUALIFICATION_KINDS = frozenset(QUALIFICATION_SCHEMAS)
QUIESCENCE_POSITIVE = 'positive_quiescent'
INVENTORY_OBJECT_TYPES = frozenset({
    'file', 'directory', 'symlink', 'special',
})
OBJECTIVE_CRITERIA = frozenset({'measurement_invalid', 'attempt_incomplete'})
RAW_RESULT_OBSERVATION_SCHEMA = 'gb-scaling-pilot-raw-result-observation-v1'
RAW_RESULT_OBSERVATION_FIELDS = frozenset({
    'schema', 'seq_id', 'attempt_id', 'inventory_sha256', 'determination',
    'validator_identity', 'observed_utc',
})
RAW_RESULT_OBSERVATION_DETERMINATIONS = frozenset({
    'valid_visible_result', 'no_valid_result_established', 'indeterminate',
})
QUALIFICATION_OUTCOMES = frozenset({'success', 'failed', 'incomplete'})

BASE_CAPTURE_ARTIFACTS = frozenset({
    'attempt-identity.txt', 'command.txt', 'start.txt', 'child.txt',
    'end.txt', 'exit-status.txt', 'stdout.log', 'stderr.log', 'validation.txt',
})
PROFILE_EXTRA_ARTIFACTS = frozenset({
    'perf.data', 'perf.version', 'perf.max_sample_rate', 'perf.header',
    'perf.script', 'perf.raw', 'metadata.txt', 'samples.txt',
    'attribution-report.txt', 'attribution-report.err',
})
CAPTURE_REQUIRED_ARTIFACTS = {
    'legacy': BASE_CAPTURE_ARTIFACTS,
    'timing': BASE_CAPTURE_ARTIFACTS,
    'memory': BASE_CAPTURE_ARTIFACTS,
    'replay': BASE_CAPTURE_ARTIFACTS,
    'profile': BASE_CAPTURE_ARTIFACTS | PROFILE_EXTRA_ARTIFACTS,
}
VALIDATION_STATUSES = frozenset({'pass', 'invalid'})
OUTCOME_CLASSES = frozenset({'decision_grade', 'valid_but_inconclusive', 'invalid'})


# ---------------------------------------------------------------------------
# Task 1: sequence, timestamp, canonical serialization, paths and bindings
# ---------------------------------------------------------------------------

def _is_ascii_digits(token):
    return isinstance(token, str) and bool(token) and all(
        '0' <= ch <= '9' for ch in token
    )


def _is_canonical_decimal(token, *, allow_zero=True):
    if not _is_ascii_digits(token):
        return False
    if len(token) > 1 and token[0] == '0':
        return False
    if not allow_zero and token == '0':
        return False
    return True


def _parse_canonical_decimal(token, error_code, *, allow_zero=True):
    if not isinstance(token, str):
        raise ValidationError(error_code,
                              f'noncanonical decimal type: {type(token).__name__}')
    if not _is_canonical_decimal(token, allow_zero=allow_zero):
        raise ValidationError(error_code, f'noncanonical decimal: {token!r}')
    try:
        return int(token, 10)
    except (ValueError, OverflowError) as e:
        raise ValidationError(error_code, f'decimal conversion failed: {e}')


def _format_canonical_uint(value, error_code):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValidationError(
            error_code,
            f'expected nonnegative integer, got {type(value).__name__}')
    if value < 0:
        raise ValidationError(error_code, 'expected nonnegative integer')
    try:
        return str(value)
    except (ValueError, OverflowError) as e:
        raise ValidationError(error_code, f'decimal formatting failed: {e}')


def _validate_objective_criterion(code):
    if not isinstance(code, str) or not KEY_RE.fullmatch(code):
        raise ValidationError('objective_criterion_invalid', repr(code))
    if code not in OBJECTIVE_CRITERIA:
        raise ValidationError('objective_criterion_unsupported', repr(code))
    return code


def validate_seq_id(text):
    return isinstance(text, str) and SEQ_ID_RE.fullmatch(text) is not None


def canonical_seq_id(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return f'{value:02d}' if SEQ_MIN <= value <= SEQ_MAX else None
    if isinstance(value, str) and validate_seq_id(value):
        return value
    return None


def parse_seq_input(token):
    if not _is_ascii_digits(token):
        return None, 'seq_format'
    stripped = token.lstrip('0')
    if not stripped or len(stripped) > 2:
        return None, 'seq_out_of_range'
    num = int(stripped, 10)
    if num < SEQ_MIN or num > SEQ_MAX:
        return None, 'seq_out_of_range'
    return {'num': num, 'id': canonical_seq_id(num)}, None


def next_seq_state(last, kind):
    if kind == 'ledger':
        if last in (None, '', 'none'):
            num = 0
        else:
            if not validate_seq_id(last):
                return None, 'seq_format'
            num = int(last, 10)
    elif kind == 'plan':
        if last is None or last == '':
            num = 0
        else:
            if not _is_ascii_digits(last):
                return None, 'seq_format'
            stripped = last.lstrip('0')
            if not stripped:
                num = 0
            elif len(stripped) > 2:
                return None, 'seq_out_of_range'
            else:
                num = int(stripped, 10)
                if num > SEQ_MAX:
                    return None, 'seq_out_of_range'
    else:
        return None, 'seq_format'
    next_num = num + 1
    if next_num > SEQ_MAX:
        return {'num': next_num, 'id': ''}, None
    return {'num': next_num, 'id': canonical_seq_id(next_num)}, None


def require_seq_id(text):
    if not isinstance(text, str):
        raise ValidationError('seq_format',
                              f'invalid sequence id type: {type(text).__name__}')
    if not validate_seq_id(text):
        raise ValidationError('seq_format', f'noncanonical sequence id: {text!r}')
    return text


def parse_attempt_id(text):
    if not isinstance(text, str):
        raise ValidationError('attempt_id_format',
                              f'invalid attempt id type: {type(text).__name__}')
    m = ATTEMPT_ID_RE.fullmatch(text)
    if not m:
        raise ValidationError('attempt_id_format', f'invalid attempt id: {text!r}')
    try:
        return int(m.group(1), 10)
    except (ValueError, OverflowError) as e:
        raise ValidationError('attempt_id_format',
                              f'attempt id conversion failed: {e}')


def canonical_attempt_id(num):
    if not isinstance(num, int) or isinstance(num, bool):
        raise ValidationError(
            'attempt_id_history',
            f'invalid attempt number type: {type(num).__name__}')
    if num < 1:
        raise ValidationError('attempt_id_history',
                              'attempt number must be at least 1')
    try:
        return f'attempt-{num}'
    except (ValueError, OverflowError) as e:
        raise ValidationError('attempt_id_history',
                              f'attempt id formatting failed: {e}')


def attempt_relative_path(seq_id, attempt_id):
    require_seq_id(seq_id)
    parse_attempt_id(attempt_id)
    return f'capture-{seq_id}/{attempt_id}'


def require_hex64(value, label='digest'):
    if not isinstance(value, str):
        raise ValidationError('digest_format',
                              f'invalid {label} type: {type(value).__name__}')
    if not HEX64_RE.fullmatch(value):
        raise ValidationError('digest_format', f'invalid {label}: {value!r}')
    return value


def validate_utc_timestamp(text):
    if not isinstance(text, str):
        return False
    m = UTC_TS_RE.fullmatch(text)
    if not m:
        return False
    year, month, day, hour, minute, second = (int(m.group(i), 10) for i in range(1, 7))
    try:
        datetime.date(year, month, day)
    except ValueError:
        return False
    return 0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59


def require_utc_timestamp(text, label='timestamp'):
    if not isinstance(text, str):
        raise ValidationError(
            'calendar_timestamp_invalid',
            f'invalid UTC calendar {label} type: {type(text).__name__}')
    if not validate_utc_timestamp(text):
        raise ValidationError('calendar_timestamp_invalid',
                              f'invalid UTC calendar {label}: {text!r}')
    return text


def _utc_instant_key(text):
    if not isinstance(text, str):
        raise ValidationError(
            'calendar_timestamp_invalid',
            f'invalid UTC timestamp type: {type(text).__name__}')
    m = UTC_TS_RE.fullmatch(text)
    if not m:
        raise ValidationError('calendar_timestamp_invalid',
                              f'invalid UTC timestamp: {text!r}')
    year, month, day, hour, minute, second = (
        int(m.group(i), 10) for i in range(1, 7))
    try:
        datetime.date(year, month, day)
    except ValueError:
        raise ValidationError('calendar_timestamp_invalid',
                              f'invalid UTC timestamp: {text!r}')
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and
            0 <= second <= 59):
        raise ValidationError('calendar_timestamp_invalid',
                              f'invalid UTC timestamp: {text!r}')
    fraction = m.group(7) or ''
    fraction_ns = int(fraction.ljust(9, '0'), 10) if fraction else 0
    return (year, month, day, hour, minute, second, fraction_ns)


def _validate_utc_order(started_utc, ended_utc):
    require_utc_timestamp(started_utc, 'started')
    require_utc_timestamp(ended_utc, 'ended')
    if _utc_instant_key(started_utc) > _utc_instant_key(ended_utc):
        raise ValidationError('manifest_time_order')


def _check_value(value, label='value'):
    if not isinstance(value, str):
        raise ValidationError('record_value_type', f'{label} is not str')
    if any(ch in value for ch in ('\n', '\r', '\x00')):
        raise ValidationError('record_value_control',
                              f'{label} contains forbidden control char')
    return value


def serialize_canonical_fields(fields, *, repeated_keys=()):
    repeated = set(repeated_keys)
    seen = set()
    out = []
    for key, value in fields:
        if not isinstance(key, str) or not KEY_RE.fullmatch(key):
            raise ValidationError('record_key_invalid', f'invalid key: {key!r}')
        if key in seen and key not in repeated:
            raise ValidationError('record_key_duplicate', f'duplicate key: {key}')
        seen.add(key)
        _check_value(value, key)
        out.append(f'{key}={value}\n')
    return ''.join(out).encode('utf-8')


def serialize_checksummed_fields(fields, *, repeated_keys=(),
                                 checksum_field='checksum_sha256'):
    payload = serialize_canonical_fields(fields, repeated_keys=repeated_keys)
    digest = hashlib.sha256(payload).hexdigest()
    return payload + f'{checksum_field}={digest}\n'.encode('utf-8')


def parse_checksummed_fields(data, *, repeated_keys=(),
                             checksum_field='checksum_sha256'):
    if not isinstance(data, (bytes, bytearray)):
        raise ValidationError('record_not_bytes')
    if not data or not data.endswith(b'\n'):
        raise ValidationError('record_truncated_or_no_terminal_lf')
    if b'\r' in data or b'\x00' in data:
        raise ValidationError('record_forbidden_control')
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as e:
        raise ValidationError('record_not_utf8', str(e))
    lines = text.split('\n')[:-1]
    if not lines:
        raise ValidationError('record_empty')
    payload_lines = lines[:-1]
    checksum_line = lines[-1]
    if not checksum_line.startswith(checksum_field + '='):
        raise ValidationError('record_missing_checksum')
    checksum_value = checksum_line.split('=', 1)[1]
    if not HEX64_RE.fullmatch(checksum_value):
        raise ValidationError('record_checksum_format')
    payload = ''.join(line + '\n' for line in payload_lines).encode('utf-8')
    if hashlib.sha256(payload).hexdigest() != checksum_value:
        raise ValidationError('record_checksum_mismatch')
    repeated = set(repeated_keys)
    seen = set()
    fields = []
    for line in payload_lines:
        if '=' not in line:
            raise ValidationError('record_malformed_line', line)
        key, value = line.split('=', 1)
        if not KEY_RE.fullmatch(key):
            raise ValidationError('record_key_invalid', key)
        if key == checksum_field:
            raise ValidationError('record_payload_checksum_key', key)
        if key in seen and key not in repeated:
            raise ValidationError('record_key_duplicate', key)
        seen.add(key)
        _check_value(value, key)
        fields.append((key, value))
    return fields


def fields_to_dict(fields, *, repeated_allowed=()):
    repeated_allowed = set(repeated_allowed)
    result = {}
    repeated = {}
    for key, value in fields:
        if key in repeated_allowed:
            repeated.setdefault(key, []).append(value)
        elif key in result:
            raise ValidationError('record_key_duplicate', key)
        else:
            result[key] = value
    for key, values in repeated.items():
        result[key] = values
    return result


def require_fields_order(fields, expected):
    keys = [k for k, _ in fields]
    if len(keys) != len(set(keys)):
        raise ValidationError('record_key_duplicate')
    expected_list = list(expected)
    if keys != expected_list:
        missing = [k for k in expected_list if k not in keys]
        extra = [k for k in keys if k not in expected_list]
        raise ValidationError('record_field_order',
                              f'missing={missing} extra={extra} order={keys}')


def validate_relative_path(relpath):
    if not isinstance(relpath, str) or relpath == '':
        raise ValidationError('path_empty')
    if '\x00' in relpath or '\n' in relpath or '\r' in relpath:
        raise ValidationError('path_forbidden_char')
    if relpath.startswith('/'):
        raise ValidationError('path_absolute')
    parts = relpath.split('/')
    if any(p in ('', '.', '..') for p in parts):
        raise ValidationError('path_unsafe', relpath)
    return relpath


def _resolve_campaign_relative_path(root, relpath, *, label=None):
    """Resolve a campaign-relative path with no symlinked parent components."""
    root = canonical_root_string(root, must_exist=True)
    validate_relative_path(relpath)
    label = label or relpath
    current = root
    for part in relpath.split('/')[:-1]:
        current = os.path.join(current, part)
        lst = _lstat_optional(current, label=label)
        if lst is None:
            raise AuthorityCorruption('authority_path_missing', label)
        if stat.S_ISLNK(lst.st_mode):
            raise AuthorityCorruption('authority_path_symlink_component', label)
        if not stat.S_ISDIR(lst.st_mode):
            raise AuthorityCorruption('authority_path_not_directory', label)
    return os.path.join(root, relpath)


def encode_relpath(relpath):
    validate_relative_path(relpath)
    raw = relpath.encode('utf-8')
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode('ascii')


def decode_relpath(token):
    if not isinstance(token, str):
        raise ValidationError(
            'path_encoding_invalid',
            f'invalid path token type: {type(token).__name__}')
    if not token or not re.fullmatch(r'[A-Za-z0-9_-]+', token):
        raise ValidationError('path_encoding_invalid', repr(token))
    padding = '=' * ((4 - len(token) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(token + padding)
        rel = raw.decode('utf-8')
    except (binascii.Error, UnicodeDecodeError) as e:
        raise ValidationError('path_encoding_invalid', str(e))
    validate_relative_path(rel)
    if encode_relpath(rel) != token:
        raise ValidationError('path_encoding_noncanonical', token)
    return rel


def encode_b64(data):
    if not isinstance(data, (bytes, bytearray)):
        raise ValidationError('b64_input_type')
    return base64.urlsafe_b64encode(bytes(data)).rstrip(b'=').decode('ascii')


def decode_b64(token):
    if not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9_-]*', token):
        raise ValidationError('b64_invalid')
    padding = '=' * ((4 - len(token) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(token + padding)
    except binascii.Error as e:
        raise ValidationError('b64_invalid', str(e))
    if encode_b64(raw) != token:
        raise ValidationError('b64_noncanonical')
    return raw


def encode_cell(cell_text):
    if not isinstance(cell_text, str) or '\x00' in cell_text or '\n' in cell_text:
        raise ValidationError('cell_format')
    raw = cell_text.encode('utf-8')
    return encode_b64(raw), hashlib.sha256(raw).hexdigest()


def encode_command_argv(argv):
    if not isinstance(argv, (list, tuple)) or any(
            not isinstance(a, str) or '\x00' in a for a in argv):
        raise ValidationError('command_format')
    raw = json.dumps(list(argv), ensure_ascii=False,
                     separators=(',', ':')).encode('utf-8')
    return encode_b64(raw)


def canonical_root_string(path, *, must_exist=False):
    if not isinstance(path, str):
        raise ValidationError('campaign_root_not_absolute',
                              f'invalid campaign root type: {type(path).__name__}')
    if not path or not os.path.isabs(path):
        raise ValidationError('campaign_root_not_absolute', repr(path))
    norm = os.path.normpath(path)
    if norm != path or norm == '/':
        raise ValidationError('campaign_root_not_canonical', repr(path))
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        if must_exist:
            raise ValidationError('campaign_root_missing', path)
    except OSError as e:
        raise IndeterminateError('campaign_root_inspection_failed', str(e),
                                 details={'path': path})
    else:
        if stat.S_ISLNK(lst.st_mode):
            raise ValidationError('campaign_root_symlink', path)
        if not stat.S_ISDIR(lst.st_mode):
            raise ValidationError('campaign_root_not_directory', path)
        if os.path.realpath(path) != path:
            raise ValidationError('campaign_root_symlink_component', path)
    return path


def derive_campaign_id(preregistration_bytes):
    return hashlib.sha256(preregistration_bytes).hexdigest()


def content_addressed_name(kind, data):
    if kind not in CONTENT_ADDRESSED_PATTERNS:
        raise ValidationError('authority_kind_unknown', kind)
    digest = hashlib.sha256(data).hexdigest()
    prefix = {
        'decision': 'decision',
        'authorization': 'authorization',
        'host-qualification': 'host-qualification',
        'attribution-validation': 'attribution-validation',
        'partial-inventory': 'partial-inventory',
    }[kind]
    return f'{prefix}-{digest}.txt'


# ---------------------------------------------------------------------------
# Task 1: source bundle, candidate fingerprint, predecessor and attempt identity
# ---------------------------------------------------------------------------

def serialize_source_bundle(entries):
    normalized = []
    seen = set()
    for relpath, data in entries:
        validate_relative_path(relpath)
        if relpath in seen:
            raise ValidationError('source_bundle_duplicate_path', relpath)
        seen.add(relpath)
        if not isinstance(data, (bytes, bytearray)):
            raise ValidationError('source_bundle_data_type', relpath)
        normalized.append((relpath, bytes(data)))
    normalized.sort(key=lambda x: x[0].encode('utf-8'))
    lines = [('schema', SOURCE_BUNDLE_SCHEMA), ('path_count', str(len(normalized)))]
    for rel, data in normalized:
        lines.append(('file',
                      f'{encode_relpath(rel)} size={len(data)} '
                      f'sha256={hashlib.sha256(data).hexdigest()}'))
    manifest = serialize_canonical_fields(lines, repeated_keys={'file'})
    return manifest, hashlib.sha256(manifest).hexdigest()


def parse_source_bundle(data):
    if not isinstance(data, (bytes, bytearray)) or not data.endswith(b'\n'):
        raise ValidationError('source_bundle_truncated')
    if b'\r' in data or b'\x00' in data:
        raise ValidationError('source_bundle_control_char')
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as e:
        raise ValidationError('source_bundle_not_utf8', str(e))
    lines = text.split('\n')[:-1]
    if len(lines) < 2:
        raise ValidationError('source_bundle_malformed')
    seen = set()
    fields = []
    for line in lines:
        if '=' not in line:
            raise ValidationError('source_bundle_malformed_line', line)
        key, value = line.split('=', 1)
        if not KEY_RE.fullmatch(key):
            raise ValidationError('source_bundle_key_invalid', key)
        if key in seen and key != 'file':
            raise ValidationError('source_bundle_duplicate_key', key)
        seen.add(key)
        _check_value(value, key)
        fields.append((key, value))
    if fields[0] != ('schema', SOURCE_BUNDLE_SCHEMA):
        raise ValidationError('source_bundle_schema')
    if fields[1][0] != 'path_count':
        raise ValidationError('source_bundle_path_count_order')
    count = _parse_canonical_decimal(fields[1][1], 'source_bundle_path_count')
    files = {}
    order = []
    for key, value in fields[2:]:
        if key != 'file':
            raise ValidationError('source_bundle_unexpected_field', key)
        parts = value.split(' ')
        if len(parts) != 3:
            raise ValidationError('source_bundle_file_format', value)
        enc, size_s, sha_s = parts
        if not size_s.startswith('size=') or not sha_s.startswith('sha256='):
            raise ValidationError('source_bundle_file_format', value)
        size_txt = size_s[5:]
        size = _parse_canonical_decimal(size_txt, 'source_bundle_size')
        digest = sha_s[7:]
        require_hex64(digest, 'source bundle file digest')
        rel = decode_relpath(enc)
        if rel in files:
            raise ValidationError('source_bundle_duplicate_path', rel)
        files[rel] = {'size': size, 'sha256': digest}
        order.append(rel)
    if len(files) != count:
        raise ValidationError('source_bundle_path_count_mismatch')
    raw_order = [r.encode('utf-8') for r in order]
    if raw_order != sorted(raw_order):
        raise ValidationError('source_bundle_unsorted')
    return {'schema': SOURCE_BUNDLE_SCHEMA, 'path_count': count,
            'files': files, 'sha256': hashlib.sha256(bytes(data)).hexdigest()}


def build_fingerprint_bytes(*, design_sha256, plan_sha256, source_bundle_sha256,
                            harness_sha256, cargo_toml_sha256,
                            cargo_lock_sha256, exe_ord_sha256, exe_sym_sha256,
                            python_executable, python_version, created_utc):
    checks = [
        (design_sha256, 'design'), (plan_sha256, 'plan'),
        (source_bundle_sha256, 'source_bundle'), (harness_sha256, 'harness'),
        (cargo_toml_sha256, 'cargo_toml'), (cargo_lock_sha256, 'cargo_lock'),
        (exe_ord_sha256, 'exe_ord'), (exe_sym_sha256, 'exe_sym'),
    ]
    for value, label in checks:
        require_hex64(value, label)
    require_utc_timestamp(created_utc, 'created')
    fields = [
        ('schema', FINGERPRINT_SCHEMA),
        ('design_sha256', design_sha256),
        ('plan_sha256', plan_sha256),
        ('source_bundle_sha256', source_bundle_sha256),
        ('harness_sha256', harness_sha256),
        ('cargo_toml_sha256', cargo_toml_sha256),
        ('cargo_lock_sha256', cargo_lock_sha256),
        ('exe_ord_sha256', exe_ord_sha256),
        ('exe_sym_sha256', exe_sym_sha256),
        ('python_executable', _check_value(python_executable, 'python')),
        ('python_version', _check_value(python_version, 'python_version')),
        ('created_utc', created_utc),
    ]
    return serialize_checksummed_fields(fields)


FINGERPRINT_FIELDS = [
    'schema', 'design_sha256', 'plan_sha256', 'source_bundle_sha256',
    'harness_sha256', 'cargo_toml_sha256', 'cargo_lock_sha256',
    'exe_ord_sha256', 'exe_sym_sha256', 'python_executable',
    'python_version', 'created_utc',
]


def parse_fingerprint_bytes(data):
    fields = parse_checksummed_fields(data)
    if any(key == 'fingerprint_sha256' for key, _ in fields):
        raise ValidationError('fingerprint_self_digest_forbidden')
    require_fields_order(fields, FINGERPRINT_FIELDS)
    d = fields_to_dict(fields)
    if d['schema'] != FINGERPRINT_SCHEMA:
        raise ValidationError('fingerprint_schema')
    for key in ['design_sha256', 'plan_sha256', 'source_bundle_sha256',
                'harness_sha256', 'cargo_toml_sha256', 'cargo_lock_sha256',
                'exe_ord_sha256', 'exe_sym_sha256']:
        require_hex64(d[key], key)
    require_utc_timestamp(d['created_utc'], 'created')
    return d


def compute_predecessor_binding(prev_seq_id, prev_attempt_id,
                                prev_identity_sha256, prev_manifest_sha256):
    require_seq_id(prev_seq_id)
    parse_attempt_id(prev_attempt_id)
    require_hex64(prev_identity_sha256, 'predecessor identity')
    require_hex64(prev_manifest_sha256, 'predecessor manifest')
    payload = (
        f'{PREDECESSOR_SCHEMA}\n'
        f'seq_id={prev_seq_id}\n'
        f'attempt_id={prev_attempt_id}\n'
        f'attempt_identity_sha256={prev_identity_sha256}\n'
        f'attempt_manifest_sha256={prev_manifest_sha256}\n'
    ).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def require_predecessor_binding(value):
    if value == 'none':
        return value
    return require_hex64(value, 'predecessor_binding')


def build_attempt_identity_bytes(*, campaign_id, campaign_root,
                                 preregistration_sha256, approval_sha256,
                                 fingerprint_sha256, source_bundle_sha256,
                                 seq_id, cell_b64, cell_sha256, attempt_id,
                                 predecessor_binding, command_b64, created_utc,
                                 replacement_decision_sha256=None):
    require_hex64(campaign_id, 'campaign_id')
    canonical_root_string(campaign_root)
    for value, label in [
        (preregistration_sha256, 'preregistration_sha256'),
        (approval_sha256, 'approval_sha256'),
        (fingerprint_sha256, 'fingerprint_sha256'),
        (source_bundle_sha256, 'source_bundle_sha256'),
        (cell_sha256, 'cell_sha256'),
    ]:
        require_hex64(value, label)
    require_seq_id(seq_id)
    decode_b64(cell_b64)
    parse_attempt_id(attempt_id)
    require_predecessor_binding(predecessor_binding)
    decode_b64(command_b64)
    require_utc_timestamp(created_utc, 'created')
    replacement = 'none'
    if replacement_decision_sha256 is not None:
        replacement = require_hex64(replacement_decision_sha256,
                                    'replacement_decision_sha256')
    fields = [
        ('schema', ATTEMPT_IDENTITY_SCHEMA),
        ('campaign_id', campaign_id),
        ('campaign_root', campaign_root),
        ('preregistration_sha256', preregistration_sha256),
        ('approval_sha256', approval_sha256),
        ('fingerprint_sha256', fingerprint_sha256),
        ('source_bundle_sha256', source_bundle_sha256),
        ('seq_id', seq_id),
        ('cell_b64', cell_b64),
        ('cell_sha256', cell_sha256),
        ('attempt_id', attempt_id),
        ('replacement_decision_sha256', replacement),
        ('predecessor_binding', predecessor_binding),
        ('command_b64', command_b64),
        ('created_utc', created_utc),
    ]
    return serialize_checksummed_fields(fields)


ATTEMPT_IDENTITY_FIELDS = [
    'schema', 'campaign_id', 'campaign_root', 'preregistration_sha256',
    'approval_sha256', 'fingerprint_sha256', 'source_bundle_sha256',
    'seq_id', 'cell_b64', 'cell_sha256', 'attempt_id',
    'replacement_decision_sha256', 'predecessor_binding', 'command_b64',
    'created_utc',
]


def parse_attempt_identity_bytes(data):
    fields = parse_checksummed_fields(data)
    require_fields_order(fields, ATTEMPT_IDENTITY_FIELDS)
    d = fields_to_dict(fields)
    if d['schema'] != ATTEMPT_IDENTITY_SCHEMA:
        raise ValidationError('attempt_identity_schema')
    for key in ['campaign_id', 'preregistration_sha256', 'approval_sha256',
                'fingerprint_sha256', 'source_bundle_sha256', 'cell_sha256']:
        require_hex64(d[key], key)
    canonical_root_string(d['campaign_root'])
    require_seq_id(d['seq_id'])
    decode_b64(d['cell_b64'])
    parse_attempt_id(d['attempt_id'])
    require_predecessor_binding(d['predecessor_binding'])
    decode_b64(d['command_b64'])
    require_utc_timestamp(d['created_utc'], 'created')
    if d['replacement_decision_sha256'] != 'none':
        require_hex64(d['replacement_decision_sha256'], 'replacement decision')
    return d


# ---------------------------------------------------------------------------
# Task 1/2: authority schemas and schema-specific prerequisite primitives
# ---------------------------------------------------------------------------

def build_preregistration_bytes(*, design_sha256, plan_sha256,
                                candidate_fingerprint_sha256,
                                source_bundle_sha256, approved_prefix_end,
                                captures, objective_criteria=()):
    for value, label in [
        (design_sha256, 'design'), (plan_sha256, 'plan'),
        (candidate_fingerprint_sha256, 'fingerprint'),
        (source_bundle_sha256, 'source_bundle'),
    ]:
        require_hex64(value, label)
    if not isinstance(approved_prefix_end, int) or isinstance(approved_prefix_end, bool) \
            or not (1 <= approved_prefix_end <= SEQ_MAX):
        raise ValidationError('prefix_end_invalid')
    if not captures:
        raise ValidationError('preregistration_captures_empty')
    criteria = sorted({_validate_objective_criterion(code)
                       for code in objective_criteria},
                      key=lambda c: c.encode('utf-8'))
    fields = [
        ('schema', PREREGISTRATION_SCHEMA),
        ('design_sha256', design_sha256),
        ('plan_sha256', plan_sha256),
        ('candidate_fingerprint_sha256', candidate_fingerprint_sha256),
        ('source_bundle_sha256', source_bundle_sha256),
        ('approved_prefix_end', str(approved_prefix_end)),
        ('capture_count', str(len(captures))),
    ]
    for c in captures:
        _check_value(c, 'capture')
        fields.append(('capture', c))
    for code in criteria:
        fields.append(('objective_criterion', code))
    return serialize_checksummed_fields(
        fields, repeated_keys={'capture', 'objective_criterion'})


def parse_preregistration_bytes(data):
    fields = parse_checksummed_fields(
        data, repeated_keys={'capture', 'objective_criterion'})
    keys = [k for k, _ in fields]
    for forbidden in ('campaign_id', 'preregistration_sha256'):
        if forbidden in keys:
            raise ValidationError('preregistration_self_digest_forbidden', forbidden)
    expected_prefix = [
        'schema', 'design_sha256', 'plan_sha256',
        'candidate_fingerprint_sha256', 'source_bundle_sha256',
        'approved_prefix_end', 'capture_count',
    ]
    if keys[:len(expected_prefix)] != expected_prefix:
        raise ValidationError('preregistration_field_order')
    tail = keys[len(expected_prefix):]
    seen_criterion = False
    for key in tail:
        if key == 'capture':
            if seen_criterion:
                raise ValidationError('preregistration_field_order')
        elif key == 'objective_criterion':
            seen_criterion = True
        else:
            raise ValidationError('preregistration_unexpected_field')
    d = {}
    captures = []
    criteria = []
    for key, value in fields:
        if key == 'capture':
            captures.append(value)
        elif key == 'objective_criterion':
            criteria.append(_validate_objective_criterion(value))
        elif key in d:
            raise ValidationError('preregistration_duplicate_key', key)
        else:
            d[key] = value
    if d['schema'] != PREREGISTRATION_SCHEMA:
        raise ValidationError('preregistration_schema')
    for key in ['design_sha256', 'plan_sha256',
                'candidate_fingerprint_sha256', 'source_bundle_sha256']:
        require_hex64(d[key], key)
    prefix_end = _parse_canonical_decimal(d['approved_prefix_end'],
                                          'preregistration_int_field')
    count = _parse_canonical_decimal(d['capture_count'],
                                     'preregistration_int_field')
    if not (1 <= prefix_end <= SEQ_MAX) or len(captures) != count:
        raise ValidationError('preregistration_count_or_prefix')
    if criteria != sorted(set(criteria), key=lambda c: c.encode('utf-8')):
        raise ValidationError('preregistration_objective_criteria_order')
    d['approved_prefix_end'] = prefix_end
    d['captures'] = captures
    d['objective_criteria'] = criteria
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


def build_approval_bytes(*, preregistration_bytes, candidate_fingerprint_sha256,
                         source_bundle_sha256, exe_ord_sha256, exe_sym_sha256,
                         campaign_root, design_sha256, plan_sha256,
                         approved_prefix_end=42, approved=True):
    prereg = parse_preregistration_bytes(preregistration_bytes)
    for value, label in [
        (candidate_fingerprint_sha256, 'fingerprint'),
        (source_bundle_sha256, 'source_bundle'),
        (exe_ord_sha256, 'exe_ord'), (exe_sym_sha256, 'exe_sym'),
        (design_sha256, 'design'), (plan_sha256, 'plan'),
    ]:
        require_hex64(value, label)
    canonical_root = canonical_root_string(campaign_root)
    if not approved:
        raise ValidationError('approval_not_approved')
    if approved_prefix_end != prereg['approved_prefix_end']:
        raise ValidationError('approval_prefix_mismatch')
    fields = [
        ('schema', APPROVAL_SCHEMA),
        ('campaign_id', derive_campaign_id(preregistration_bytes)),
        ('campaign_root', canonical_root),
        ('preregistration_sha256',
         hashlib.sha256(preregistration_bytes).hexdigest()),
        ('candidate_fingerprint_sha256', candidate_fingerprint_sha256),
        ('source_bundle_sha256', source_bundle_sha256),
        ('exe_ord_sha256', exe_ord_sha256),
        ('exe_sym_sha256', exe_sym_sha256),
        ('design_sha256', design_sha256),
        ('plan_sha256', plan_sha256),
        ('approved', 'true'),
        ('approved_prefix_end', str(approved_prefix_end)),
    ]
    return serialize_checksummed_fields(fields)


APPROVAL_FIELDS = [
    'schema', 'campaign_id', 'campaign_root', 'preregistration_sha256',
    'candidate_fingerprint_sha256', 'source_bundle_sha256', 'exe_ord_sha256',
    'exe_sym_sha256', 'design_sha256', 'plan_sha256', 'approved',
    'approved_prefix_end',
]


def parse_approval_bytes(data, *, preregistration_bytes=None,
                         expected_root=None):
    fields = parse_checksummed_fields(data)
    keys = [k for k, _ in fields]
    if 'approval_sha256' in keys:
        raise ValidationError('approval_self_digest_forbidden')
    require_fields_order(fields, APPROVAL_FIELDS)
    d = fields_to_dict(fields)
    if d['schema'] != APPROVAL_SCHEMA:
        raise ValidationError('approval_schema')
    require_hex64(d['campaign_id'], 'campaign_id')
    canonical_root_string(d['campaign_root'])
    if expected_root is not None:
        if canonical_root_string(expected_root) != d['campaign_root']:
            raise ValidationError('approval_root_mismatch')
    for key in ['preregistration_sha256', 'candidate_fingerprint_sha256',
                'source_bundle_sha256', 'exe_ord_sha256', 'exe_sym_sha256',
                'design_sha256', 'plan_sha256']:
        require_hex64(d[key], key)
    if d['approved'] != 'true':
        raise ValidationError('approval_not_approved')
    prefix_end = _parse_canonical_decimal(d['approved_prefix_end'],
                                          'approval_prefix')
    if not (1 <= prefix_end <= SEQ_MAX):
        raise ValidationError('approval_prefix')
    d['approved_prefix_end'] = prefix_end
    if preregistration_bytes is not None:
        sha = hashlib.sha256(preregistration_bytes).hexdigest()
        if d['preregistration_sha256'] != sha:
            raise ValidationError('approval_prereg_digest_mismatch')
        if d['campaign_id'] != sha:
            raise ValidationError('approval_campaign_id_mismatch')
        prereg = parse_preregistration_bytes(preregistration_bytes)
        if prereg['approved_prefix_end'] != prefix_end:
            raise ValidationError('approval_prefix_mismatch')
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


def build_authorization_bytes(*, approval_bytes, campaign_root, seq_id,
                              cell_sha256, prior_attempt_id,
                              prior_evidence_binding, authorization_kind,
                              reason_code, authorization_ref, created_utc,
                              replacement_attempt_id=None):
    approval = parse_approval_bytes(approval_bytes, expected_root=campaign_root)
    require_seq_id(seq_id)
    require_hex64(cell_sha256, 'cell_sha256')
    parse_attempt_id(prior_attempt_id)
    require_hex64(prior_evidence_binding, 'prior_evidence_binding')
    if authorization_kind not in ('exclude_only', 'replace'):
        raise ValidationError('authorization_kind')
    if authorization_kind == 'exclude_only':
        if replacement_attempt_id is not None:
            raise ValidationError('terminal_exclusion_replacement_forbidden')
    else:
        if replacement_attempt_id is None:
            raise ValidationError('replacement_authorization_id_required')
        parse_attempt_id(replacement_attempt_id)
    if not reason_code or not authorization_ref:
        raise ValidationError('authorization_reason_ref_required')
    require_utc_timestamp(created_utc, 'created')
    fields = [
        ('schema', AUTHORIZATION_SCHEMA),
        ('campaign_id', approval['campaign_id']),
        ('campaign_root', approval['campaign_root']),
        ('approval_sha256', approval['sha256']),
        ('seq_id', seq_id),
        ('cell_sha256', cell_sha256),
        ('prior_attempt_id', prior_attempt_id),
        ('prior_evidence_binding', prior_evidence_binding),
        ('authorization_kind', authorization_kind),
        ('reason_code', reason_code),
        ('authorization_ref', authorization_ref),
    ]
    if authorization_kind == 'replace':
        fields.append(('replacement_attempt_id', replacement_attempt_id))
    fields.append(('created_utc', created_utc))
    return serialize_checksummed_fields(fields)


def parse_authorization_bytes(data, *, approval_bytes=None, expected_root=None):
    fields = parse_checksummed_fields(data)
    keys = [k for k, _ in fields]
    if 'authorization_sha256' in keys:
        raise ValidationError('authorization_self_digest_forbidden')
    d = {}
    replacement = None
    order_keys = []
    for key, value in fields:
        if key == 'replacement_attempt_id':
            if replacement is not None:
                raise ValidationError('authorization_duplicate_key', key)
            replacement = value
        elif key in d:
            raise ValidationError('authorization_duplicate_key', key)
        else:
            d[key] = value
        order_keys.append(key)
    required_without_replacement = [
        'schema', 'campaign_id', 'campaign_root', 'approval_sha256', 'seq_id',
        'cell_sha256', 'prior_attempt_id', 'prior_evidence_binding',
        'authorization_kind', 'reason_code', 'authorization_ref',
        'created_utc',
    ]
    required_with_replacement = [
        'schema', 'campaign_id', 'campaign_root', 'approval_sha256', 'seq_id',
        'cell_sha256', 'prior_attempt_id', 'prior_evidence_binding',
        'authorization_kind', 'reason_code', 'authorization_ref',
        'replacement_attempt_id', 'created_utc',
    ]
    if order_keys not in (required_without_replacement, required_with_replacement):
        raise ValidationError('authorization_field_order')
    if d['schema'] != AUTHORIZATION_SCHEMA:
        raise ValidationError('authorization_schema')
    require_hex64(d['campaign_id'], 'campaign_id')
    canonical_root_string(d['campaign_root'])
    if expected_root is not None and canonical_root_string(expected_root) != d['campaign_root']:
        raise ValidationError('authorization_root_mismatch')
    require_hex64(d['approval_sha256'], 'approval_sha256')
    require_seq_id(d['seq_id'])
    require_hex64(d['cell_sha256'], 'cell_sha256')
    parse_attempt_id(d['prior_attempt_id'])
    require_hex64(d['prior_evidence_binding'], 'prior_evidence_binding')
    if not d['reason_code'] or not d['authorization_ref']:
        raise ValidationError('authorization_reason_ref_required')
    require_utc_timestamp(d['created_utc'], 'created')
    kind = d['authorization_kind']
    if kind == 'exclude_only':
        if replacement is not None:
            raise ValidationError('terminal_exclusion_replacement_forbidden')
    elif kind == 'replace':
        if replacement is None:
            raise ValidationError('replacement_authorization_id_required')
        parse_attempt_id(replacement)
    else:
        raise ValidationError('authorization_kind')
    if approval_bytes is not None:
        approval = parse_approval_bytes(approval_bytes, expected_root=expected_root)
        if d['campaign_id'] != approval['campaign_id']:
            raise ValidationError('authorization_campaign_mismatch')
        if d['campaign_root'] != approval['campaign_root']:
            raise ValidationError('authorization_root_mismatch')
        if d['approval_sha256'] != approval['sha256']:
            raise ValidationError('authorization_approval_mismatch')
    d['replacement_attempt_id'] = replacement
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


# ---------------------------------------------------------------------------
# Task 2: object integrity and authority validation primitives
# ---------------------------------------------------------------------------

def _close_fd(fd):
    os.close(fd)


def _lstat_optional(path, *, label='object'):
    """Return lstat result or None only for proven FileNotFoundError."""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise IndeterminateError('filesystem_inspection_failed',
                                 f'{label}: {e}')


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    except Exception:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise
    _close_fd(fd)


def _stat_identity(lst):
    return (lst.st_dev, lst.st_ino)


def _read_regular_bytes(path, *, label='file', missing_is_indeterminate=False,
                        expected_identity=None):
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        if missing_is_indeterminate:
            raise IndeterminateError('filesystem_object_disappeared',
                                     f'{label} disappeared during inspection')
        raise AuthorityCorruption('authority_record_missing', f'{label} missing')
    except OSError as e:
        raise IndeterminateError('authority_record_unreadable',
                                 f'{label}: {e}')
    if expected_identity is not None and _stat_identity(lst) != expected_identity:
        raise IndeterminateError('filesystem_object_identity_changed',
                                 f'{label} identity changed during inspection')
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise AuthorityCorruption('authority_record_unsupported_object', label)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        raise IndeterminateError('filesystem_object_disappeared',
                                 f'{label} disappeared during inspection')
    except OSError as e:
        raise IndeterminateError('authority_record_unreadable',
                                 f'{label}: {e}')
    read_error = None
    data = None
    try:
        try:
            fst = os.fstat(fd)
        except OSError as e:
            raise IndeterminateError('authority_record_fstat_failed',
                                     f'{label}: {e}')
        if not stat.S_ISREG(fst.st_mode) or fst.st_dev != lst.st_dev or \
                fst.st_ino != lst.st_ino:
            raise IndeterminateError('filesystem_object_identity_changed',
                                     f'{label} identity changed during inspection')
        chunks = []
        while True:
            try:
                chunk = os.read(fd, 1024 * 1024)
            except OSError as e:
                raise IndeterminateError('authority_record_unreadable',
                                         f'{label}: {e}')
            if not chunk:
                break
            chunks.append(chunk)
        data = b''.join(chunks)
    except Exception as e:
        read_error = e
    try:
        _close_fd(fd)
    except OSError as e:
        if read_error is None:
            raise IndeterminateError('authority_record_close_failed',
                                     f'{label}: {e}')
    if read_error is not None:
        raise read_error
    return data


def validate_content_addressed_framing(path, kind):
    """Generic content-addressed filename/checksum framing only.

    This is not authoritative schema acceptance; callers must use
    validate_content_addressed_file with schema-specific validation.
    """
    if kind not in CONTENT_ADDRESSED_PATTERNS:
        raise ValidationError('authority_kind_unknown', kind)
    base = os.path.basename(path)
    m = CONTENT_ADDRESSED_PATTERNS[kind].fullmatch(base)
    if not m:
        raise AuthorityCorruption('authority_record_name_invalid', base)
    data = _read_regular_bytes(path, label=base)
    actual = hashlib.sha256(data).hexdigest()
    if actual != m.group(1):
        raise AuthorityCorruption('authority_record_filename_digest_mismatch', base)
    repeated = ()
    if kind == 'partial-inventory':
        repeated = ('entry', 'missing_expected', 'observation_failure')
    try:
        fields = parse_checksummed_fields(data, repeated_keys=repeated)
    except ValidationError as e:
        raise AuthorityCorruption('authority_record_malformed', str(e))
    return {'kind': kind, 'path': path, 'bytes': data,
            'sha256': actual, 'fields': fields}


def _authorization_binding_bytes(*, approval_bytes, expected_root):
    if approval_bytes is not None:
        if not isinstance(approval_bytes, (bytes, bytearray)):
            raise ValidationError('approval_bytes_invalid')
        return bytes(approval_bytes)
    if expected_root is not None:
        root = canonical_root_string(expected_root, must_exist=True)
        return _read_regular_bytes(os.path.join(root, 'RELEASE_APPROVED'),
                                   label='RELEASE_APPROVED')
    raise ValidationError('authorization_approval_binding_required')


def _validate_content_addressed_schema(framing, *, approval_bytes=None,
                                       expected_root=None, validator=None):
    kind = framing['kind']
    data = framing['bytes']
    if kind == 'authorization':
        approval_data = _authorization_binding_bytes(
            approval_bytes=approval_bytes, expected_root=expected_root)
        try:
            parsed = parse_authorization_bytes(
                data, approval_bytes=approval_data, expected_root=expected_root)
        except ValidationError as e:
            raise AuthorityCorruption('authority_record_schema_invalid', str(e))
        return parsed
    if validator is None:
        raise ValidationError(
            'authority_validator_required',
            f'{kind} authoritative acceptance requires an explicit schema validator')
    try:
        parsed = validator(data)
    except ValidationError as e:
        raise AuthorityCorruption('authority_record_schema_invalid', str(e))
    if not parsed:
        raise AuthorityCorruption('authority_record_schema_invalid', kind)
    return parsed


def validate_content_addressed_file(path, kind, *, approval_bytes=None,
                                    expected_root=None, validator=None):
    framing = validate_content_addressed_framing(path, kind)
    parsed = _validate_content_addressed_schema(
        framing, approval_bytes=approval_bytes,
        expected_root=expected_root, validator=validator)
    return {**framing, 'parsed': parsed}


def validate_fixed_authority_file(path, kind):
    names = {'preregistration': 'preregistration.txt',
             'approval': 'RELEASE_APPROVED'}
    if kind not in names or os.path.basename(path) != names[kind]:
        raise AuthorityCorruption('authority_record_name_invalid', os.path.basename(path))
    data = _read_regular_bytes(path, label=os.path.basename(path))
    try:
        if kind == 'preregistration':
            parsed = parse_preregistration_bytes(data)
        else:
            parsed = parse_approval_bytes(data)
    except ValidationError as e:
        raise AuthorityCorruption('authority_record_malformed', str(e))
    parsed['bytes'] = data
    parsed['sha256'] = hashlib.sha256(data).hexdigest()
    return parsed


def parse_fingerprint_file(path):
    data = _read_regular_bytes(path, label=os.path.basename(path))
    try:
        d = parse_fingerprint_bytes(data)
    except ValidationError as e:
        raise AuthorityCorruption('candidate_fingerprint_malformed', str(e))
    d['bytes'] = data
    d['sha256'] = hashlib.sha256(data).hexdigest()
    return d


def parse_source_bundle_file(path):
    data = _read_regular_bytes(path, label=os.path.basename(path))
    try:
        d = parse_source_bundle(data)
    except ValidationError as e:
        raise AuthorityCorruption('candidate_bundle_malformed', str(e))
    d['bytes'] = data
    return d


def validate_candidate_evidence(root):
    root = canonical_root_string(root, must_exist=True)
    bundle_path = _resolve_campaign_relative_path(
        root, 'candidate/source-bundle.txt', label='candidate/source-bundle.txt')
    fp_path = _resolve_campaign_relative_path(
        root, 'candidate/fingerprint.txt', label='candidate/fingerprint.txt')
    bundle = parse_source_bundle_file(bundle_path)
    fp = parse_fingerprint_file(fp_path)
    if fp['source_bundle_sha256'] != bundle['sha256']:
        raise AuthorityCorruption('candidate_bundle_digest_mismatch')
    return {'root': root, 'source_bundle': bundle, 'fingerprint': fp,
            'source_bundle_sha256': bundle['sha256'],
            'fingerprint_sha256': fp['sha256']}


def _load_persisted_preregistration(root):
    return validate_fixed_authority_file(
        os.path.join(root, 'preregistration.txt'), 'preregistration')


def _load_persisted_approval(root, preregistration_bytes):
    data = _read_regular_bytes(os.path.join(root, 'RELEASE_APPROVED'),
                               label='RELEASE_APPROVED')
    try:
        parsed = parse_approval_bytes(
            data, preregistration_bytes=preregistration_bytes,
            expected_root=root)
    except ValidationError as e:
        raise AuthorityCorruption('approval_malformed', str(e))
    parsed['bytes'] = data
    parsed['sha256'] = hashlib.sha256(data).hexdigest()
    return parsed


def _validate_prereg_candidate_bindings(prereg, candidate):
    fp = candidate['fingerprint']
    if prereg['candidate_fingerprint_sha256'] != candidate['fingerprint_sha256']:
        raise ValidationError('preregistration_fingerprint_mismatch')
    if prereg['source_bundle_sha256'] != candidate['source_bundle_sha256']:
        raise ValidationError('preregistration_bundle_mismatch')
    if prereg['design_sha256'] != fp['design_sha256']:
        raise ValidationError('preregistration_design_mismatch')
    if prereg['plan_sha256'] != fp['plan_sha256']:
        raise ValidationError('preregistration_plan_mismatch')


def _validate_approval_candidate_bindings(approval, candidate):
    fp = candidate['fingerprint']
    if approval['candidate_fingerprint_sha256'] != candidate['fingerprint_sha256']:
        raise ValidationError('approval_candidate_mismatch')
    if approval['source_bundle_sha256'] != candidate['source_bundle_sha256']:
        raise ValidationError('approval_bundle_mismatch')
    for key in ('design_sha256', 'plan_sha256',
                'exe_ord_sha256', 'exe_sym_sha256'):
        if approval[key] != fp[key]:
            raise ValidationError(f'approval_{key}_mismatch')


def _check_supplied_bytes_match(label, supplied, persisted):
    if supplied is None:
        return
    if not isinstance(supplied, (bytes, bytearray)):
        raise ValidationError(f'{label}_bytes_invalid')
    if bytes(supplied) != persisted:
        raise ValidationError(f'{label}_bytes_mismatch_persisted')


def validate_publication_prerequisites(kind, root, *,
                                       preregistration_bytes=None,
                                       approval_bytes=None,
                                       authorization_bytes=None,
                                       required_evidence_digests=None):
    """Validate acyclic schema-specific publication prerequisites."""
    if kind == 'verify':
        # Group D owns trusted bootstrap/operational-source validation. Fresh
        # verify cannot be authorized by a caller-supplied boolean.
        raise ValidationError(
            'verify_bootstrap_validation_deferred',
            'fresh verify bootstrap validation is Group D-owned; '
            'no caller-supplied source-validation flag establishes authority')
    root = canonical_root_string(root, must_exist=True)
    if kind == 'preregistration':
        candidate = validate_candidate_evidence(root)
        if preregistration_bytes is not None:
            prereg = parse_preregistration_bytes(preregistration_bytes)
            _validate_prereg_candidate_bindings(prereg, candidate)
        return {'kind': kind, 'ok': True, 'requires_candidate': True,
                'requires_preregistration': False, 'requires_approval': False}
    if kind == 'approval':
        prereg_record = _load_persisted_preregistration(root)
        persisted_prereg = prereg_record['bytes']
        _check_supplied_bytes_match('preregistration', preregistration_bytes,
                                    persisted_prereg)
        candidate = validate_candidate_evidence(root)
        prereg = parse_preregistration_bytes(persisted_prereg)
        _validate_prereg_candidate_bindings(prereg, candidate)
        if approval_bytes is not None:
            approval = parse_approval_bytes(
                approval_bytes, preregistration_bytes=persisted_prereg,
                expected_root=root)
            _validate_approval_candidate_bindings(approval, candidate)
        return {'kind': kind, 'ok': True, 'requires_candidate': True,
                'requires_preregistration': True, 'requires_approval': False}
    if kind == 'authorization':
        prereg_record = _load_persisted_preregistration(root)
        persisted_prereg = prereg_record['bytes']
        _check_supplied_bytes_match('preregistration', preregistration_bytes,
                                    persisted_prereg)
        candidate = validate_candidate_evidence(root)
        prereg = parse_preregistration_bytes(persisted_prereg)
        _validate_prereg_candidate_bindings(prereg, candidate)
        approval = _load_persisted_approval(root, persisted_prereg)
        _check_supplied_bytes_match('approval', approval_bytes,
                                    approval['bytes'])
        _validate_approval_candidate_bindings(approval, candidate)
        evidence = []
        for path, expected_sha in (required_evidence_digests or []):
            full = _resolve_campaign_relative_path(root, path, label=path)
            data = _read_regular_bytes(full, label=path)
            require_hex64(expected_sha, 'required evidence digest')
            if hashlib.sha256(data).hexdigest() != expected_sha:
                raise AuthorityCorruption('campaign_evidence_digest_mismatch', path)
            evidence.append(path)
        if authorization_bytes is not None:
            parse_authorization_bytes(authorization_bytes,
                                      approval_bytes=approval['bytes'],
                                      expected_root=root)
        return {'kind': kind, 'ok': True, 'requires_candidate': True,
                'requires_preregistration': True, 'requires_approval': True,
                'evidence': evidence}
    raise ValidationError('publication_kind_unknown', kind)


def scan_content_addressed_namespace(path, kind, *, approval_bytes=None,
                                     expected_root=None, validator=None):
    if kind not in CONTENT_ADDRESSED_PATTERNS:
        raise ValidationError('authority_kind_unknown', kind)
    if kind != 'authorization' and validator is None:
        raise ValidationError(
            'authority_validator_required',
            f'{kind} authoritative acceptance requires an explicit schema validator')
    lst = _lstat_optional(path, label=f'{kind} namespace')
    if lst is None:
        return {'path': path, 'kind': kind, 'files': {}}
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise AuthorityCorruption('authority_namespace_unsupported', path)
    try:
        names = sorted(os.listdir(path))
    except OSError as e:
        raise IndeterminateError('authority_namespace_unreadable', str(e))
    files = {}
    for name in names:
        if not CONTENT_ADDRESSED_PATTERNS[kind].fullmatch(name):
            raise AuthorityCorruption('authority_namespace_unexpected_file', name)
        files[name] = validate_content_addressed_file(
            os.path.join(path, name), kind, approval_bytes=approval_bytes,
            expected_root=expected_root, validator=validator)
    return {'path': path, 'kind': kind, 'files': files}


# ---------------------------------------------------------------------------
# Task 2: lock ownership and directory-entry durability primitives
# ---------------------------------------------------------------------------

def established_campaign_entry_exists(root):
    try:
        lst = os.lstat(root)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        return True
    try:
        entries = os.listdir(root)
    except OSError:
        return True
    markers = {'preregistration.txt', 'RELEASE_APPROVED', 'candidate',
               'decisions', 'authorizations', 'qualification', 'inventories'}
    return any(name in markers or name.startswith('capture-') for name in entries)


class CampaignWriterLock:
    def __init__(self, root, fd, mode):
        self.root = root
        self.fd = fd
        self.mode = mode
        self.released = False

    def identity(self):
        try:
            st = os.fstat(self.fd)
        except OSError as e:
            raise LockRefusal('lock_fstat_failed', str(e))
        return {'dev': st.st_dev, 'ino': st.st_ino,
                'nlink': st.st_nlink, 'uid': st.st_uid}

    def release(self):
        if self.released:
            return
        self.released = True
        fd = self.fd
        self.fd = -1
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as e:
            try:
                _close_fd(fd)
            except Exception:
                pass
            raise LockRefusal('lock_release_failed', str(e))
        try:
            _close_fd(fd)
        except OSError as e:
            raise LockRefusal('lock_close_failed', str(e))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.release()
        except Exception:
            if exc_type is None:
                raise
        return False


def _validate_lock_file(root, path, *, create):
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        if not create:
            if established_campaign_entry_exists(root):
                raise LockRefusal('lock_missing_established_campaign', path)
            raise LockRefusal('lock_missing', path)
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        except OSError as e:
            raise LockRefusal('lock_create_failed', str(e))
        try:
            _fsync_fd(fd)
        except OSError as e:
            try:
                _close_fd(fd)
            except Exception:
                pass
            raise LockRefusal('lock_sync_failed', str(e))
        try:
            _close_fd(fd)
        except OSError as e:
            raise LockRefusal('lock_close_failed', str(e))
        try:
            _fsync_dir(root)
        except OSError as e:
            raise LockRefusal('lock_parent_sync_failed', str(e), details={'created': True})
        try:
            lst = os.lstat(path)
        except OSError as e:
            raise LockRefusal('lock_lstat_failed', str(e))
    except OSError as e:
        raise LockRefusal('lock_lstat_failed', str(e))
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise LockRefusal('lock_unsupported_object', path)
    if lst.st_uid != os.geteuid():
        raise LockRefusal('lock_wrong_owner', path)
    if lst.st_nlink != 1:
        raise LockRefusal('lock_multilink', path)
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    except OSError as e:
        raise LockRefusal('lock_open_failed', str(e))
    try:
        fst = os.fstat(fd)
    except OSError as e:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise LockRefusal('lock_fstat_failed', str(e))
    if (not stat.S_ISREG(fst.st_mode) or fst.st_dev != lst.st_dev or
            fst.st_ino != lst.st_ino or fst.st_uid != os.geteuid() or
            fst.st_nlink != 1):
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise LockRefusal('lock_identity_mismatch', path)
    return fd


def _acquire_lock_fd(fd, mode):
    flags = fcntl.LOCK_EX if mode == 'exclusive' else fcntl.LOCK_SH
    try:
        fcntl.flock(fd, flags | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise LockRefusal('lock_busy', 'lock contention')
    except OSError as e:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise LockRefusal('lock_acquire_failed', str(e))


def initialize_campaign_root(root):
    if not isinstance(root, str):
        raise LockRefusal('campaign_root_not_canonical',
                          f'invalid campaign root type: {type(root).__name__}')
    if not os.path.isabs(root) or os.path.normpath(root) != root:
        raise LockRefusal('campaign_root_not_canonical', repr(root))
    try:
        lst = os.lstat(root)
    except FileNotFoundError:
        parent = os.path.dirname(root)
        try:
            os.mkdir(root)
            _fsync_dir(parent)
        except OSError as e:
            raise LockRefusal('campaign_root_create_failed', str(e))
    except OSError as e:
        raise LockRefusal('campaign_root_inspection_failed', str(e))
    else:
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
            raise LockRefusal('campaign_root_unsupported', root)
        if os.path.realpath(root) != root:
            raise LockRefusal('campaign_root_symlink_component', root)
        try:
            entries = os.listdir(root)
        except OSError as e:
            raise LockRefusal('campaign_root_enumeration_failed', str(e))
        if entries:
            raise LockRefusal('campaign_root_not_empty', root)
    lock_path = os.path.join(root, 'writer.lock')
    fd = _validate_lock_file(root, lock_path, create=True)
    _acquire_lock_fd(fd, 'exclusive')
    return CampaignWriterLock(root, fd, 'exclusive')


def acquire_campaign_lock(root, mode='exclusive'):
    root = canonical_root_string(root, must_exist=True)
    if not isinstance(mode, str):
        raise ValidationError('lock_mode_invalid',
                              f'invalid lock mode type: {type(mode).__name__}')
    if mode not in ('exclusive', 'shared'):
        raise ValidationError('lock_mode_invalid', f'invalid lock mode: {mode!r}')
    lock_path = os.path.join(root, 'writer.lock')
    fd = _validate_lock_file(root, lock_path, create=False)
    _acquire_lock_fd(fd, mode)
    return CampaignWriterLock(root, fd, mode)


def _machine_id_digest():
    try:
        with open('/etc/machine-id', 'r', encoding='utf-8') as f:
            machine_id = f.read().strip()
    except OSError as e:
        raise IndeterminateError('host_identity_unavailable', str(e))
    if not machine_id:
        raise IndeterminateError('host_identity_unavailable', 'empty machine-id')
    return hashlib.sha256(machine_id.encode('utf-8')).hexdigest()


def _measurement_lock_path_for(uid, host_id):
    if not isinstance(uid, int) or isinstance(uid, bool):
        raise ValidationError(
            'measurement_lock_uid_invalid',
            f'invalid uid type: {type(uid).__name__}')
    if uid < 0:
        raise ValidationError('measurement_lock_uid_invalid',
                              'uid must be nonnegative')
    if not isinstance(host_id, str):
        raise ValidationError(
            'host_identity_invalid',
            f'invalid host identity type: {type(host_id).__name__}')
    if not re.fullmatch(r'[A-Za-z0-9._-]+', host_id):
        raise ValidationError('host_identity_invalid', repr(host_id))
    return f'/tmp/seqvex-gb-scaling-pilot-measure-{uid}-{host_id}.lock'


def canonical_measurement_lock_path():
    """Operational canonical measurement-lock path; no caller overrides."""
    return _measurement_lock_path_for(os.geteuid(), _machine_id_digest())


class MeasurementLock:
    def __init__(self, path, fd):
        self.path = path
        self.fd = fd
        self.released = False

    def release(self):
        if self.released:
            return
        self.released = True
        fd = self.fd
        self.fd = -1
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as e:
            try:
                _close_fd(fd)
            except Exception:
                pass
            raise LockRefusal('measurement_lock_release_failed', str(e))
        try:
            _close_fd(fd)
        except OSError as e:
            raise LockRefusal('measurement_lock_close_failed', str(e))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.release()
        except Exception:
            if exc_type is None:
                raise
        return False


def _acquire_measurement_lock_path(path):
    if not isinstance(path, str) or not os.path.isabs(path) or os.path.normpath(path) != path:
        raise LockRefusal('measurement_lock_path_invalid', path)
    parent = os.path.dirname(path)
    try:
        canonical_root_string(parent, must_exist=True)
    except ValidationError as e:
        raise LockRefusal('measurement_lock_parent_invalid', str(e))
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        except OSError as e:
            raise LockRefusal('measurement_lock_create_failed', str(e))
        try:
            _fsync_fd(fd)
        except OSError as e:
            try:
                _close_fd(fd)
            except Exception:
                pass
            raise LockRefusal('measurement_lock_sync_failed', str(e))
        try:
            _close_fd(fd)
        except OSError as e:
            raise LockRefusal('measurement_lock_close_failed', str(e))
        try:
            _fsync_dir(parent)
        except OSError as e:
            raise LockRefusal('measurement_lock_parent_sync_failed', str(e),
                              details={'created': True})
        try:
            lst = os.lstat(path)
        except OSError as e:
            raise LockRefusal('measurement_lock_lstat_failed', str(e))
    except OSError as e:
        raise LockRefusal('measurement_lock_lstat_failed', str(e))
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise LockRefusal('measurement_lock_unsupported_object', path)
    if lst.st_uid != os.geteuid():
        raise LockRefusal('measurement_lock_wrong_owner', path)
    if lst.st_nlink != 1:
        raise LockRefusal('measurement_lock_multilink', path)
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    except OSError as e:
        raise LockRefusal('measurement_lock_open_failed', str(e))
    try:
        fst = os.fstat(fd)
    except OSError as e:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise LockRefusal('measurement_lock_fstat_failed', str(e))
    if (not stat.S_ISREG(fst.st_mode) or fst.st_dev != lst.st_dev or
            fst.st_ino != lst.st_ino or fst.st_uid != os.geteuid() or
            fst.st_nlink != 1):
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise LockRefusal('measurement_lock_identity_mismatch', path)
    _acquire_lock_fd(fd, 'exclusive')
    return MeasurementLock(path, fd)


def acquire_operational_measurement_lock():
    return _acquire_measurement_lock_path(canonical_measurement_lock_path())


def _acquire_synthetic_measurement_lock(path):
    """Internal synthetic-path lock acquisition for isolated tests only."""
    return _acquire_measurement_lock_path(path)


def _acquire_ordered_locks_with(root, measurement_acquire):
    campaign = acquire_campaign_lock(root, 'exclusive')
    try:
        measurement = measurement_acquire()
    except Exception:
        campaign.release()
        raise
    return campaign, measurement


def acquire_ordered_locks(root):
    """Operational campaign-exclusive then canonical host measurement lock."""
    return _acquire_ordered_locks_with(root, acquire_operational_measurement_lock)


def _acquire_ordered_synthetic_locks(root, synthetic_measurement_lock_path):
    """Internal ordered lock acquisition with a synthetic measurement path."""
    return _acquire_ordered_locks_with(
        root, lambda: _acquire_synthetic_measurement_lock(
            synthetic_measurement_lock_path))


# ---------------------------------------------------------------------------
# Task 3: durable file/directory publication and attempt reservation
# ---------------------------------------------------------------------------

def _visible_state(path):
    """Return True/False for proven visible/absent, or None if indeterminate."""
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return None


def _open_exclusive(path):
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)


def _write_once(fd, chunk):
    return os.write(fd, chunk)


def _write_all(fd, data):
    view = memoryview(data)
    written = 0
    while written < len(view):
        try:
            n = _write_once(fd, view[written:])
        except InterruptedError:
            continue
        if not isinstance(n, int) or n <= 0:
            raise OSError('short or zero write')
        written += n
    return written


def _fsync_fd(fd):
    os.fsync(fd)


def _read_published_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def create_directory_exclusive(parent, name):
    if not isinstance(name, str):
        raise ValidationError(
            'directory_name_invalid',
            f'invalid directory name type: {type(name).__name__}')
    if not name or '/' in name or name in ('.', '..'):
        raise ValidationError('directory_name_invalid', repr(name))
    parent = canonical_root_string(parent, must_exist=True)
    path = os.path.join(parent, name)
    if _lstat_optional(path, label=name) is not None:
        raise PublicationError('directory_exists', path)
    try:
        os.mkdir(path, 0o755)
    except OSError as e:
        raise PublicationError('directory_create_failed', str(e))
    try:
        _fsync_dir(parent)
    except OSError as e:
        raise PublicationError('directory_parent_sync_failed', str(e),
                               details={'path': path, 'created': True})
    return path


def publish_new_file(path, data, *, sync_parent=True):
    if not isinstance(data, (bytes, bytearray)):
        raise ValidationError('file_data_type', path)
    data = bytes(data)
    parent = os.path.dirname(path)
    try:
        parent_lst = os.lstat(parent)
    except OSError as e:
        raise PublicationError('file_parent_inspection_failed', str(e),
                               details={'path': path, 'parent': parent})
    if stat.S_ISLNK(parent_lst.st_mode) or not stat.S_ISDIR(parent_lst.st_mode):
        raise PublicationError('file_parent_invalid', parent)
    try:
        fd = _open_exclusive(path)
    except FileExistsError:
        raise PublicationError('file_exists_no_overwrite', path)
    except OSError as e:
        raise PublicationError('file_open_failed', str(e), details={'path': path})
    try:
        _write_all(fd, data)
        _fsync_fd(fd)
    except OSError as e:
        try:
            _close_fd(fd)
        except OSError:
            pass
        raise PublicationError('file_write_or_fsync_failed', str(e),
                               details={'path': path,
                                        'visible': _visible_state(path)})
    try:
        _close_fd(fd)
    except OSError as e:
        # No second close: Linux close may have released/reused the descriptor.
        raise PublicationError('file_close_failed', str(e),
                               details={'path': path,
                                        'visible': _visible_state(path)})
    if sync_parent:
        try:
            _fsync_dir(parent)
        except OSError as e:
            raise PublicationError('file_parent_sync_failed', str(e),
                                   details={'path': path,
                                            'visible': _visible_state(path)})
    try:
        back = _read_published_bytes(path)
    except OSError as e:
        raise PublicationError('file_readback_failed', str(e),
                               details={'path': path,
                                        'visible': _visible_state(path)})
    if back != data:
        raise PublicationError('file_readback_mismatch', path,
                               details={'path': path,
                                        'visible': _visible_state(path)})
    return {'path': path, 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
            'visible': True, 'readback_verified': True}


def publish_immutable_authority_file(path, data):
    return publish_new_file(path, data, sync_parent=True)


class AttemptReservation:
    def __init__(self, root, seq_id, attempt_id, attempt_dir,
                 identity_sha256, created_utc):
        self.root = root
        self.seq_id = seq_id
        self.attempt_id = attempt_id
        self.attempt_dir = attempt_dir
        self.identity_sha256 = identity_sha256
        self.created_utc = created_utc
        self.launch_eligible = True


class ReservationPersistenceError(PublicationError):
    def __init__(self, code, message='', *, reservation_path=None,
                 identity_published=False, **kw):
        kw.setdefault('kind', 'operational')
        details = kw.pop('details', {})
        details.update({'reservation_path': reservation_path,
                        'launch_eligible': False,
                        'identity_published': identity_published})
        super().__init__(code, message, details=details, **kw)
        self.reservation_path = reservation_path
        self.identity_published = identity_published
        self.launch_eligible = False


def reserve_attempt(root, seq_id, attempt_id, identity_fields):
    """Create exclusive reservation and durable identity; no child launch."""
    root = canonical_root_string(root, must_exist=True)
    require_seq_id(seq_id)
    parse_attempt_id(attempt_id)
    if identity_fields.get('seq_id') != seq_id or identity_fields.get('attempt_id') != attempt_id:
        raise ValidationError('attempt_identity_scope_mismatch')
    if identity_fields.get('campaign_root') != root:
        raise ValidationError('attempt_identity_root_mismatch')
    identity_bytes = build_attempt_identity_bytes(**identity_fields)
    identity_sha = hashlib.sha256(identity_bytes).hexdigest()
    capture_dir = os.path.join(root, f'capture-{seq_id}')
    lst = _lstat_optional(capture_dir, label=f'capture-{seq_id}')
    if lst is not None:
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
            raise AuthorityCorruption('capture_namespace_unsupported', capture_dir)
    else:
        try:
            create_directory_exclusive(root, f'capture-{seq_id}')
        except PublicationError as e:
            raise ReservationPersistenceError(
                e.code, e.message, reservation_path=capture_dir,
                identity_published=False, details=e.details)
    attempt_dir = os.path.join(capture_dir, attempt_id)
    lst = _lstat_optional(attempt_dir, label=attempt_id)
    if lst is not None:
        raise ValidationError('attempt_reservation_exists', attempt_dir)
    try:
        create_directory_exclusive(capture_dir, attempt_id)
    except PublicationError as e:
        raise ReservationPersistenceError(
            e.code, e.message, reservation_path=attempt_dir,
            identity_published=False, details=e.details)
    identity_path = os.path.join(attempt_dir, 'attempt-identity.txt')
    try:
        publish_new_file(identity_path, identity_bytes, sync_parent=False)
    except PublicationError as e:
        visible = _visible_state(identity_path)
        raise ReservationPersistenceError(
            e.code, e.message, reservation_path=attempt_dir,
            identity_published=visible, details=e.details)
    # Pre-launch durability: every new directory entry is synchronized
    # through its containing directory, and identity content is already
    # fsynced and read back. Any failure leaves launch ineligible.
    for path in (attempt_dir, capture_dir, root):
        try:
            _fsync_dir(path)
        except OSError as e:
            raise ReservationPersistenceError(
                'reservation_directory_sync_failed', str(e),
                reservation_path=attempt_dir, identity_published=True,
                details={'failed_dir': path})
    return AttemptReservation(root, seq_id, attempt_id, attempt_dir,
                              identity_sha, identity_fields['created_utc'])


def write_attempt_artifact(attempt_dir, relpath, data):
    validate_relative_path(relpath)
    attempt_lst = _lstat_optional(attempt_dir, label='attempt directory')
    if attempt_lst is None or stat.S_ISLNK(attempt_lst.st_mode) or \
            not stat.S_ISDIR(attempt_lst.st_mode):
        raise PublicationError('attempt_dir_invalid', attempt_dir)
    path = os.path.join(attempt_dir, relpath)
    parent = os.path.dirname(path)
    parent_lst = _lstat_optional(parent, label='artifact parent')
    if parent_lst is None or stat.S_ISLNK(parent_lst.st_mode) or \
            not stat.S_ISDIR(parent_lst.st_mode):
        raise PublicationError('artifact_parent_invalid', parent)
    return publish_new_file(path, data, sync_parent=True)


# ---------------------------------------------------------------------------
# Task 3: manifest schema, manifest-last publication, re-establishment
# ---------------------------------------------------------------------------

MANIFEST_FIELDS = [
    'schema', 'campaign_id', 'seq_id', 'cell_b64', 'cell_sha256',
    'attempt_id', 'attempt_identity_sha256', 'preregistration_sha256',
    'approval_sha256', 'fingerprint_sha256', 'source_bundle_sha256',
    'capture_kind', 'exit_status', 'validation_status', 'outcome_class',
    'outcome_reason', 'started_utc', 'ended_utc', 'artifact_count',
]


def required_artifacts_for_kind(capture_kind):
    if not isinstance(capture_kind, str):
        raise ValidationError(
            'capture_kind_unknown',
            f'invalid capture kind type: {type(capture_kind).__name__}')
    if capture_kind not in CAPTURE_REQUIRED_ARTIFACTS:
        raise ValidationError('capture_kind_unknown', capture_kind)
    return set(CAPTURE_REQUIRED_ARTIFACTS[capture_kind])


def encode_artifact_line(relpath, size, sha256):
    validate_relative_path(relpath)
    size_text = _format_canonical_uint(size, 'artifact_size_invalid')
    require_hex64(sha256, 'artifact digest')
    return f'{encode_relpath(relpath)}:file:{size_text}:{sha256}'


def decode_artifact_line(value):
    parts = value.split(':')
    if len(parts) != 4 or parts[1] != 'file':
        raise ValidationError('artifact_line_format', value)
    rel = decode_relpath(parts[0])
    size_s, sha = parts[2], parts[3]
    size = _parse_canonical_decimal(size_s, 'artifact_size_invalid')
    require_hex64(sha, 'artifact digest')
    return rel, size, sha


def build_attempt_manifest_bytes(fields, artifacts):
    required_fields = [
        'campaign_id', 'seq_id', 'cell_b64', 'cell_sha256', 'attempt_id',
        'attempt_identity_sha256', 'preregistration_sha256', 'approval_sha256',
        'fingerprint_sha256', 'source_bundle_sha256', 'capture_kind',
        'exit_status', 'validation_status', 'outcome_class', 'outcome_reason',
        'started_utc', 'ended_utc',
    ]
    for key in required_fields:
        if key not in fields:
            raise ValidationError('manifest_missing_field', key)
    for key in ['campaign_id', 'cell_sha256', 'attempt_identity_sha256',
                'preregistration_sha256', 'approval_sha256',
                'fingerprint_sha256', 'source_bundle_sha256']:
        require_hex64(fields[key], key)
    require_seq_id(fields['seq_id'])
    decode_b64(fields['cell_b64'])
    parse_attempt_id(fields['attempt_id'])
    required_artifacts_for_kind(fields['capture_kind'])
    raw_exit = fields['exit_status']
    if isinstance(raw_exit, int) and not isinstance(raw_exit, bool):
        exit_status = _format_canonical_uint(raw_exit, 'manifest_exit_status')
    elif isinstance(raw_exit, str):
        _parse_canonical_decimal(raw_exit, 'manifest_exit_status')
        exit_status = raw_exit
    else:
        raise ValidationError('manifest_exit_status')
    validation_status = fields['validation_status']
    outcome_class = fields['outcome_class']
    if validation_status not in VALIDATION_STATUSES:
        raise ValidationError('manifest_validation_status')
    if outcome_class not in OUTCOME_CLASSES:
        raise ValidationError('manifest_outcome_class')
    if validation_status == 'invalid' and outcome_class != 'invalid':
        raise ValidationError('manifest_outcome_inconsistent')
    if validation_status == 'pass' and outcome_class == 'invalid':
        raise ValidationError('manifest_outcome_inconsistent')
    _validate_utc_order(fields['started_utc'], fields['ended_utc'])
    _check_value(fields['outcome_reason'], 'outcome_reason')
    seen = set()
    normalized = []
    for rel, size, sha in artifacts:
        validate_relative_path(rel)
        if rel in seen:
            raise ValidationError('manifest_artifact_duplicate', rel)
        seen.add(rel)
        normalized.append((rel, size, sha))
    normalized.sort(key=lambda x: x[0].encode('utf-8'))
    lines = [
        ('schema', MANIFEST_SCHEMA),
        ('campaign_id', fields['campaign_id']),
        ('seq_id', fields['seq_id']),
        ('cell_b64', fields['cell_b64']),
        ('cell_sha256', fields['cell_sha256']),
        ('attempt_id', fields['attempt_id']),
        ('attempt_identity_sha256', fields['attempt_identity_sha256']),
        ('preregistration_sha256', fields['preregistration_sha256']),
        ('approval_sha256', fields['approval_sha256']),
        ('fingerprint_sha256', fields['fingerprint_sha256']),
        ('source_bundle_sha256', fields['source_bundle_sha256']),
        ('capture_kind', fields['capture_kind']),
        ('exit_status', exit_status),
        ('validation_status', validation_status),
        ('outcome_class', outcome_class),
        ('outcome_reason', fields['outcome_reason']),
        ('started_utc', fields['started_utc']),
        ('ended_utc', fields['ended_utc']),
        ('artifact_count', str(len(normalized))),
    ]
    for rel, size, sha in normalized:
        lines.append(('artifact', encode_artifact_line(rel, size, sha)))
    return serialize_checksummed_fields(lines, repeated_keys={'artifact'})


def parse_attempt_manifest_bytes(data):
    fields = parse_checksummed_fields(data, repeated_keys={'artifact'})
    keys = [k for k, _ in fields]
    if 'manifest_sha256' in keys:
        raise ValidationError('manifest_self_digest_forbidden')
    if keys[:len(MANIFEST_FIELDS)] != MANIFEST_FIELDS:
        raise ValidationError('manifest_field_order')
    if any(k != 'artifact' for k in keys[len(MANIFEST_FIELDS):]):
        raise ValidationError('manifest_unexpected_field')
    artifacts = []
    d = {}
    for key, value in fields:
        if key == 'artifact':
            artifacts.append(decode_artifact_line(value))
        elif key in d:
            raise ValidationError('manifest_duplicate_key', key)
        else:
            d[key] = value
    if d['schema'] != MANIFEST_SCHEMA:
        raise ValidationError('manifest_schema')
    for key in ['campaign_id', 'cell_sha256', 'attempt_identity_sha256',
                'preregistration_sha256', 'approval_sha256',
                'fingerprint_sha256', 'source_bundle_sha256']:
        require_hex64(d[key], key)
    require_seq_id(d['seq_id'])
    decode_b64(d['cell_b64'])
    parse_attempt_id(d['attempt_id'])
    required_artifacts_for_kind(d['capture_kind'])
    exit_status = _parse_canonical_decimal(d['exit_status'],
                                           'manifest_int_field')
    count = _parse_canonical_decimal(d['artifact_count'],
                                     'manifest_int_field')
    if exit_status < 0 or count != len(artifacts):
        raise ValidationError('manifest_count_or_exit')
    if d['validation_status'] not in VALIDATION_STATUSES:
        raise ValidationError('manifest_validation_status')
    if d['outcome_class'] not in OUTCOME_CLASSES:
        raise ValidationError('manifest_outcome_class')
    if (d['validation_status'] == 'invalid') != (d['outcome_class'] == 'invalid'):
        if d['validation_status'] == 'invalid' or d['outcome_class'] == 'invalid':
            raise ValidationError('manifest_outcome_inconsistent')
    _validate_utc_order(d['started_utc'], d['ended_utc'])
    seen = set()
    for rel, _, _ in artifacts:
        if rel in seen:
            raise ValidationError('manifest_artifact_duplicate', rel)
        seen.add(rel)
    raw_order = [x[0].encode('utf-8') for x in artifacts]
    if raw_order != sorted(raw_order):
        raise ValidationError('manifest_artifacts_unsorted')
    d['exit_status'] = exit_status
    d['artifacts'] = {rel: {'size': size, 'sha256': sha}
                      for rel, size, sha in artifacts}
    d['artifact_count'] = count
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


def _verify_observed_dir(path, expected_identity, *, label):
    lst = _lstat_optional(path, label=label)
    if lst is None:
        raise IndeterminateError('filesystem_object_disappeared',
                                 f'{label} disappeared during inspection')
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise IndeterminateError('filesystem_object_identity_changed',
                                 f'{label} changed during inspection')
    if expected_identity is not None and _stat_identity(lst) != expected_identity:
        raise IndeterminateError('filesystem_object_identity_changed',
                                 f'{label} identity changed during inspection')
    return lst


def _validate_attempt_dir_path(attempt_dir, *, require_root_exists=False,
                               root_missing_is_indeterminate=False,
                               expected_root_identity=None):
    if not isinstance(attempt_dir, str):
        raise ValidationError(
            'attempt_path_invalid',
            f'invalid attempt path type: {type(attempt_dir).__name__}')
    if not attempt_dir or not os.path.isabs(attempt_dir):
        raise ValidationError('attempt_path_invalid', repr(attempt_dir))
    if os.path.normpath(attempt_dir) != attempt_dir:
        raise ValidationError('attempt_path_not_canonical', attempt_dir)
    attempt_id = os.path.basename(attempt_dir)
    capture_dir = os.path.dirname(attempt_dir)
    capture_name = os.path.basename(capture_dir)
    root = os.path.dirname(capture_dir)
    if not capture_name.startswith('capture-') or \
            not validate_seq_id(capture_name[len('capture-'):]):
        raise ValidationError('attempt_path_seq_invalid', attempt_dir)
    seq_id = capture_name[len('capture-'):]
    if not isinstance(attempt_id, str) or \
            ATTEMPT_ID_RE.fullmatch(attempt_id) is None:
        raise ValidationError('attempt_path_id_invalid', attempt_dir)
    if expected_root_identity is not None:
        _verify_observed_dir(root, expected_root_identity, label='campaign root')
    try:
        canonical_root_string(root, must_exist=require_root_exists)
    except ValidationError as e:
        if expected_root_identity is not None and e.code in (
                'campaign_root_missing', 'campaign_root_symlink',
                'campaign_root_not_directory',
                'campaign_root_symlink_component'):
            raise IndeterminateError('filesystem_object_identity_changed',
                                     f'campaign root changed during inspection: {root}')
        if root_missing_is_indeterminate and e.code == 'campaign_root_missing':
            raise IndeterminateError('filesystem_object_disappeared',
                                     f'campaign root disappeared: {root}')
        raise
    return root, seq_id, attempt_id


def _inspect_attempt_dirs(attempt_dir, *, expected_capture=None,
                          expected_attempt=None):
    capture_dir = os.path.dirname(attempt_dir)
    cap_lst = _lstat_optional(capture_dir, label='capture namespace')
    if cap_lst is None:
        raise IndeterminateError('filesystem_object_disappeared',
                                 f'{capture_dir} disappeared during inspection')
    if stat.S_ISLNK(cap_lst.st_mode) or not stat.S_ISDIR(cap_lst.st_mode):
        if expected_capture is not None:
            raise IndeterminateError('filesystem_object_identity_changed',
                                     f'{capture_dir} changed during inspection')
        raise AuthorityCorruption('capture_namespace_unsupported', capture_dir)
    if expected_capture is not None and _stat_identity(cap_lst) != expected_capture:
        raise IndeterminateError('filesystem_object_identity_changed',
                                 f'{capture_dir} identity changed during inspection')
    att_lst = _lstat_optional(attempt_dir, label='attempt directory')
    if att_lst is None:
        raise IndeterminateError('filesystem_object_disappeared',
                                 f'{attempt_dir} disappeared during inspection')
    if stat.S_ISLNK(att_lst.st_mode) or not stat.S_ISDIR(att_lst.st_mode):
        if expected_attempt is not None:
            raise IndeterminateError('filesystem_object_identity_changed',
                                     f'{attempt_dir} changed during inspection')
        raise AuthorityCorruption('attempt_dir_invalid', attempt_dir)
    if expected_attempt is not None and _stat_identity(att_lst) != expected_attempt:
        raise IndeterminateError('filesystem_object_identity_changed',
                                 f'{attempt_dir} identity changed during inspection')
    return cap_lst, att_lst


def _validate_attempt_files_on_disk(attempt_dir, *, expect_manifest=True,
                                    manifest_observed=False,
                                    expected_root_identity=None,
                                    expected_capture_identity=None,
                                    expected_attempt_identity=None):
    root, seq_id, attempt_id = _validate_attempt_dir_path(
        attempt_dir, require_root_exists=True,
        root_missing_is_indeterminate=True,
        expected_root_identity=expected_root_identity)
    root_lst = _verify_observed_dir(
        root, expected_root_identity, label='campaign root')
    root_identity = _stat_identity(root_lst)
    cap_lst, att_lst = _inspect_attempt_dirs(
        attempt_dir, expected_capture=expected_capture_identity,
        expected_attempt=expected_attempt_identity)
    cap_identity = _stat_identity(cap_lst)
    att_identity = _stat_identity(att_lst)
    try:
        entries = sorted(os.listdir(attempt_dir))
    except OSError as e:
        raise IndeterminateError('attempt_enumeration_failed', str(e))
    manifest_name = 'attempt.manifest'
    if expect_manifest and manifest_name not in entries:
        if manifest_observed:
            raise IndeterminateError(
                'filesystem_object_disappeared',
                'attempt.manifest disappeared during inspection')
        raise ValidationError('manifest_missing')
    files = [e for e in entries if e != manifest_name]
    entry_identities = {}
    for name in entries:
        p = os.path.join(attempt_dir, name)
        lst = _lstat_optional(p, label=name)
        if lst is None:
            raise IndeterminateError('filesystem_object_disappeared',
                                     f'{name} disappeared during inspection')
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            raise AuthorityCorruption('attempt_unsupported_object', name)
        entry_identities[name] = _stat_identity(lst)
    manifest_path = os.path.join(attempt_dir, manifest_name)
    manifest_data = _read_regular_bytes(
        manifest_path, label=manifest_name, missing_is_indeterminate=True,
        expected_identity=entry_identities.get(manifest_name))
    try:
        manifest = parse_attempt_manifest_bytes(manifest_data)
    except ValidationError as e:
        raise AuthorityCorruption('manifest_malformed', str(e))
    required = required_artifacts_for_kind(manifest['capture_kind'])
    if set(files) != required:
        raise ValidationError('attempt_artifact_set_mismatch',
                              f'files={files} required={sorted(required)}')
    if set(manifest['artifacts']) != required:
        raise ValidationError('manifest_artifact_set_mismatch')
    for name in sorted(required):
        p = os.path.join(attempt_dir, name)
        data = _read_regular_bytes(
            p, label=name, missing_is_indeterminate=True,
            expected_identity=entry_identities.get(name))
        meta = manifest['artifacts'][name]
        if len(data) != meta['size'] or hashlib.sha256(data).hexdigest() != meta['sha256']:
            raise AuthorityCorruption('attempt_artifact_digest_mismatch', name)
    identity_data = _read_regular_bytes(
        os.path.join(attempt_dir, 'attempt-identity.txt'),
        label='attempt-identity.txt', missing_is_indeterminate=True,
        expected_identity=entry_identities.get('attempt-identity.txt'))
    identity_sha = hashlib.sha256(identity_data).hexdigest()
    if manifest['attempt_identity_sha256'] != identity_sha:
        raise AuthorityCorruption('manifest_identity_digest_mismatch')
    try:
        identity = parse_attempt_identity_bytes(identity_data)
    except ValidationError as e:
        raise AuthorityCorruption('attempt_identity_malformed', str(e))
    for key in ['campaign_id', 'seq_id', 'cell_b64', 'cell_sha256',
                'attempt_id', 'preregistration_sha256', 'approval_sha256',
                'fingerprint_sha256', 'source_bundle_sha256']:
        if manifest[key] != identity[key]:
            raise AuthorityCorruption('manifest_identity_binding_mismatch', key)
    if identity['campaign_root'] != root:
        raise AuthorityCorruption('attempt_identity_campaign_root_mismatch')
    if identity['seq_id'] != seq_id or manifest['seq_id'] != seq_id:
        raise AuthorityCorruption('attempt_directory_seq_mismatch')
    if identity['attempt_id'] != attempt_id or manifest['attempt_id'] != attempt_id:
        raise AuthorityCorruption('attempt_directory_id_mismatch')
    if os.path.basename(attempt_dir) != manifest['attempt_id']:
        raise AuthorityCorruption('attempt_directory_id_mismatch')
    parent_name = os.path.basename(os.path.dirname(attempt_dir))
    if parent_name != f"capture-{manifest['seq_id']}":
        raise AuthorityCorruption('attempt_directory_seq_mismatch')
    _verify_observed_dir(root, root_identity, label='campaign root')
    _verify_observed_dir(os.path.dirname(attempt_dir), cap_identity,
                         label='capture namespace')
    _verify_observed_dir(attempt_dir, att_identity, label='attempt directory')
    return manifest, identity


def publish_attempt_manifest(attempt_dir, *, capture_kind, manifest_fields):
    root, seq_id, attempt_id = _validate_attempt_dir_path(
        attempt_dir, require_root_exists=True)
    root_lst = _verify_observed_dir(root, None, label='campaign root')
    root_identity = _stat_identity(root_lst)
    cap_lst, att_lst = _inspect_attempt_dirs(attempt_dir)
    cap_identity = _stat_identity(cap_lst)
    att_identity = _stat_identity(att_lst)
    required = sorted(required_artifacts_for_kind(capture_kind))
    try:
        entries = sorted(os.listdir(attempt_dir))
    except OSError as e:
        raise IndeterminateError('attempt_enumeration_failed', str(e))
    if 'attempt.manifest' in entries:
        raise PublicationError('manifest_already_exists', attempt_dir)
    if entries != required:
        raise ValidationError('attempt_artifact_set_mismatch',
                              f'entries={entries} required={required}')
    if manifest_fields.get('capture_kind') != capture_kind:
        raise ValidationError('manifest_capture_kind_mismatch')
    if manifest_fields.get('seq_id') != seq_id:
        raise ValidationError('manifest_attempt_path_mismatch', 'seq_id')
    if manifest_fields.get('attempt_id') != attempt_id:
        raise ValidationError('manifest_attempt_path_mismatch', 'attempt_id')
    identity_path = os.path.join(attempt_dir, 'attempt-identity.txt')
    if 'attempt-identity.txt' not in entries:
        raise ValidationError('attempt_identity_missing')
    identity_data = _read_regular_bytes(
        identity_path, label='attempt-identity.txt',
        missing_is_indeterminate=True)
    try:
        identity = parse_attempt_identity_bytes(identity_data)
    except ValidationError as e:
        raise AuthorityCorruption('attempt_identity_malformed', str(e))
    if identity['campaign_root'] != root:
        raise AuthorityCorruption('attempt_identity_campaign_root_mismatch')
    if identity['seq_id'] != seq_id or identity['attempt_id'] != attempt_id:
        raise AuthorityCorruption('attempt_identity_path_mismatch')
    identity_sha = hashlib.sha256(identity_data).hexdigest()
    if manifest_fields.get('attempt_identity_sha256') != identity_sha:
        raise ValidationError('manifest_identity_digest_mismatch')
    for key in ['campaign_id', 'seq_id', 'cell_b64', 'cell_sha256',
                'attempt_id', 'preregistration_sha256', 'approval_sha256',
                'fingerprint_sha256', 'source_bundle_sha256']:
        if key in manifest_fields and manifest_fields[key] != identity[key]:
            raise ValidationError('manifest_identity_binding_mismatch', key)
    artifacts = []
    for rel in required:
        if rel == 'attempt-identity.txt':
            data = identity_data
        else:
            data = _read_regular_bytes(
                os.path.join(attempt_dir, rel), label=rel,
                missing_is_indeterminate=True)
        artifacts.append((rel, len(data), hashlib.sha256(data).hexdigest()))
    manifest_bytes = build_attempt_manifest_bytes(manifest_fields, artifacts)
    manifest_path = os.path.join(attempt_dir, 'attempt.manifest')
    try:
        rec = publish_new_file(manifest_path, manifest_bytes, sync_parent=True)
    except PublicationError as e:
        raise PublicationError(e.code, e.message,
                               details={**e.details, 'manifest_visible':
                                        _visible_state(manifest_path),
                                        'acknowledged': False})
    try:
        manifest, _ = _validate_attempt_files_on_disk(
            attempt_dir, manifest_observed=True,
            expected_root_identity=root_identity,
            expected_capture_identity=cap_identity,
            expected_attempt_identity=att_identity)
    except EvidenceError as e:
        raise PublicationError('persisted_manifest_revalidation_failed', str(e),
                               details={'manifest_path': manifest_path,
                                        'visible': _visible_state(manifest_path),
                                        'acknowledged': False,
                                        'cause_code': e.code})
    return {'manifest_path': manifest_path,
            'manifest_sha256': rec['sha256'],
            'structurally_complete': True,
            'validation_status': manifest['validation_status'],
            'outcome_class': manifest['outcome_class'],
            'acknowledged': True}


def reestablish_file_durability(path, *, expected_sha256=None):
    try:
        lst = os.lstat(path)
    except OSError as e:
        raise PublicationError('durability_file_inaccessible', str(e),
                               details={'path': path})
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
        raise PublicationError('durability_file_unsupported', path)
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    except OSError as e:
        raise PublicationError('durability_open_failed', str(e),
                               details={'path': path})
    try:
        fst = os.fstat(fd)
    except OSError as e:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise PublicationError('durability_fstat_failed', str(e),
                               details={'path': path})
    if fst.st_dev != lst.st_dev or fst.st_ino != lst.st_ino or not stat.S_ISREG(fst.st_mode):
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise PublicationError('durability_identity_mismatch', path)
    try:
        _fsync_fd(fd)
    except OSError as e:
        try:
            _close_fd(fd)
        except Exception:
            pass
        raise PublicationError('durability_fsync_failed', str(e),
                               details={'path': path})
    try:
        _close_fd(fd)
    except OSError as e:
        # No retry: the descriptor may already have been released.
        raise PublicationError('durability_close_failed', str(e),
                               details={'path': path})
    try:
        data = _read_published_bytes(path)
    except OSError as e:
        raise PublicationError('durability_readback_failed', str(e),
                               details={'path': path})
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise PublicationError('durability_readback_mismatch', path)
    return {'path': path, 'sha256': digest}


def reestablish_authority_durability(root, relative_paths, *,
                                     expected_sha256=None):
    root = canonical_root_string(root, must_exist=True)
    if isinstance(relative_paths, (str, bytes)):
        raise ValidationError('authority_paths_invalid')
    rels = []
    for relpath in relative_paths:
        validate_relative_path(relpath)
        if relpath not in rels:
            rels.append(relpath)
    if not rels:
        raise ValidationError('authority_paths_empty')
    expected = dict(expected_sha256 or {})
    for relpath in expected:
        if relpath not in rels:
            raise ValidationError('authority_expected_digest_unknown_path', relpath)
        require_hex64(expected[relpath], 'expected authority digest')
    prepared = []
    for relpath in rels:
        full = _resolve_campaign_relative_path(root, relpath, label=relpath)
        data = _read_regular_bytes(full, label=relpath)
        digest = hashlib.sha256(data).hexdigest()
        if relpath in expected and digest != expected[relpath]:
            raise PublicationError('authority_durability_expected_mismatch',
                                   relpath,
                                   details={'path': full, 'sha256': digest})
        prepared.append((relpath, full, digest))
    for relpath, full, digest in prepared:
        reestablish_file_durability(full, expected_sha256=digest)
    dirs = {root}
    for relpath, _full, _digest in prepared:
        parent_rel = os.path.dirname(relpath)
        if parent_rel in ('', '.'):
            continue
        current = root
        for part in parent_rel.split('/'):
            current = os.path.join(current, part)
            dirs.add(current)
    ordered_dirs = sorted(dirs, key=lambda p: (-p.count(os.sep), p))
    for directory in ordered_dirs:
        try:
            _fsync_dir(directory)
        except OSError as e:
            raise PublicationError('authority_directory_sync_failed', str(e),
                                   details={'directory': directory})
    for relpath, full, digest in prepared:
        try:
            data = _read_regular_bytes(full, label=relpath)
        except EvidenceError as e:
            raise PublicationError('authority_revalidation_failed', str(e),
                                   details={'path': full, 'cause_code': e.code})
        actual = hashlib.sha256(data).hexdigest()
        if actual != digest or (relpath in expected and actual != expected[relpath]):
            raise PublicationError('authority_revalidation_mismatch', relpath,
                                   details={'path': full, 'sha256': actual})
    return {'root': root, 'ok': True,
            'files': [relpath for relpath, _full, _digest in prepared],
            'directories': ordered_dirs}


def reestablish_attempt_durability(attempt_dir):
    _validate_attempt_dir_path(attempt_dir, require_root_exists=True)
    try:
        manifest, _identity = _validate_attempt_files_on_disk(attempt_dir)
    except (ValidationError, AuthorityCorruption) as e:
        raise PublicationError('attempt_not_structurally_complete', str(e),
                               details={'attempt_dir': attempt_dir})
    files = sorted(set(manifest['artifacts']) |
                   {'attempt.manifest', 'attempt-identity.txt'})
    try:
        for name in files:
            expected = None
            if name == 'attempt.manifest':
                expected = manifest['sha256']
            elif name in manifest['artifacts']:
                expected = manifest['artifacts'][name]['sha256']
            reestablish_file_durability(os.path.join(attempt_dir, name),
                                        expected_sha256=expected)
        capture_dir = os.path.dirname(attempt_dir)
        root = os.path.dirname(capture_dir)
        for path in (attempt_dir, capture_dir, root):
            try:
                _fsync_dir(path)
            except OSError as e:
                raise PublicationError('attempt_directory_sync_failed', str(e),
                                       details={'attempt_dir': attempt_dir,
                                                'failed_dir': path})
        # Re-read/revalidate all persisted bytes after synchronization.
        _validate_attempt_files_on_disk(attempt_dir)
    except PublicationError:
        raise
    except IndeterminateError:
        raise
    except (ValidationError, AuthorityCorruption, OSError) as e:
        raise PublicationError('attempt_durability_reestablishment_failed',
                               str(e), details={'attempt_dir': attempt_dir})
    return {'attempt_dir': attempt_dir, 'ok': True,
            'manifest_sha256': manifest['sha256']}


def classify_attempt_structural_state(attempt_dir, *, raw_result_valid=None):
    """Read-only structural state primitive; no Group B admission policy."""
    def indeterminate(exc):
        return {'state': 'indeterminate', 'reason': exc.code,
                'structurally_complete': False}

    try:
        root, seq_id, attempt_id = _validate_attempt_dir_path(
            attempt_dir, require_root_exists=False)
    except IndeterminateError as e:
        return indeterminate(e)
    capture_dir = os.path.dirname(attempt_dir)
    try:
        root_lst = _lstat_optional(root, label='campaign root')
    except IndeterminateError as e:
        return indeterminate(e)
    root_identity = None
    if root_lst is not None:
        if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
            return {'state': 'indeterminate',
                    'reason': 'filesystem_object_identity_changed',
                    'structurally_complete': False}
        root_identity = _stat_identity(root_lst)
    try:
        cap_lst = _lstat_optional(capture_dir, label='capture namespace')
    except IndeterminateError as e:
        return indeterminate(e)
    cap_identity = None
    if cap_lst is not None:
        if stat.S_ISLNK(cap_lst.st_mode) or not stat.S_ISDIR(cap_lst.st_mode):
            return {'state': 'unsupported_object',
                    'reason': 'capture_namespace_unsupported',
                    'structurally_complete': False}
        cap_identity = _stat_identity(cap_lst)
    try:
        lst = _lstat_optional(attempt_dir, label='attempt directory')
    except IndeterminateError as e:
        return indeterminate(e)
    if lst is None:
        try:
            if root_identity is not None:
                _verify_observed_dir(root, root_identity, label='campaign root')
            if cap_identity is not None:
                _verify_observed_dir(capture_dir, cap_identity,
                                     label='capture namespace')
        except IndeterminateError as e:
            return indeterminate(e)
        return {'state': 'absent', 'structurally_complete': False}
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        return {'state': 'unsupported_object', 'structurally_complete': False}
    attempt_identity = _stat_identity(lst)

    def check_chain():
        if root_identity is not None:
            _verify_observed_dir(root, root_identity, label='campaign root')
        if cap_identity is not None:
            _verify_observed_dir(capture_dir, cap_identity,
                                 label='capture namespace')
        _verify_observed_dir(attempt_dir, attempt_identity,
                             label='attempt directory')

    manifest_path = os.path.join(attempt_dir, 'attempt.manifest')
    identity_path = os.path.join(attempt_dir, 'attempt-identity.txt')
    try:
        manifest_lst = _lstat_optional(manifest_path, label='attempt.manifest')
    except IndeterminateError as e:
        return indeterminate(e)
    try:
        check_chain()
    except IndeterminateError as e:
        return indeterminate(e)
    if manifest_lst is not None:
        try:
            manifest, identity = _validate_attempt_files_on_disk(
                attempt_dir, manifest_observed=True,
                expected_root_identity=root_identity,
                expected_capture_identity=cap_identity,
                expected_attempt_identity=attempt_identity)
            check_chain()
        except IndeterminateError as e:
            return indeterminate(e)
        except AuthorityCorruption as e:
            try:
                check_chain()
            except IndeterminateError as ie:
                return indeterminate(ie)
            return {'state': 'structurally_invalid', 'reason': e.code,
                    'structurally_complete': False}
        except ValidationError as e:
            try:
                check_chain()
            except IndeterminateError as ie:
                return indeterminate(ie)
            return {'state': 'structurally_incomplete_or_invalid',
                    'reason': e.code, 'structurally_complete': False}
        return {'state': 'structurally_complete',
                'structurally_complete': True,
                'validation_status': manifest['validation_status'],
                'outcome_class': manifest['outcome_class'],
                'scientifically_valid': manifest['validation_status'] == 'pass',
                'durability_established_by_readonly': False,
                'acknowledgement_known': False,
                'manifest': manifest, 'identity': identity,
                'identity_sha256': manifest['attempt_identity_sha256'],
                'manifest_sha256': manifest['sha256']}
    try:
        identity_lst = _lstat_optional(identity_path,
                                       label='attempt-identity.txt')
    except IndeterminateError as e:
        return indeterminate(e)
    try:
        check_chain()
    except IndeterminateError as e:
        return indeterminate(e)
    if identity_lst is None:
        return {'state': 'reserved_identity_missing',
                'structurally_complete': False}
    if stat.S_ISLNK(identity_lst.st_mode) or \
            not stat.S_ISREG(identity_lst.st_mode):
        return {'state': 'corrupt_identity',
                'reason': 'identity_unsupported_object',
                'identity_valid': False,
                'structurally_complete': False}
    identity_expected = _stat_identity(identity_lst)
    try:
        identity_data = _read_regular_bytes(
            identity_path, label='attempt-identity.txt',
            missing_is_indeterminate=True,
            expected_identity=identity_expected)
    except IndeterminateError as e:
        return indeterminate(e)
    except AuthorityCorruption as e:
        return {'state': 'corrupt_identity', 'reason': e.code,
                'identity_valid': False,
                'structurally_complete': False}
    state = None
    identity_sha = hashlib.sha256(identity_data).hexdigest()
    try:
        identity = parse_attempt_identity_bytes(identity_data)
    except ValidationError as e:
        state = {'state': 'corrupt_identity', 'reason': e.code,
                 'identity_valid': False,
                 'structurally_complete': False}
    if state is None:
        details = {'identity': identity, 'identity_sha256': identity_sha}
        if identity['campaign_root'] != root:
            state = {'state': 'corrupt_identity',
                     'reason': 'identity_campaign_root_mismatch',
                     'identity_valid': False,
                     'structurally_complete': False}
        elif identity['seq_id'] != seq_id:
            state = {'state': 'corrupt_identity',
                     'reason': 'identity_seq_mismatch',
                     'identity_valid': False,
                     'structurally_complete': False}
        elif identity['attempt_id'] != attempt_id:
            state = {'state': 'corrupt_identity',
                     'reason': 'identity_attempt_id_mismatch',
                     'identity_valid': False,
                     'structurally_complete': False}
        elif raw_result_valid is True:
            state = {'state': 'incomplete_publication_with_valid_result',
                     'structurally_complete': False,
                     'identity_valid': True,
                     'scientifically_valid_visible': True, **details}
        else:
            state = {'state': 'identity_present_manifest_missing',
                     'structurally_complete': False,
                     'identity_valid': True, **details}
    try:
        check_chain()
    except IndeterminateError as e:
        return indeterminate(e)
    return state


# ---------------------------------------------------------------------------
# Task 4: immutable decisions, objective policy, partial inventory, terminality
# ---------------------------------------------------------------------------

def validate_objective_criterion(prereg, criterion):
    _validate_objective_criterion(criterion)
    if criterion not in prereg.get('objective_criteria', []):
        raise ValidationError('objective_criterion_not_preregistered', criterion)
    return criterion


def _prereg_capture_spec(prereg, seq_id):
    require_seq_id(seq_id)
    matches = []
    for capture in prereg['captures']:
        tokens = {}
        malformed = False
        for part in capture.split(' '):
            if '=' not in part:
                malformed = True
                break
            key, value = part.split('=', 1)
            if not key or key in tokens:
                malformed = True
                break
            tokens[key] = value
        if malformed:
            raise ValidationError('prereg_capture_malformed', capture)
        if tokens.get('seq') == seq_id:
            matches.append((capture, tokens))
    if len(matches) != 1:
        raise ValidationError('prereg_capture_scope_invalid', seq_id)
    capture, tokens = matches[0]
    kind = tokens.get('kind')
    required_artifacts_for_kind(kind)
    cell_b64, cell_sha = encode_cell(capture)
    return {'capture': capture, 'kind': kind, 'cell_b64': cell_b64,
            'cell_sha256': cell_sha}


def _require_campaign_lock(root, lock, *, allowed_modes):
    if not isinstance(lock, CampaignWriterLock) or lock.released or lock.fd < 0:
        raise LockRefusal('campaign_lock_required')
    root = canonical_root_string(root, must_exist=True)
    if lock.root != root:
        raise LockRefusal('campaign_lock_root_mismatch', lock.root)
    if lock.mode not in allowed_modes:
        raise LockRefusal('campaign_lock_mode_required', lock.mode)
    try:
        fst = os.fstat(lock.fd)
    except OSError as e:
        raise LockRefusal('campaign_lock_fstat_failed', str(e))
    try:
        lst = os.lstat(os.path.join(root, 'writer.lock'))
    except OSError as e:
        raise LockRefusal('campaign_lock_inspection_failed', str(e))
    if (stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode) or
            (lst.st_dev, lst.st_ino) != (fst.st_dev, fst.st_ino) or
            fst.st_uid != os.geteuid() or fst.st_nlink != 1):
        raise LockRefusal('campaign_lock_identity_mismatch', root)
    return root


def _ensure_authority_namespace(root, name):
    path = os.path.join(root, name)
    lst = _lstat_optional(path, label=name)
    if lst is None:
        return create_directory_exclusive(root, name)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise AuthorityCorruption('authority_namespace_unsupported', path)
    return path


def load_campaign_authority(root):
    root = canonical_root_string(root, must_exist=True)
    present = []
    for rel in ('preregistration.txt', 'RELEASE_APPROVED', 'candidate'):
        if _lstat_optional(os.path.join(root, rel), label=rel) is not None:
            present.append(rel)
    if not present:
        return {'root': root, 'empty': True, 'approved': False}
    candidate = validate_candidate_evidence(root)
    prereg_record = _load_persisted_preregistration(root)
    prereg = parse_preregistration_bytes(prereg_record['bytes'])
    _validate_prereg_candidate_bindings(prereg, candidate)
    approval = _load_persisted_approval(root, prereg_record['bytes'])
    _validate_approval_candidate_bindings(approval, candidate)
    return {
        'root': root,
        'empty': False,
        'approved': True,
        'candidate': candidate,
        'prereg': prereg,
        'prereg_bytes': prereg_record['bytes'],
        'prereg_sha256': prereg_record['sha256'],
        'approval': approval,
        'approval_bytes': approval['bytes'],
        'approval_sha256': approval['sha256'],
    }


def validate_attempt_campaign_binding(identity, manifest, authority):
    expected = {
        'campaign_id': authority['approval']['campaign_id'],
        'campaign_root': authority['root'],
        'preregistration_sha256': authority['prereg_sha256'],
        'approval_sha256': authority['approval_sha256'],
        'fingerprint_sha256': authority['candidate']['fingerprint_sha256'],
        'source_bundle_sha256': authority['candidate']['source_bundle_sha256'],
    }
    for obj, label in ((identity, 'attempt_identity'),
                       (manifest, 'attempt_manifest')):
        if obj is None:
            continue
        for key, value in expected.items():
            if key in obj and obj[key] != value:
                raise AuthorityCorruption(
                    'attempt_campaign_binding_mismatch', f'{label}.{key}')
    seq_id = (identity or manifest)['seq_id']
    spec = _prereg_capture_spec(authority['prereg'], seq_id)
    for obj, label in ((identity, 'attempt_identity'),
                       (manifest, 'attempt_manifest')):
        if obj is None:
            continue
        if obj['cell_b64'] != spec['cell_b64'] or \
                obj['cell_sha256'] != spec['cell_sha256']:
            raise AuthorityCorruption(
                'attempt_cell_identity_mismatch', label)
    return spec


def validate_quiescence_observation(obs):
    if not isinstance(obs, dict):
        raise IndeterminateError('quiescence_observation_invalid',
                                 f'type={type(obs).__name__}')
    if obs.get('status') != QUIESCENCE_POSITIVE:
        raise IndeterminateError('quiescence_not_confirmed',
                                 repr(obs.get('status')))
    observed_utc = require_utc_timestamp(
        obs.get('observed_utc'), 'quiescence observation')
    source = _check_value(obs.get('source'), 'quiescence source')
    if not source:
        raise ValidationError('quiescence_observation_invalid', 'empty source')
    return {'state': QUIESCENCE_POSITIVE,
            'observed_utc': observed_utc, 'source': source}


def validate_raw_result_observation(obs):
    if obs is None:
        raise IndeterminateError('raw_result_observation_required')
    if not isinstance(obs, dict):
        raise IndeterminateError('raw_result_observation_invalid',
                                 f'type={type(obs).__name__}')
    if set(obs) != RAW_RESULT_OBSERVATION_FIELDS:
        raise ValidationError('raw_result_observation_invalid', 'fields')
    if obs['schema'] != RAW_RESULT_OBSERVATION_SCHEMA:
        raise ValidationError('raw_result_observation_schema')
    require_seq_id(obs['seq_id'])
    parse_attempt_id(obs['attempt_id'])
    require_hex64(obs['inventory_sha256'], 'raw result inventory digest')
    determination = obs['determination']
    if not isinstance(determination, str) or \
            determination not in RAW_RESULT_OBSERVATION_DETERMINATIONS:
        raise ValidationError('raw_result_observation_determination')
    validator_identity = _check_value(
        obs['validator_identity'], 'validator identity')
    if not validator_identity:
        raise ValidationError('raw_result_observation_invalid',
                              'empty validator identity')
    observed_utc = require_utc_timestamp(
        obs['observed_utc'], 'raw result observation')
    return {
        'schema': RAW_RESULT_OBSERVATION_SCHEMA,
        'seq_id': obs['seq_id'],
        'attempt_id': obs['attempt_id'],
        'inventory_sha256': obs['inventory_sha256'],
        'determination': determination,
        'validator_identity': validator_identity,
        'observed_utc': observed_utc,
    }


def validate_raw_result_observation_binding(obs, *, seq_id, attempt_id,
                                            inventory_sha256):
    parsed = validate_raw_result_observation(obs)
    if parsed['seq_id'] != seq_id or parsed['attempt_id'] != attempt_id:
        raise ValidationError('raw_result_observation_attempt_mismatch')
    if parsed['inventory_sha256'] != inventory_sha256:
        raise ValidationError('raw_result_observation_inventory_mismatch')
    return parsed


def _encode_inventory_entry(path, object_type, size, sha256):
    validate_relative_path(path)
    if object_type not in INVENTORY_OBJECT_TYPES:
        raise ValidationError('inventory_entry_type', object_type)
    if object_type == 'file':
        if size is None and sha256 is None:
            size_text, sha_text = 'na', 'na'
        else:
            size_text = _format_canonical_uint(size, 'inventory_entry_size')
            require_hex64(sha256, 'inventory entry digest')
            sha_text = sha256
    else:
        if size is not None or sha256 is not None:
            raise ValidationError('inventory_entry_metadata', path)
        size_text, sha_text = 'na', 'na'
    return f'{encode_relpath(path)}:{object_type}:{size_text}:{sha_text}'


def _decode_inventory_entry(value):
    parts = value.split(':')
    if len(parts) != 4 or parts[1] not in INVENTORY_OBJECT_TYPES:
        raise ValidationError('inventory_entry_format', value)
    rel = decode_relpath(parts[0])
    object_type = parts[1]
    size_s, sha_s = parts[2], parts[3]
    if object_type == 'file':
        if size_s == 'na' and sha_s == 'na':
            return {'path': rel, 'object_type': object_type,
                    'size': None, 'sha256': None}
        if 'na' in (size_s, sha_s):
            raise ValidationError('inventory_entry_format', value)
        size = _parse_canonical_decimal(size_s, 'inventory_entry_size')
        require_hex64(sha_s, 'inventory entry digest')
        return {'path': rel, 'object_type': object_type,
                'size': size, 'sha256': sha_s}
    if size_s != 'na' or sha_s != 'na':
        raise ValidationError('inventory_entry_format', value)
    return {'path': rel, 'object_type': object_type,
            'size': None, 'sha256': None}


def build_partial_inventory_bytes(*, campaign_id, campaign_root, seq_id,
                                  attempt_id, capture_kind, observation_utc,
                                  quiescence_observation, entries,
                                  missing_expected, observation_failures):
    require_hex64(campaign_id, 'campaign_id')
    campaign_root = canonical_root_string(campaign_root)
    require_seq_id(seq_id)
    parse_attempt_id(attempt_id)
    required_artifacts_for_kind(capture_kind)
    require_utc_timestamp(observation_utc, 'inventory observation')
    q = validate_quiescence_observation(quiescence_observation)
    prefix = f'capture-{seq_id}/{attempt_id}'
    normalized = []
    seen = set()
    for path, object_type, size, sha256 in entries:
        validate_relative_path(path)
        if path != prefix and not path.startswith(prefix + '/'):
            raise ValidationError('inventory_entry_out_of_attempt', path)
        if path in seen:
            raise ValidationError('inventory_entry_duplicate', path)
        seen.add(path)
        normalized.append((path, object_type, size, sha256))
    normalized.sort(key=lambda x: x[0].encode('utf-8'))
    missing = []
    for path in missing_expected:
        validate_relative_path(path)
        if path != prefix and not path.startswith(prefix + '/'):
            raise ValidationError('inventory_missing_out_of_attempt', path)
        missing.append(path)
    if len(missing) != len(set(missing)):
        raise ValidationError('inventory_missing_duplicate')
    missing.sort(key=lambda p: p.encode('utf-8'))
    failures = {}
    for path, reason in dict(observation_failures).items():
        validate_relative_path(path)
        if path != prefix and not path.startswith(prefix + '/'):
            raise ValidationError('inventory_failure_out_of_attempt', path)
        if not isinstance(reason, str) or not KEY_RE.fullmatch(reason):
            raise ValidationError('inventory_failure_reason', repr(reason))
        failures[path] = reason
    fields = [
        ('schema', PARTIAL_INVENTORY_SCHEMA),
        ('campaign_id', campaign_id),
        ('campaign_root', campaign_root),
        ('seq_id', seq_id),
        ('attempt_id', attempt_id),
        ('capture_kind', capture_kind),
        ('observation_utc', observation_utc),
        ('quiescence_state', q['state']),
        ('quiescence_observed_utc', q['observed_utc']),
        ('quiescence_source', q['source']),
        ('entry_count', str(len(normalized))),
    ]
    for path, object_type, size, sha256 in normalized:
        fields.append(('entry', _encode_inventory_entry(
            path, object_type, size, sha256)))
    fields.append(('missing_expected_count', str(len(missing))))
    for path in missing:
        fields.append(('missing_expected', encode_relpath(path)))
    fields.append(('observation_failure_count', str(len(failures))))
    for path in sorted(failures, key=lambda p: p.encode('utf-8')):
        fields.append(('observation_failure',
                       f'{encode_relpath(path)}:{failures[path]}'))
    return serialize_checksummed_fields(
        fields, repeated_keys={'entry', 'missing_expected',
                               'observation_failure'})


def parse_partial_inventory_bytes(data):
    fields = parse_checksummed_fields(
        data, repeated_keys={'entry', 'missing_expected',
                             'observation_failure'})
    keys = [k for k, _ in fields]
    if 'partial_inventory_sha256' in keys:
        raise ValidationError('partial_inventory_self_digest_forbidden')
    prefix_fields = [
        'schema', 'campaign_id', 'campaign_root', 'seq_id', 'attempt_id',
        'capture_kind', 'observation_utc', 'quiescence_state',
        'quiescence_observed_utc', 'quiescence_source', 'entry_count',
    ]
    if keys[:len(prefix_fields)] != prefix_fields:
        raise ValidationError('partial_inventory_field_order')
    d = {}
    entries = []
    missing = []
    failures = {}
    idx = len(prefix_fields)
    for key, value in fields[:len(prefix_fields)]:
        d[key] = value
    while idx < len(keys) and keys[idx] == 'entry':
        entries.append(_decode_inventory_entry(fields[idx][1]))
        idx += 1
    if idx >= len(keys) or keys[idx] != 'missing_expected_count':
        raise ValidationError('partial_inventory_field_order')
    missing_count = _parse_canonical_decimal(
        fields[idx][1], 'partial_inventory_int_field')
    idx += 1
    while idx < len(keys) and keys[idx] == 'missing_expected':
        missing.append(decode_relpath(fields[idx][1]))
        idx += 1
    if idx >= len(keys) or keys[idx] != 'observation_failure_count':
        raise ValidationError('partial_inventory_field_order')
    failure_count = _parse_canonical_decimal(
        fields[idx][1], 'partial_inventory_int_field')
    idx += 1
    while idx < len(keys) and keys[idx] == 'observation_failure':
        token = fields[idx][1]
        if ':' not in token:
            raise ValidationError('inventory_failure_reason', token)
        enc, reason = token.split(':', 1)
        path = decode_relpath(enc)
        if not KEY_RE.fullmatch(reason):
            raise ValidationError('inventory_failure_reason', repr(reason))
        if path in failures:
            raise ValidationError('inventory_failure_duplicate', path)
        failures[path] = reason
        idx += 1
    if idx != len(keys):
        raise ValidationError('partial_inventory_unexpected_field')
    if d['schema'] != PARTIAL_INVENTORY_SCHEMA:
        raise ValidationError('partial_inventory_schema')
    require_hex64(d['campaign_id'], 'campaign_id')
    canonical_root_string(d['campaign_root'])
    require_seq_id(d['seq_id'])
    parse_attempt_id(d['attempt_id'])
    required_artifacts_for_kind(d['capture_kind'])
    require_utc_timestamp(d['observation_utc'], 'inventory observation')
    if d['quiescence_state'] != QUIESCENCE_POSITIVE:
        raise ValidationError('inventory_quiescence_state')
    require_utc_timestamp(d['quiescence_observed_utc'],
                          'quiescence observation')
    _check_value(d['quiescence_source'], 'quiescence source')
    if not d['quiescence_source']:
        raise ValidationError('inventory_quiescence_source')
    entry_count = _parse_canonical_decimal(
        d['entry_count'], 'partial_inventory_int_field')
    if entry_count != len(entries):
        raise ValidationError('inventory_entry_count')
    path_order = [e['path'].encode('utf-8') for e in entries]
    if path_order != sorted(path_order) or len(set(path_order)) != len(path_order):
        raise ValidationError('inventory_entries_order')
    if missing_count != len(missing):
        raise ValidationError('inventory_missing_count')
    missing_order = [p.encode('utf-8') for p in missing]
    if missing_order != sorted(missing_order) or \
            len(set(missing_order)) != len(missing_order):
        raise ValidationError('inventory_missing_order')
    if failure_count != len(failures):
        raise ValidationError('inventory_failure_count')
    if list(failures.keys()) != sorted(
            failures.keys(), key=lambda p: p.encode('utf-8')):
        raise ValidationError('inventory_failure_order')
    prefix = f"capture-{d['seq_id']}/{d['attempt_id']}"
    for path in ([e['path'] for e in entries] + missing +
                 list(failures.keys())):
        if path != prefix and not path.startswith(prefix + '/'):
            raise ValidationError('inventory_path_out_of_attempt', path)
    d['entries'] = entries
    d['missing_expected'] = missing
    d['observation_failures'] = failures
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


def _inventory_required_paths(seq_id, attempt_id, capture_kind):
    prefix = f'capture-{seq_id}/{attempt_id}'
    return {f'{prefix}/{name}'
            for name in required_artifacts_for_kind(capture_kind)}


def _enumerate_attempt_inventory(root, seq_id, attempt_id, capture_kind):
    prefix = f'capture-{seq_id}/{attempt_id}'
    attempt_dir = os.path.join(root, 'capture-' + seq_id, attempt_id)
    lst = _lstat_optional(attempt_dir, label='attempt directory')
    if lst is None:
        raise AuthorityCorruption('attempt_missing', attempt_dir)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise AuthorityCorruption('attempt_dir_invalid', attempt_dir)
    entries = []
    failures = {}

    def walk(relpath, fullpath, is_root=False):
        try:
            entry_lst = os.lstat(fullpath)
        except FileNotFoundError:
            failures[relpath] = 'filesystem_object_disappeared'
            return
        except OSError:
            failures[relpath] = 'filesystem_inspection_failed'
            return
        if stat.S_ISLNK(entry_lst.st_mode):
            entries.append({'path': relpath, 'object_type': 'symlink',
                            'size': None, 'sha256': None})
            failures[relpath] = 'unsupported_symlink_observed'
            return
        if stat.S_ISDIR(entry_lst.st_mode):
            entries.append({'path': relpath, 'object_type': 'directory',
                            'size': None, 'sha256': None})
            if not is_root:
                failures[relpath] = 'unsupported_directory_observed'
            try:
                names = sorted(os.listdir(fullpath))
            except OSError:
                failures[relpath] = 'enumeration_failed'
                return
            for name in names:
                walk(f'{relpath}/{name}', os.path.join(fullpath, name))
            return
        if stat.S_ISREG(entry_lst.st_mode):
            try:
                data = _read_regular_bytes(fullpath, label=relpath)
                entries.append({
                    'path': relpath, 'object_type': 'file',
                    'size': len(data),
                    'sha256': hashlib.sha256(data).hexdigest()})
            except EvidenceError as e:
                failures[relpath] = e.code
                entries.append({'path': relpath, 'object_type': 'file',
                                'size': None, 'sha256': None})
            return
        entries.append({'path': relpath, 'object_type': 'special',
                        'size': None, 'sha256': None})
        failures[relpath] = 'unsupported_special_observed'

    walk(prefix, attempt_dir, True)
    entries.sort(key=lambda e: e['path'].encode('utf-8'))
    observed_files = {e['path'] for e in entries
                      if e['object_type'] == 'file'}
    required = _inventory_required_paths(seq_id, attempt_id, capture_kind)
    missing = sorted(required - observed_files,
                     key=lambda p: p.encode('utf-8'))
    entry_types = {e['path']: e['object_type'] for e in entries}
    for path in sorted(required):
        if path in entry_types and entry_types[path] != 'file' and \
                path not in failures:
            failures[path] = 'expected_artifact_unsupported_object'
    return entries, missing, failures


def _inventory_content(entries, missing, failures):
    return (
        [(e['path'], e['object_type'], e['size'], e['sha256'])
         for e in entries],
        list(missing),
        sorted(failures.items()),
    )


def _load_and_validate_inventory(root, authority, digest, seq_id, attempt_id):
    require_hex64(digest, 'inventory digest')
    rel = (f'inventories/partial-inventory-{digest}.txt')
    full = _resolve_campaign_relative_path(root, rel, label=rel)
    rec = validate_content_addressed_file(
        full, 'partial-inventory',
        validator=parse_partial_inventory_bytes)
    parsed = rec['parsed']
    if parsed['campaign_id'] != authority['approval']['campaign_id']:
        raise AuthorityCorruption('inventory_campaign_mismatch')
    if parsed['campaign_root'] != root:
        raise AuthorityCorruption('inventory_root_mismatch')
    if parsed['seq_id'] != seq_id or parsed['attempt_id'] != attempt_id:
        raise AuthorityCorruption('inventory_attempt_mismatch')
    spec = _prereg_capture_spec(authority['prereg'], seq_id)
    if parsed['capture_kind'] != spec['kind']:
        raise AuthorityCorruption('inventory_capture_kind_mismatch')
    if parsed['observation_failures']:
        raise AuthorityCorruption(
            'inventory_indeterminate_evidence',
            f'count={len(parsed["observation_failures"])}')
    entries, missing, failures = _enumerate_attempt_inventory(
        root, seq_id, attempt_id, parsed['capture_kind'])
    if failures:
        raise IndeterminateError(
            'inventory_evidence_indeterminate', f'count={len(failures)}')
    original = _inventory_content(
        parsed['entries'], parsed['missing_expected'],
        parsed['observation_failures'])
    current = _inventory_content(entries, missing, failures)
    if original != current:
        raise AuthorityCorruption('prior_evidence_changed',
                                  f'capture-{seq_id}/{attempt_id}')
    return parsed


def record_partial_inventory(root, seq_id, attempt_id, *, lock,
                             observation_utc, quiescence_observation):
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    authority = load_campaign_authority(root)
    if authority.get('empty') or not authority.get('approved'):
        raise AuthorityCorruption('campaign_authority_missing')
    spec = _prereg_capture_spec(authority['prereg'], seq_id)
    validate_quiescence_observation(quiescence_observation)
    entries, missing, failures = _enumerate_attempt_inventory(
        root, seq_id, attempt_id, spec['kind'])
    try:
        data = build_partial_inventory_bytes(
            campaign_id=authority['approval']['campaign_id'],
            campaign_root=root, seq_id=seq_id, attempt_id=attempt_id,
            capture_kind=spec['kind'], observation_utc=observation_utc,
            quiescence_observation=quiescence_observation,
            entries=[(e['path'], e['object_type'], e['size'], e['sha256'])
                     for e in entries],
            missing_expected=missing, observation_failures=failures)
    except EvidenceError:
        raise
    namespace = _ensure_authority_namespace(root, 'inventories')
    name = content_addressed_name('partial-inventory', data)
    path = os.path.join(namespace, name)
    rec = publish_immutable_authority_file(path, data)
    try:
        back = validate_content_addressed_file(
            path, 'partial-inventory',
            validator=parse_partial_inventory_bytes)
    except EvidenceError as e:
        raise PublicationError(
            'authority_readback_revalidation_failed', str(e),
            details={'path': path, 'cause_code': e.code, 'visible': True})
    return {'kind': 'partial-inventory', 'path': path,
            'sha256': rec['sha256'], 'parsed': back['parsed']}


def _validate_incomplete_attempt_observation(
        root, authority, *, seq_id, attempt_id, prior_evidence_binding,
        raw_result_observation):
    obs = validate_raw_result_observation_binding(
        raw_result_observation, seq_id=seq_id, attempt_id=attempt_id,
        inventory_sha256=prior_evidence_binding)
    if obs['determination'] == 'indeterminate':
        raise IndeterminateError('raw_result_observation_indeterminate',
                                 f'{seq_id}/{attempt_id}')
    inventory = _load_and_validate_inventory(
        root, authority, prior_evidence_binding, seq_id, attempt_id)
    if obs['determination'] == 'valid_visible_result':
        raise AuthorityCorruption(
            'incomplete_publication_with_valid_result',
            'visible scientifically valid raw result cannot be discarded')
    return obs, inventory


def validate_prior_attempt_evidence(root, authority, *, seq_id, cell_sha256,
                                    prior_attempt_id, prior_evidence_binding,
                                    raw_result_observation=None):
    require_seq_id(seq_id)
    require_hex64(cell_sha256, 'cell_sha256')
    parse_attempt_id(prior_attempt_id)
    require_hex64(prior_evidence_binding, 'prior_evidence_binding')
    spec = _prereg_capture_spec(authority['prereg'], seq_id)
    if cell_sha256 != spec['cell_sha256']:
        raise AuthorityCorruption('prior_attempt_cell_mismatch')
    if int(seq_id, 10) > authority['prereg']['approved_prefix_end']:
        raise ValidationError('prior_attempt_scope_exceeds_approved_prefix')
    attempt_dir = os.path.join(root, f'capture-{seq_id}', prior_attempt_id)
    st = classify_attempt_structural_state(attempt_dir)
    state = st['state']
    if state == 'absent':
        raise AuthorityCorruption('prior_attempt_missing', prior_attempt_id)
    if state == 'indeterminate':
        raise IndeterminateError(st.get('reason') or 'prior_attempt_indeterminate',
                                 prior_attempt_id)
    if state == 'incomplete_publication_with_valid_result':
        raise AuthorityCorruption(
            'incomplete_publication_with_valid_result',
            'visible scientifically valid raw result cannot be discarded')
    if state in ('reserved_identity_missing',
                 'identity_present_manifest_missing'):
        obs, inventory = _validate_incomplete_attempt_observation(
            root, authority, seq_id=seq_id, attempt_id=prior_attempt_id,
            prior_evidence_binding=prior_evidence_binding,
            raw_result_observation=raw_result_observation)
        identity_sha = None
        if state == 'identity_present_manifest_missing':
            validate_attempt_campaign_binding(st['identity'], None, authority)
            if st['identity']['cell_sha256'] != cell_sha256 or \
                    st['identity']['cell_b64'] != spec['cell_b64']:
                raise AuthorityCorruption('prior_attempt_cell_mismatch')
            identity_sha = st['identity_sha256']
        return {'kind': 'incomplete_inventory',
                'attempt_state': state,
                'inventory': inventory,
                'inventory_sha256': prior_evidence_binding,
                'identity_sha256': identity_sha,
                'manifest_sha256': None,
                'raw_result_observation': obs,
                'raw_result_determination': obs['determination'],
                'scientifically_valid': False}
    if state == 'structurally_complete':
        validate_attempt_campaign_binding(
            st['identity'], st['manifest'], authority)
        if st['manifest']['cell_sha256'] != cell_sha256 or \
                st['identity']['cell_sha256'] != cell_sha256:
            raise AuthorityCorruption('prior_attempt_cell_mismatch')
        if st['manifest_sha256'] != prior_evidence_binding:
            raise AuthorityCorruption('prior_evidence_binding_mismatch',
                                      prior_attempt_id)
        return {'kind': 'complete_manifest',
                'attempt_state': state,
                'manifest': st['manifest'],
                'identity': st['identity'],
                'manifest_sha256': st['manifest_sha256'],
                'identity_sha256': st['identity_sha256'],
                'inventory_sha256': None,
                'raw_result_observation': None,
                'raw_result_determination': None,
                'outcome_class': st['manifest']['outcome_class'],
                'validation_status': st['manifest']['validation_status'],
                'scientifically_valid':
                    st['manifest']['validation_status'] == 'pass'}
    raise AuthorityCorruption('prior_attempt_corrupt',
                              f'{state}:{st.get("reason", "")}')


def _criterion_is_satisfied(criterion, prior):
    if criterion == 'measurement_invalid':
        return (prior.get('kind') == 'complete_manifest' and
                prior.get('validation_status') == 'invalid' and
                prior.get('outcome_class') == 'invalid')
    if criterion == 'attempt_incomplete':
        return (prior.get('kind') == 'incomplete_inventory' and
                prior.get('attempt_state') in (
                    'reserved_identity_missing',
                    'identity_present_manifest_missing') and
                prior.get('raw_result_determination') ==
                'no_valid_result_established')
    return False


def validate_prior_and_criterion(root, authority, *, seq_id, cell_sha256,
                                 prior_attempt_id, prior_evidence_binding,
                                 reason_code, raw_result_observation=None):
    validate_objective_criterion(authority['prereg'], reason_code)
    prior = validate_prior_attempt_evidence(
        root, authority, seq_id=seq_id, cell_sha256=cell_sha256,
        prior_attempt_id=prior_attempt_id,
        prior_evidence_binding=prior_evidence_binding,
        raw_result_observation=raw_result_observation)
    if not _criterion_is_satisfied(reason_code, prior):
        raise ValidationError('objective_criterion_not_satisfied', reason_code)
    return prior


def _validate_authorization_policy_against_authority(
        authority, authorization_bytes, *, raw_result_observation=None,
        require_replacement_absent=False, check_prior_attempt=True):
    if not isinstance(authorization_bytes, (bytes, bytearray)):
        raise ValidationError('authorization_bytes_invalid')
    authorization_bytes = bytes(authorization_bytes)
    root = authority['root']
    auth = parse_authorization_bytes(
        authorization_bytes, approval_bytes=authority['approval_bytes'],
        expected_root=root)
    validate_objective_criterion(authority['prereg'], auth['reason_code'])
    if int(auth['seq_id'], 10) > authority['prereg']['approved_prefix_end']:
        raise ValidationError('authorization_scope_exceeds_approved_prefix')
    spec = _prereg_capture_spec(authority['prereg'], auth['seq_id'])
    if auth['cell_sha256'] != spec['cell_sha256']:
        raise ValidationError('authorization_cell_mismatch')
    prior_num = parse_attempt_id(auth['prior_attempt_id'])
    if auth['authorization_kind'] == 'replace':
        repl_num = parse_attempt_id(auth['replacement_attempt_id'])
        if repl_num <= prior_num:
            raise ValidationError('replacement_attempt_order')
        if require_replacement_absent:
            repl_dir = os.path.join(
                root, f"capture-{auth['seq_id']}",
                auth['replacement_attempt_id'])
            if _lstat_optional(repl_dir, label='replacement attempt') is not None:
                raise AuthorityCorruption('replacement_attempt_already_exists',
                                          auth['replacement_attempt_id'])
    prior = None
    if check_prior_attempt:
        prior = validate_prior_and_criterion(
            root, authority, seq_id=auth['seq_id'],
            cell_sha256=auth['cell_sha256'],
            prior_attempt_id=auth['prior_attempt_id'],
            prior_evidence_binding=auth['prior_evidence_binding'],
            reason_code=auth['reason_code'],
            raw_result_observation=raw_result_observation)
    return auth, prior


def validate_authorization_policy(root, authorization_bytes, *,
                                  raw_result_observation=None,
                                  require_replacement_absent=False):
    root = canonical_root_string(root, must_exist=True)
    authority = load_campaign_authority(root)
    if authority.get('empty') or not authority.get('approved'):
        raise AuthorityCorruption('campaign_authority_missing')
    auth, prior = _validate_authorization_policy_against_authority(
        authority, authorization_bytes,
        raw_result_observation=raw_result_observation,
        require_replacement_absent=require_replacement_absent)
    return {'authorization': auth, 'prior_evidence': prior}


DECISION_BASE_FIELDS = [
    'schema', 'campaign_id', 'campaign_root', 'approval_sha256',
    'authorization_sha256', 'seq_id', 'cell_sha256', 'prior_attempt_id',
    'prior_evidence_binding', 'decision_kind', 'reason_code', 'created_utc',
]


def build_decision_bytes(authorization_bytes, *, approval_bytes,
                         expected_root, created_utc):
    if not isinstance(authorization_bytes, (bytes, bytearray)):
        raise ValidationError('authorization_bytes_invalid')
    authorization_bytes = bytes(authorization_bytes)
    auth = parse_authorization_bytes(
        authorization_bytes, approval_bytes=approval_bytes,
        expected_root=expected_root)
    parse_approval_bytes(approval_bytes, expected_root=expected_root)
    require_utc_timestamp(created_utc, 'created')
    fields = [
        ('schema', DECISION_SCHEMA),
        ('campaign_id', auth['campaign_id']),
        ('campaign_root', auth['campaign_root']),
        ('approval_sha256', auth['approval_sha256']),
        ('authorization_sha256',
         hashlib.sha256(authorization_bytes).hexdigest()),
        ('seq_id', auth['seq_id']),
        ('cell_sha256', auth['cell_sha256']),
        ('prior_attempt_id', auth['prior_attempt_id']),
        ('prior_evidence_binding', auth['prior_evidence_binding']),
        ('decision_kind', auth['authorization_kind']),
        ('reason_code', auth['reason_code']),
    ]
    if auth['replacement_attempt_id'] is not None:
        fields.append(('replacement_attempt_id',
                       auth['replacement_attempt_id']))
    fields.append(('created_utc', created_utc))
    return serialize_checksummed_fields(fields)


def parse_decision_bytes(data, *, approval_bytes=None, authorization_bytes=None,
                         expected_root=None, require_authorization=False):
    fields = parse_checksummed_fields(data)
    keys = [k for k, _ in fields]
    if 'decision_sha256' in keys:
        raise ValidationError('decision_self_digest_forbidden')
    d = {}
    replacement = None
    order_keys = []
    for key, value in fields:
        if key == 'replacement_attempt_id':
            if replacement is not None:
                raise ValidationError('decision_duplicate_key', key)
            replacement = value
        elif key in d:
            raise ValidationError('decision_duplicate_key', key)
        else:
            d[key] = value
        order_keys.append(key)
    without = DECISION_BASE_FIELDS
    with_rep = [
        'schema', 'campaign_id', 'campaign_root', 'approval_sha256',
        'authorization_sha256', 'seq_id', 'cell_sha256', 'prior_attempt_id',
        'prior_evidence_binding', 'decision_kind', 'reason_code',
        'replacement_attempt_id', 'created_utc',
    ]
    if order_keys not in (without, with_rep):
        raise ValidationError('decision_field_order')
    if d['schema'] != DECISION_SCHEMA:
        raise ValidationError('decision_schema')
    for key in ('campaign_id', 'approval_sha256', 'authorization_sha256',
                'cell_sha256', 'prior_evidence_binding'):
        require_hex64(d[key], key)
    canonical_root_string(d['campaign_root'])
    if expected_root is not None and \
            canonical_root_string(expected_root) != d['campaign_root']:
        raise ValidationError('decision_root_mismatch')
    require_seq_id(d['seq_id'])
    parse_attempt_id(d['prior_attempt_id'])
    require_utc_timestamp(d['created_utc'], 'created')
    kind = d['decision_kind']
    if kind == 'exclude_only':
        if replacement is not None:
            raise ValidationError('terminal_exclusion_replacement_forbidden')
    elif kind == 'replace':
        if replacement is None:
            raise ValidationError('replacement_decision_id_required')
        parse_attempt_id(replacement)
    else:
        raise ValidationError('decision_kind')
    if authorization_bytes is not None:
        if not isinstance(authorization_bytes, (bytes, bytearray)):
            raise ValidationError('authorization_bytes_invalid')
        authorization_bytes = bytes(authorization_bytes)
        if hashlib.sha256(authorization_bytes).hexdigest() != \
                d['authorization_sha256']:
            raise ValidationError('decision_authorization_digest_mismatch')
        auth = parse_authorization_bytes(
            authorization_bytes, approval_bytes=approval_bytes,
            expected_root=expected_root)
        checks = [
            ('campaign_id', auth['campaign_id']),
            ('campaign_root', auth['campaign_root']),
            ('approval_sha256', auth['approval_sha256']),
            ('seq_id', auth['seq_id']),
            ('cell_sha256', auth['cell_sha256']),
            ('prior_attempt_id', auth['prior_attempt_id']),
            ('prior_evidence_binding', auth['prior_evidence_binding']),
            ('reason_code', auth['reason_code']),
            ('decision_kind', auth['authorization_kind']),
            ('replacement_attempt_id', auth['replacement_attempt_id']),
        ]
        for key, expected in checks:
            actual = replacement if key == 'replacement_attempt_id' \
                else d.get(key)
            if actual != expected:
                raise ValidationError('decision_authorization_binding_mismatch',
                                      key)
    elif require_authorization:
        raise ValidationError('decision_authorization_required')
    if approval_bytes is not None:
        approval = parse_approval_bytes(
            approval_bytes, expected_root=expected_root)
        if d['campaign_id'] != approval['campaign_id']:
            raise ValidationError('decision_campaign_mismatch')
        if d['campaign_root'] != approval['campaign_root']:
            raise ValidationError('decision_root_mismatch')
        if d['approval_sha256'] != approval['sha256']:
            raise ValidationError('decision_approval_mismatch')
    d['replacement_attempt_id'] = replacement
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


def validate_decision_policy(root, decision_bytes, *,
                             raw_result_observation=None,
                             require_replacement_absent=False):
    root = canonical_root_string(root, must_exist=True)
    if not isinstance(decision_bytes, (bytes, bytearray)):
        raise ValidationError('decision_bytes_invalid')
    decision_bytes = bytes(decision_bytes)
    authority = load_campaign_authority(root)
    if authority.get('empty') or not authority.get('approved'):
        raise AuthorityCorruption('campaign_authority_missing')
    preliminary = parse_decision_bytes(
        decision_bytes, approval_bytes=authority['approval_bytes'],
        expected_root=root)
    auth_rel = (f"authorizations/authorization-"
                f"{preliminary['authorization_sha256']}.txt")
    auth_path = _resolve_campaign_relative_path(root, auth_rel, label=auth_rel)
    auth_rec = validate_content_addressed_file(
        auth_path, 'authorization',
        approval_bytes=authority['approval_bytes'], expected_root=root)
    decision = parse_decision_bytes(
        decision_bytes, approval_bytes=authority['approval_bytes'],
        authorization_bytes=auth_rec['bytes'], expected_root=root,
        require_authorization=True)
    auth, prior = _validate_authorization_policy_against_authority(
        authority, auth_rec['bytes'],
        raw_result_observation=raw_result_observation,
        require_replacement_absent=require_replacement_absent)
    return {'decision': decision, 'authorization_record': auth_rec,
            'authorization': auth, 'prior_evidence': prior}


def _authority_publication_revalidation_failure(path, error):
    return PublicationError(
        'authority_readback_revalidation_failed', str(error),
        details={'path': path, 'cause_code': error.code, 'visible': True})


def publish_preregistration_record(root, preregistration_bytes, *, lock):
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    if not isinstance(preregistration_bytes, (bytes, bytearray)):
        raise ValidationError('preregistration_bytes_invalid')
    preregistration_bytes = bytes(preregistration_bytes)
    parse_preregistration_bytes(preregistration_bytes)
    validate_publication_prerequisites(
        'preregistration', root, preregistration_bytes=preregistration_bytes)
    path = os.path.join(root, 'preregistration.txt')
    rec = publish_immutable_authority_file(path, preregistration_bytes)
    try:
        back = validate_fixed_authority_file(path, 'preregistration')
        candidate = validate_candidate_evidence(root)
        _validate_prereg_candidate_bindings(back, candidate)
    except EvidenceError as e:
        raise _authority_publication_revalidation_failure(path, e)
    return {'kind': 'preregistration', 'path': path,
            'sha256': rec['sha256'], 'parsed': back}


def publish_approval_record(root, approval_bytes, *, lock):
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    if not isinstance(approval_bytes, (bytes, bytearray)):
        raise ValidationError('approval_bytes_invalid')
    approval_bytes = bytes(approval_bytes)
    validate_publication_prerequisites(
        'approval', root, approval_bytes=approval_bytes)
    path = os.path.join(root, 'RELEASE_APPROVED')
    rec = publish_immutable_authority_file(path, approval_bytes)
    try:
        prereg = _load_persisted_preregistration(root)
        back = _load_persisted_approval(root, prereg['bytes'])
        candidate = validate_candidate_evidence(root)
        _validate_approval_candidate_bindings(back, candidate)
    except EvidenceError as e:
        raise _authority_publication_revalidation_failure(path, e)
    return {'kind': 'approval', 'path': path,
            'sha256': rec['sha256'], 'parsed': back}


def publish_authorization_record(root, authorization_bytes, *, lock,
                                 required_evidence_digests=None,
                                 raw_result_observation=None):
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    if not isinstance(authorization_bytes, (bytes, bytearray)):
        raise ValidationError('authorization_bytes_invalid')
    authorization_bytes = bytes(authorization_bytes)
    validate_publication_prerequisites(
        'authorization', root, authorization_bytes=authorization_bytes,
        required_evidence_digests=required_evidence_digests)
    authority = load_campaign_authority(root)
    if authority.get('empty') or not authority.get('approved'):
        raise AuthorityCorruption('campaign_authority_missing')
    _validate_authorization_policy_against_authority(
        authority, authorization_bytes,
        raw_result_observation=raw_result_observation,
        require_replacement_absent=True)
    namespace = _ensure_authority_namespace(root, 'authorizations')
    path = os.path.join(
        namespace, content_addressed_name('authorization', authorization_bytes))
    rec = publish_immutable_authority_file(path, authorization_bytes)
    try:
        back = validate_content_addressed_file(
            path, 'authorization',
            approval_bytes=authority['approval_bytes'], expected_root=root)
        _validate_authorization_policy_against_authority(
            authority, back['bytes'],
            raw_result_observation=raw_result_observation,
            require_replacement_absent=True)
    except EvidenceError as e:
        raise _authority_publication_revalidation_failure(path, e)
    return {'kind': 'authorization', 'path': path,
            'sha256': rec['sha256'], 'parsed': back['parsed']}


def _scan_existing_decisions_for_publication(root, authority, decision):
    decisions_dir = os.path.join(root, 'decisions')
    lst = _lstat_optional(decisions_dir, label='decisions namespace')
    if lst is None:
        return
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        raise AuthorityCorruption('authority_namespace_unsupported',
                                  decisions_dir)
    try:
        names = sorted(os.listdir(decisions_dir))
    except OSError as e:
        raise IndeterminateError('authority_namespace_unreadable', str(e))
    for name in names:
        path = os.path.join(decisions_dir, name)
        if not CONTENT_ADDRESSED_PATTERNS['decision'].fullmatch(name):
            raise AuthorityCorruption('authority_namespace_unexpected_file',
                                      name)
        rec = validate_content_addressed_file(
            path, 'decision', approval_bytes=authority['approval_bytes'],
            expected_root=root,
            validator=lambda data: parse_decision_bytes(
                data, approval_bytes=authority['approval_bytes'],
                expected_root=root))
        parsed = rec['parsed']
        if parsed['authorization_sha256'] == decision['authorization_sha256']:
            raise AuthorityCorruption('decision_authorization_reused', name)
        if parsed['seq_id'] == decision['seq_id'] and \
                parsed['prior_attempt_id'] == decision['prior_attempt_id']:
            raise AuthorityCorruption('conflicting_decisions', name)
        if parsed['decision_kind'] == 'replace' and \
                decision['decision_kind'] == 'replace' and \
                parsed['seq_id'] == decision['seq_id'] and \
                parsed['replacement_attempt_id'] == \
                decision['replacement_attempt_id']:
            raise AuthorityCorruption('replacement_attempt_conflict', name)


def publish_decision_record(root, decision_bytes, *, lock,
                            raw_result_observation=None):
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    if not isinstance(decision_bytes, (bytes, bytearray)):
        raise ValidationError('decision_bytes_invalid')
    decision_bytes = bytes(decision_bytes)
    authority = load_campaign_authority(root)
    if authority.get('empty') or not authority.get('approved'):
        raise AuthorityCorruption('campaign_authority_missing')
    preliminary = parse_decision_bytes(
        decision_bytes, approval_bytes=authority['approval_bytes'],
        expected_root=root)
    integrated = validate_decision_policy(
        root, decision_bytes, raw_result_observation=raw_result_observation,
        require_replacement_absent=True)
    decision = integrated['decision']
    _scan_existing_decisions_for_publication(root, authority, decision)
    namespace = _ensure_authority_namespace(root, 'decisions')
    path = os.path.join(
        namespace, content_addressed_name('decision', decision_bytes))
    rec = publish_immutable_authority_file(path, decision_bytes)
    auth_bytes = integrated['authorization_record']['bytes']
    try:
        back = validate_content_addressed_file(
            path, 'decision', approval_bytes=authority['approval_bytes'],
            expected_root=root,
            validator=lambda data: parse_decision_bytes(
                data, approval_bytes=authority['approval_bytes'],
                authorization_bytes=auth_bytes, expected_root=root,
                require_authorization=True))
        validate_decision_policy(
            root, back['bytes'],
            raw_result_observation=raw_result_observation,
            require_replacement_absent=True)
    except EvidenceError as e:
        raise _authority_publication_revalidation_failure(path, e)
    return {'kind': 'decision', 'path': path,
            'sha256': rec['sha256'], 'parsed': back['parsed']}


QUALIFICATION_FIELDS = [
    'schema', 'campaign_id', 'campaign_root', 'approval_sha256',
    'candidate_fingerprint_sha256', 'source_bundle_sha256', 'exe_ord_sha256',
    'exe_sym_sha256', 'host_identity', 'perf_identity', 'perf_version',
    'perf_event', 'perf_frequency', 'command_b64', 'outcome', 'created_utc',
]


def _validate_qualification_kind(kind):
    if not isinstance(kind, str):
        raise ValidationError('qualification_kind_invalid',
                              f'type={type(kind).__name__}')
    if kind not in QUALIFICATION_KINDS:
        raise ValidationError('qualification_kind_invalid', repr(kind))
    return kind


def _validate_qualification_outcome(outcome):
    if not isinstance(outcome, str):
        raise ValidationError('qualification_outcome_invalid',
                              f'type={type(outcome).__name__}')
    if outcome not in QUALIFICATION_OUTCOMES:
        raise ValidationError('qualification_outcome_invalid', repr(outcome))
    return outcome


def build_qualification_receipt_bytes(kind, *, approval_bytes, campaign_root,
                                      host_identity, perf_identity,
                                      perf_version, perf_event,
                                      perf_frequency, command_argv, outcome,
                                      created_utc):
    kind = _validate_qualification_kind(kind)
    approval = parse_approval_bytes(
        approval_bytes, expected_root=campaign_root)
    require_utc_timestamp(created_utc, 'created')
    _validate_qualification_outcome(outcome)
    command_b64 = encode_command_argv(command_argv)
    fields = [
        ('schema', QUALIFICATION_SCHEMAS[kind]),
        ('campaign_id', approval['campaign_id']),
        ('campaign_root', approval['campaign_root']),
        ('approval_sha256', approval['sha256']),
        ('candidate_fingerprint_sha256',
         approval['candidate_fingerprint_sha256']),
        ('source_bundle_sha256', approval['source_bundle_sha256']),
        ('exe_ord_sha256', approval['exe_ord_sha256']),
        ('exe_sym_sha256', approval['exe_sym_sha256']),
        ('host_identity', _check_value(host_identity, 'host_identity')),
        ('perf_identity', _check_value(perf_identity, 'perf_identity')),
        ('perf_version', _check_value(perf_version, 'perf_version')),
        ('perf_event', _check_value(perf_event, 'perf_event')),
        ('perf_frequency', _check_value(perf_frequency, 'perf_frequency')),
        ('command_b64', command_b64),
        ('outcome', outcome),
        ('created_utc', created_utc),
    ]
    for key in ('host_identity', 'perf_identity', 'perf_version',
                'perf_event', 'perf_frequency'):
        if not dict(fields)[key]:
            raise ValidationError('qualification_identity_empty', key)
    return serialize_checksummed_fields(fields)


def parse_qualification_receipt_bytes(kind, data, *, approval_bytes=None,
                                      expected_root=None):
    kind = _validate_qualification_kind(kind)
    fields = parse_checksummed_fields(data)
    keys = [k for k, _ in fields]
    if 'qualification_sha256' in keys:
        raise ValidationError('qualification_self_digest_forbidden')
    require_fields_order(fields, QUALIFICATION_FIELDS)
    d = fields_to_dict(fields)
    if d['schema'] != QUALIFICATION_SCHEMAS[kind]:
        raise ValidationError('qualification_schema')
    for key in ('campaign_id', 'approval_sha256',
                'candidate_fingerprint_sha256', 'source_bundle_sha256',
                'exe_ord_sha256', 'exe_sym_sha256'):
        require_hex64(d[key], key)
    canonical_root_string(d['campaign_root'])
    if expected_root is not None and \
            canonical_root_string(expected_root) != d['campaign_root']:
        raise ValidationError('qualification_root_mismatch')
    for key in ('host_identity', 'perf_identity', 'perf_version',
                'perf_event', 'perf_frequency'):
        _check_value(d[key], key)
        if not d[key]:
            raise ValidationError('qualification_identity_empty', key)
    decode_b64(d['command_b64'])
    _validate_qualification_outcome(d['outcome'])
    require_utc_timestamp(d['created_utc'], 'created')
    if approval_bytes is not None:
        approval = parse_approval_bytes(
            approval_bytes, expected_root=expected_root)
        if d['campaign_id'] != approval['campaign_id']:
            raise ValidationError('qualification_campaign_mismatch')
        if d['campaign_root'] != approval['campaign_root']:
            raise ValidationError('qualification_root_mismatch')
        if d['approval_sha256'] != approval['sha256']:
            raise ValidationError('qualification_approval_mismatch')
        for key in ('candidate_fingerprint_sha256', 'source_bundle_sha256',
                    'exe_ord_sha256', 'exe_sym_sha256'):
            if d[key] != approval[key]:
                raise ValidationError('qualification_' + key + '_mismatch')
    d['sha256'] = hashlib.sha256(bytes(data)).hexdigest()
    return d


def _validate_qualification_file(path, kind, authority):
    kind = _validate_qualification_kind(kind)
    return validate_content_addressed_file(
        path, kind, approval_bytes=authority['approval_bytes'],
        expected_root=authority['root'],
        validator=lambda data: parse_qualification_receipt_bytes(
            kind, data, approval_bytes=authority['approval_bytes'],
            expected_root=authority['root']))


def publish_qualification_receipt(root, kind, receipt_bytes, *, lock):
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    kind = _validate_qualification_kind(kind)
    if not isinstance(receipt_bytes, (bytes, bytearray)):
        raise ValidationError('qualification_bytes_invalid')
    receipt_bytes = bytes(receipt_bytes)
    authority = load_campaign_authority(root)
    if authority.get('empty') or not authority.get('approved'):
        raise AuthorityCorruption('campaign_authority_missing')
    parse_qualification_receipt_bytes(
        kind, receipt_bytes, approval_bytes=authority['approval_bytes'],
        expected_root=root)
    namespace = _ensure_authority_namespace(root, 'qualification')
    path = os.path.join(namespace, content_addressed_name(kind, receipt_bytes))
    rec = publish_immutable_authority_file(path, receipt_bytes)
    try:
        back = _validate_qualification_file(path, kind, authority)
    except EvidenceError as e:
        raise _authority_publication_revalidation_failure(path, e)
    return {'kind': kind, 'path': path,
            'sha256': rec['sha256'], 'parsed': back['parsed']}


def _qualification_applicability_key(kind, record):
    return (
        kind,
        record['campaign_id'],
        record['campaign_root'],
        record['approval_sha256'],
        record['candidate_fingerprint_sha256'],
        record['source_bundle_sha256'],
        record['exe_ord_sha256'],
        record['exe_sym_sha256'],
        record['host_identity'],
        record['perf_identity'],
        record['perf_version'],
        record['perf_event'],
        record['perf_frequency'],
        record['command_b64'],
    )


def _require_qualification_expectation(value, label):
    if not isinstance(value, str) or not value:
        raise ValidationError('qualification_expectation_invalid', label)
    _check_value(value, label)
    return value


def validate_qualification_gate(root, kind, *, qualification_sha256,
                                expected_host_identity,
                                expected_perf_identity,
                                expected_perf_version,
                                expected_perf_event,
                                expected_perf_frequency,
                                expected_command_argv):
    try:
        kind = _validate_qualification_kind(kind)
        root = canonical_root_string(root, must_exist=True)
        require_hex64(qualification_sha256, 'qualification digest')
        expected_host_identity = _require_qualification_expectation(
            expected_host_identity, 'expected_host_identity')
        expected_perf_identity = _require_qualification_expectation(
            expected_perf_identity, 'expected_perf_identity')
        expected_perf_version = _require_qualification_expectation(
            expected_perf_version, 'expected_perf_version')
        expected_perf_event = _require_qualification_expectation(
            expected_perf_event, 'expected_perf_event')
        expected_perf_frequency = _require_qualification_expectation(
            expected_perf_frequency, 'expected_perf_frequency')
        expected_command_b64 = encode_command_argv(expected_command_argv)
        authority = load_campaign_authority(root)
        if authority.get('empty') or not authority.get('approved'):
            raise AuthorityCorruption('campaign_authority_missing')
        qual_dir = os.path.join(root, 'qualification')
        lst = _lstat_optional(qual_dir, label='qualification namespace')
        if lst is None:
            raise ValidationError('qualification_missing')
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
            raise AuthorityCorruption('qualification_namespace_unsupported')
        try:
            names = sorted(os.listdir(qual_dir))
        except OSError as e:
            raise IndeterminateError('qualification_namespace_unreadable',
                                     str(e))
        same_kind = {}
        for name in names:
            path = os.path.join(qual_dir, name)
            if CONTENT_ADDRESSED_PATTERNS[kind].fullmatch(name):
                rec = _validate_qualification_file(path, kind, authority)
                same_kind[rec['sha256']] = (rec, path)
            elif any(CONTENT_ADDRESSED_PATTERNS[other].fullmatch(name)
                     for other in QUALIFICATION_KINDS if other != kind):
                continue
            else:
                raise AuthorityCorruption(
                    'qualification_record_unidentifiable', name)
        if qualification_sha256 not in same_kind:
            raise ValidationError('qualification_missing',
                                  qualification_sha256)
        approval = authority['approval']
        expected_record = {
            'campaign_id': approval['campaign_id'],
            'campaign_root': root,
            'approval_sha256': approval['sha256'],
            'candidate_fingerprint_sha256':
                approval['candidate_fingerprint_sha256'],
            'source_bundle_sha256': approval['source_bundle_sha256'],
            'exe_ord_sha256': approval['exe_ord_sha256'],
            'exe_sym_sha256': approval['exe_sym_sha256'],
            'host_identity': expected_host_identity,
            'perf_identity': expected_perf_identity,
            'perf_version': expected_perf_version,
            'perf_event': expected_perf_event,
            'perf_frequency': expected_perf_frequency,
            'command_b64': expected_command_b64,
        }
        expected_key = _qualification_applicability_key(
            kind, expected_record)
        applicable = []
        for sha, (rec, path) in sorted(same_kind.items()):
            parsed = rec['parsed']
            if _qualification_applicability_key(kind, parsed) == expected_key:
                applicable.append((sha, parsed, path))
        if not applicable:
            raise ValidationError('qualification_applicability_mismatch')
        named = next((item for item in applicable
                      if item[0] == qualification_sha256), None)
        if named is None:
            raise ValidationError('qualification_applicability_mismatch',
                                  qualification_sha256)
        outcomes = {item[1]['outcome'] for item in applicable}
        if outcomes != {'success'}:
            if len(outcomes) > 1:
                raise ValidationError('qualification_outcome_conflict',
                                      repr(sorted(outcomes)))
            if 'failed' in outcomes:
                raise ValidationError('qualification_failed')
            raise ValidationError('qualification_incomplete')
        return {'ok': True, 'kind': kind, 'path': named[2],
                'sha256': named[0], 'parsed': named[1],
                'applicable_sha256s': sorted(item[0] for item in applicable)}
    except EvidenceError as e:
        kind_label = (kind if isinstance(kind, str)
                      else 'type=' + type(kind).__name__)
        digest_label = (qualification_sha256
                        if isinstance(qualification_sha256, str)
                        else 'type=' + type(qualification_sha256).__name__)
        raise AuthorityCorruption(
            'qualification_gate_refused',
            f'{kind_label} gate refused: {e.code}',
            details={'kind': kind_label, 'cause_code': e.code,
                     'qualification_sha256': digest_label})


# ---------------------------------------------------------------------------
# Task 5: deterministic read-only reconstruction and admission policy
# ---------------------------------------------------------------------------

KNOWN_ROOT_ENTRIES = frozenset({
    'writer.lock', 'candidate', 'preregistration.txt', 'RELEASE_APPROVED',
    'authorizations', 'decisions', 'qualification', 'inventories',
})


def _error_summary(error, scope, detail=None):
    record = {
        'code': getattr(error, 'code', 'error'),
        'kind': getattr(error, 'kind', 'operational'),
        'scope': scope,
    }
    if detail is not None:
        record['detail'] = detail
    return record


def _conflict_record(code, scope, detail=None, kind='conflict'):
    record = {'code': code, 'kind': kind, 'scope': scope}
    if detail is not None:
        record['detail'] = detail
    return record


def _sorted_unique_records(records):
    seen = {}
    for record in records:
        key = (record.get('code'), record.get('kind'),
               record.get('scope'), record.get('detail'))
        seen[key] = record
    return [seen[key] for key in sorted(seen)]


def _raw_result_observation_for(raw_result_observations, seq_id, attempt_id):
    if raw_result_observations is None:
        return None
    if not isinstance(raw_result_observations, dict):
        raise ValidationError('raw_result_observations_invalid')
    rel = f'capture-{seq_id}/{attempt_id}'
    value = raw_result_observations.get(rel)
    if value is None:
        value = raw_result_observations.get((seq_id, attempt_id))
    return value


def _enumerate_content_namespace(root, name, kind, *, authority=None,
                                 validator=None):
    results = []
    errors = []
    path = os.path.join(root, name)
    try:
        lst = _lstat_optional(path, label=f'{name} namespace')
    except EvidenceError as e:
        errors.append(_error_summary(e, name))
        return results, errors
    if lst is None:
        return results, errors
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode):
        errors.append(_error_summary(
            AuthorityCorruption('authority_namespace_unsupported', path),
            name))
        return results, errors
    try:
        names = sorted(os.listdir(path))
    except OSError as e:
        errors.append(_error_summary(
            IndeterminateError('authority_namespace_unreadable', str(e)),
            name))
        return results, errors
    approval_bytes = authority['approval_bytes'] if authority else None
    for entry_name in names:
        entry_path = os.path.join(path, entry_name)
        if not CONTENT_ADDRESSED_PATTERNS[kind].fullmatch(entry_name):
            errors.append(_error_summary(
                AuthorityCorruption('authority_namespace_unexpected_file',
                                    entry_name), name, entry_name))
            continue
        try:
            rec = validate_content_addressed_file(
                entry_path, kind, approval_bytes=approval_bytes,
                expected_root=root, validator=validator)
            results.append((entry_name, entry_path, rec))
        except EvidenceError as e:
            errors.append(_error_summary(e, name, entry_name))
    return results, errors


def _observe_attempt_reconstruction(root, authority, approved, seq_id,
                                    attempt_id, raw_result_observations):
    raw_obs = _raw_result_observation_for(
        raw_result_observations, seq_id, attempt_id)
    attempt_dir = os.path.join(root, f'capture-{seq_id}', attempt_id)
    st = classify_attempt_structural_state(attempt_dir)
    record = {
        'seq_id': seq_id,
        'attempt_id': attempt_id,
        'attempt_num': parse_attempt_id(attempt_id),
        'relative_path': f'capture-{seq_id}/{attempt_id}',
        'attempt_dir': attempt_dir,
        'state': st['state'],
        'structurally_complete': False,
        'identity_valid': False,
        'conflicts': [],
    }
    scope = f'attempt:{seq_id}/{attempt_id}'
    state = st['state']
    if state == 'indeterminate':
        record['conflicts'].append(_error_summary(
            IndeterminateError(st.get('reason') or 'prior_attempt_indeterminate'),
            scope))
        return record
    if state in ('structurally_invalid', 'unsupported_object',
                 'corrupt_identity', 'structurally_incomplete_or_invalid'):
        record['conflicts'].append(_error_summary(
            AuthorityCorruption('attempt_' + state, st.get('reason', '')),
            scope))
        return record
    if state == 'structurally_complete':
        record.update({
            'structurally_complete': True,
            'identity_valid': True,
            'scientifically_valid': st['scientifically_valid'],
            'validation_status': st['validation_status'],
            'outcome_class': st['outcome_class'],
            'identity_sha256': st['identity_sha256'],
            'manifest_sha256': st['manifest_sha256'],
            'predecessor_binding': st['identity']['predecessor_binding'],
            'replacement_decision_sha256':
                st['identity']['replacement_decision_sha256'],
        })
        if approved:
            try:
                validate_attempt_campaign_binding(
                    st['identity'], st['manifest'], authority)
            except EvidenceError as e:
                record['conflicts'].append(_error_summary(e, scope))
                record['campaign_binding_valid'] = False
        return record
    if state in ('identity_present_manifest_missing',
                 'reserved_identity_missing'):
        identity = st.get('identity')
        record.update({
            'structurally_complete': False,
            'identity_valid': identity is not None,
            'scientifically_valid': False,
            'scientifically_valid_visible': False,
        })
        if identity is not None:
            record.update({
                'identity_sha256': st['identity_sha256'],
                'predecessor_binding': identity['predecessor_binding'],
                'replacement_decision_sha256':
                    identity['replacement_decision_sha256'],
            })
            if approved:
                try:
                    validate_attempt_campaign_binding(identity, None, authority)
                except EvidenceError as e:
                    record['conflicts'].append(_error_summary(e, scope))
                    record['campaign_binding_valid'] = False
        if approved:
            try:
                parsed_obs = validate_raw_result_observation(raw_obs)
                if parsed_obs['seq_id'] != seq_id or \
                        parsed_obs['attempt_id'] != attempt_id:
                    raise ValidationError(
                        'raw_result_observation_attempt_mismatch')
                if parsed_obs['determination'] == 'indeterminate':
                    raise IndeterminateError(
                        'raw_result_observation_indeterminate',
                        f'{seq_id}/{attempt_id}')
                _load_and_validate_inventory(
                    root, authority, parsed_obs['inventory_sha256'],
                    seq_id, attempt_id)
                record['raw_result_observation'] = parsed_obs
                record['raw_result_determination'] = (
                    parsed_obs['determination'])
                record['raw_result_inventory_sha256'] = (
                    parsed_obs['inventory_sha256'])
                if parsed_obs['determination'] == 'valid_visible_result':
                    record['state'] = 'incomplete_publication_with_valid_result'
                    record['scientifically_valid_visible'] = True
            except EvidenceError as e:
                record['conflicts'].append(_error_summary(e, scope))
                record['raw_result_validation_refused'] = True
        return record
    if state == 'incomplete_publication_with_valid_result':
        record.update({
            'structurally_complete': False,
            'identity_valid': True,
            'scientifically_valid': False,
            'scientifically_valid_visible': True,
        })
        return record
    return record


def _analyze_capture_cell(seq_id, attempts, valid_decisions):
    cell = {
        'seq_id': seq_id,
        'attempts': attempts,
        'state': 'empty',
        'accepted_attempt': None,
        'outcome_class': None,
        'decision_grade': False,
        'conflicts': [],
        'chain': [],
        'relied_attempts': [],
        'relied_decisions': [],
        'pending_replacement': None,
        'terminal_decision_sha256': None,
    }
    if not attempts:
        return cell
    for attempt in attempts:
        if attempt.get('conflicts'):
            cell['conflicts'].extend(attempt['conflicts'])
    by_id = {a['attempt_id']: a for a in attempts}
    decisions_by_prior = {}
    target_to_decision = {}
    for decision in valid_decisions:
        parsed = decision['parsed']
        if parsed['seq_id'] != seq_id:
            continue
        decisions_by_prior.setdefault(parsed['prior_attempt_id'], []).append(
            decision)
        if parsed['decision_kind'] == 'replace':
            target_to_decision.setdefault(
                parsed['replacement_attempt_id'], []).append(decision)
    roots = [a for a in attempts if a['attempt_id'] not in target_to_decision]
    if not roots:
        cell['state'] = 'conflict'
        cell['conflicts'].append(_conflict_record(
            'cell_attempt_chain_root_missing', f'cell:{seq_id}'))
        return cell
    if len(roots) > 1:
        valid_roots = [r for r in roots
                       if r.get('structurally_complete') and
                       r.get('scientifically_valid')]
        cell['state'] = 'conflict'
        cell['conflicts'].append(_conflict_record(
            'duplicate_valid_success' if len(valid_roots) > 1
            else 'unsupported_attempt_history', f'cell:{seq_id}'))
        return cell
    current = roots[0]
    visited = set()
    chain_records = []
    chain_decisions = []
    while True:
        if current['attempt_id'] in visited:
            cell['state'] = 'conflict'
            cell['conflicts'].append(_conflict_record(
                'attempt_chain_cycle', f'cell:{seq_id}'))
            return cell
        visited.add(current['attempt_id'])
        chain_records.append(current)
        outgoing = decisions_by_prior.get(current['attempt_id'], [])
        if len(outgoing) > 1:
            cell['state'] = 'conflict'
            cell['conflicts'].append(_conflict_record(
                'conflicting_decisions', f'cell:{seq_id}'))
            return cell
        if not outgoing:
            is_replacement_attempt = len(chain_records) > 1
            if current.get('structurally_complete'):
                if current.get('scientifically_valid'):
                    cell['state'] = 'valid'
                    cell['accepted_attempt'] = current['attempt_id']
                    cell['accepted_record'] = current
                    cell['outcome_class'] = current.get('outcome_class')
                    cell['decision_grade'] = (
                        current.get('outcome_class') == 'decision_grade')
                else:
                    cell['state'] = 'complete_invalid'
            elif current['state'] == 'incomplete_publication_with_valid_result':
                cell['state'] = 'incomplete_publication_with_valid_result'
                if is_replacement_attempt:
                    cell['interrupted_replacement'] = True
            elif current['state'] == 'reserved_identity_missing':
                cell['state'] = 'interrupted_replacement' \
                    if is_replacement_attempt else 'incomplete_reservation'
                if is_replacement_attempt:
                    cell['conflicts'].append(_conflict_record(
                        'interrupted_replacement_requires_new_decision',
                        f'cell:{seq_id}', current['attempt_id']))
            elif current['state'] == 'identity_present_manifest_missing':
                cell['state'] = 'interrupted_replacement' \
                    if is_replacement_attempt else 'incomplete'
                if is_replacement_attempt:
                    cell['conflicts'].append(_conflict_record(
                        'interrupted_replacement_requires_new_decision',
                        f'cell:{seq_id}', current['attempt_id']))
            else:
                cell['state'] = 'invalid_attempt_evidence'
            cell['chain'] = [a['attempt_id'] for a in chain_records]
            cell['relied_attempts'] = chain_records
            cell['relied_decisions'] = chain_decisions
            break
        decision = outgoing[0]
        parsed = decision['parsed']
        chain_decisions.append(decision)
        if parsed['decision_kind'] == 'exclude_only':
            cell['terminal_decision_sha256'] = decision['sha256']
            cell['chain'] = [a['attempt_id'] for a in chain_records]
            cell['relied_attempts'] = chain_records
            cell['relied_decisions'] = chain_decisions
            if len(attempts) > 1:
                cell['state'] = 'conflict'
                cell['conflicts'].append(_conflict_record(
                    'exclusion_only_terminal_evidence_conflict',
                    f'cell:{seq_id}'))
            else:
                cell['state'] = 'excluded_only_terminal'
            break
        next_id = parsed['replacement_attempt_id']
        next_attempt = by_id.get(next_id)
        if next_attempt is None:
            cell['state'] = 'pending_replacement'
            cell['chain'] = [a['attempt_id'] for a in chain_records]
            cell['relied_attempts'] = chain_records
            cell['relied_decisions'] = chain_decisions
            cell['pending_replacement'] = {
                'prior_attempt_id': current['attempt_id'],
                'attempt_id': next_id,
                'decision': decision,
                'prior_record': current,
            }
            break
        if next_attempt.get('identity_valid') and \
                next_attempt.get('replacement_decision_sha256') != \
                decision['sha256']:
            cell['state'] = 'conflict'
            cell['chain'] = [a['attempt_id'] for a in chain_records] + [next_id]
            cell['conflicts'].append(_conflict_record(
                'replacement_attempt_decision_mismatch', f'cell:{seq_id}',
                next_id))
            break
        current = next_attempt
    unlinked = [a for a in attempts
                if a['attempt_id'] not in cell['chain']]
    if unlinked:
        if cell['state'] == 'excluded_only_terminal':
            cell['state'] = 'conflict'
        else:
            cell['state'] = 'conflict'
        valid_unlinked = [a for a in unlinked
                          if a.get('structurally_complete') and
                          a.get('scientifically_valid')]
        code = 'duplicate_valid_success' if valid_unlinked \
            else 'unexpected_attempt_history'
        cell['conflicts'].append(_conflict_record(code, f'cell:{seq_id}'))
        # A blocked cell never exposes an accepted attempt.
        cell['accepted_attempt'] = None
        for key in ('accepted_record', 'outcome_class', 'decision_grade'):
            cell.pop(key, None)
        cell['decision_grade'] = False
    return cell


def _failed_assessment(root, mode, errors):
    return {
        'root': root,
        'mode': mode,
        'state': 'conflict' if any(
            e['kind'] in ('conflict', 'refused') for e in errors)
            else 'indeterminate',
        'campaign_approved': False,
        'authority_errors': _sorted_unique_records(errors),
        'conflicts': _sorted_unique_records(errors),
        'cells': {},
        'contiguous_prefix': [],
        'contiguous_prefix_end': None,
        'first_unresolved_cell': None,
        'next_admissible_capture': None,
        'authorized_replacement_admission': None,
        'post_gap_conflict': False,
        'predecessor_status': None,
        'terminal': None,
        'exclusion_only_terminal': False,
        'relied_evidence': {
            'attempts': [], 'decisions': [], 'authorizations': [],
            'inventories': [], 'incomplete_attempts': [],
        },
    }


def _collect_authority_records(root, authority, approved,
                               raw_result_observations, authority_errors):
    auths = {}
    decisions = {}
    inventories = {}
    if authority is None:
        return auths, decisions, inventories
    auth_results, auth_errors = _enumerate_content_namespace(
        root, 'authorizations', 'authorization', authority=authority)
    authority_errors.extend(auth_errors)
    for fname, fpath, rec in auth_results:
        auths[rec['sha256']] = {
            'name': fname, 'path': fpath, 'bytes': rec['bytes'],
            'sha256': rec['sha256'], 'parsed': rec['parsed'],
            'policy_valid': True,
        }
    if approved:
        for sha, entry in sorted(auths.items()):
            parsed = entry['parsed']
            try:
                raw_obs = _raw_result_observation_for(
                    raw_result_observations, parsed['seq_id'],
                    parsed['prior_attempt_id'])
                _validate_authorization_policy_against_authority(
                    authority, entry['bytes'],
                    raw_result_observation=raw_obs,
                    require_replacement_absent=False)
            except EvidenceError as e:
                entry['policy_valid'] = False
                authority_errors.append(_error_summary(
                    e, f'authorization:{sha}', parsed['seq_id']))

    inv_results, inv_errors = _enumerate_content_namespace(
        root, 'inventories', 'partial-inventory',
        authority=authority, validator=parse_partial_inventory_bytes)
    authority_errors.extend(inv_errors)
    for fname, fpath, rec in inv_results:
        parsed = rec['parsed']
        inventories[rec['sha256']] = {
            'name': fname, 'path': fpath, 'bytes': rec['bytes'],
            'sha256': rec['sha256'], 'parsed': parsed,
        }
        if approved and (
                parsed['campaign_id'] !=
                authority['approval']['campaign_id'] or
                parsed['campaign_root'] != root):
            authority_errors.append(_error_summary(
                AuthorityCorruption('inventory_campaign_mismatch'),
                f'inventory:{rec["sha256"]}'))

    def decision_schema_validator(data):
        return parse_decision_bytes(
            data,
            approval_bytes=authority['approval_bytes'] if approved else None,
            expected_root=root)

    dec_results, dec_errors = _enumerate_content_namespace(
        root, 'decisions', 'decision', authority=authority,
        validator=decision_schema_validator)
    authority_errors.extend(dec_errors)
    for fname, fpath, rec in dec_results:
        decisions[rec['sha256']] = {
            'name': fname, 'path': fpath, 'bytes': rec['bytes'],
            'sha256': rec['sha256'], 'parsed': rec['parsed'],
            'valid': True,
        }
    for sha, entry in sorted(decisions.items()):
        parsed = entry['parsed']
        scope = f'decision:{sha}'
        auth_entry = auths.get(parsed['authorization_sha256'])
        if auth_entry is None:
            entry['valid'] = False
            authority_errors.append(_error_summary(
                AuthorityCorruption('decision_authorization_missing',
                                    parsed['authorization_sha256']),
                scope))
            continue
        try:
            rebuilt = parse_decision_bytes(
                entry['bytes'],
                approval_bytes=authority['approval_bytes']
                if approved else None,
                authorization_bytes=auth_entry['bytes'],
                expected_root=root, require_authorization=True)
            entry['parsed'] = rebuilt
            if approved:
                if not auth_entry.get('policy_valid', False):
                    entry['valid'] = False
                raw_obs = _raw_result_observation_for(
                    raw_result_observations, rebuilt['seq_id'],
                    rebuilt['prior_attempt_id'])
                entry['prior_evidence'] = validate_prior_and_criterion(
                    root, authority, seq_id=rebuilt['seq_id'],
                    cell_sha256=rebuilt['cell_sha256'],
                    prior_attempt_id=rebuilt['prior_attempt_id'],
                    prior_evidence_binding=rebuilt['prior_evidence_binding'],
                    reason_code=rebuilt['reason_code'],
                    raw_result_observation=raw_obs)
        except EvidenceError as e:
            entry['valid'] = False
            authority_errors.append(_error_summary(e, scope))

    grouped = {
        'authorization_reused': {},
        'conflicting_decisions': {},
        'conflicting_replacement_decisions': {},
    }
    for sha, entry in sorted(decisions.items()):
        if not entry.get('valid', False):
            continue
        parsed = entry['parsed']
        grouped['authorization_reused'].setdefault(
            parsed['authorization_sha256'], []).append(sha)
        grouped['conflicting_decisions'].setdefault(
            (parsed['seq_id'], parsed['prior_attempt_id']), []).append(sha)
        if parsed['decision_kind'] == 'replace':
            grouped['conflicting_replacement_decisions'].setdefault(
                (parsed['seq_id'], parsed['replacement_attempt_id']),
                []).append(sha)
    for code, groups in grouped.items():
        for key, shas in sorted(groups.items(), key=lambda kv: repr(kv[0])):
            if len(shas) > 1:
                authority_errors.append(_conflict_record(
                    code, 'decisions', repr(key)))
                for sha in shas:
                    decisions[sha]['valid'] = False
    return auths, decisions, inventories


def _collect_capture_attempts(root, authority, approved, capture_names,
                              raw_result_observations, authority_errors,
                              cell_conflicts):
    attempts_by_seq = {}
    for seq_id, name in capture_names:
        seq_num = int(seq_id, 10)
        if approved and seq_num > authority['prereg']['approved_prefix_end']:
            authority_errors.append(_conflict_record(
                'unauthorized_evidence_beyond_approved_prefix',
                f'cell:{seq_id}', name))
        capture_dir = os.path.join(root, name)
        try:
            cap_lst = os.lstat(capture_dir)
        except OSError as e:
            authority_errors.append(_error_summary(
                IndeterminateError('capture_namespace_inspection_failed',
                                   str(e)), f'cell:{seq_id}'))
            continue
        if stat.S_ISLNK(cap_lst.st_mode) or not stat.S_ISDIR(cap_lst.st_mode):
            authority_errors.append(_error_summary(
                AuthorityCorruption('capture_namespace_unsupported', name),
                f'cell:{seq_id}'))
            continue
        try:
            entry_names = sorted(os.listdir(capture_dir))
        except OSError as e:
            authority_errors.append(_error_summary(
                IndeterminateError('capture_namespace_unreadable', str(e)),
                f'cell:{seq_id}'))
            continue
        if not entry_names:
            cell_conflicts.append(_conflict_record(
                'capture_namespace_empty', f'cell:{seq_id}'))
        cell_attempts = []
        for entry_name in entry_names:
            attempt_path = os.path.join(capture_dir, entry_name)
            if not ATTEMPT_ID_RE.fullmatch(entry_name):
                authority_errors.append(_conflict_record(
                    'capture_unexpected_object', f'cell:{seq_id}', entry_name))
                continue
            try:
                att_lst = os.lstat(attempt_path)
            except OSError as e:
                authority_errors.append(_error_summary(
                    IndeterminateError('attempt_inspection_failed', str(e)),
                    f'attempt:{seq_id}/{entry_name}'))
                continue
            if stat.S_ISLNK(att_lst.st_mode) or \
                    not stat.S_ISDIR(att_lst.st_mode):
                authority_errors.append(_error_summary(
                    AuthorityCorruption('attempt_dir_unsupported',
                                        attempt_path),
                    f'attempt:{seq_id}/{entry_name}'))
                continue
            cell_attempts.append(_observe_attempt_reconstruction(
                root, authority, approved, seq_id, entry_name,
                raw_result_observations))
        cell_attempts.sort(key=lambda a: a['attempt_num'])
        attempts_by_seq[seq_id] = cell_attempts
    return attempts_by_seq


def _derive_relied_evidence(contiguous_prefix, cells,
                            authorized_replacement=None):
    decision_shas = set()
    auth_shas = set()
    inventory_shas = set()
    incomplete_refs = {}
    attempt_refs = {}
    cell_ids = list(contiguous_prefix)
    if authorized_replacement is not None:
        sid = authorized_replacement['seq_id']
        if sid not in cell_ids and sid in cells:
            cell_ids.append(sid)
    for sid in cell_ids:
        cell = cells[sid]
        for attempt in cell.get('relied_attempts', []):
            if attempt.get('structurally_complete'):
                attempt_refs[(sid, attempt['attempt_id'])] = {
                    'seq_id': sid, 'attempt_id': attempt['attempt_id'],
                    'manifest_sha256': attempt.get('manifest_sha256'),
                    'identity_sha256': attempt.get('identity_sha256'),
                }
        for decision in cell.get('relied_decisions', []):
            decision_shas.add(decision['sha256'])
            auth_shas.add(decision['parsed']['authorization_sha256'])
            prior = decision.get('prior_evidence')
            if prior is None:
                continue
            if prior['kind'] == 'incomplete_inventory':
                inventory_shas.add(prior['inventory_sha256'])
                incomplete_refs[prior['inventory_sha256']] = {
                    'seq_id': sid,
                    'attempt_id': decision['parsed']['prior_attempt_id'],
                }
            elif prior.get('manifest_sha256'):
                attempt_refs[(sid, decision['parsed']['prior_attempt_id'])] = {
                    'seq_id': sid,
                    'attempt_id': decision['parsed']['prior_attempt_id'],
                    'manifest_sha256': prior['manifest_sha256'],
                    'identity_sha256': prior.get('identity_sha256'),
                }
    if authorized_replacement is not None:
        decision_shas.add(authorized_replacement['decision_sha256'])
        auth_shas.add(authorized_replacement['authorization_sha256'])
        sid = authorized_replacement['seq_id']
        prior_attempt_id = authorized_replacement['prior_attempt_id']
        if authorized_replacement['prior_evidence_kind'] == \
                'incomplete_inventory':
            sha = authorized_replacement['prior_inventory_sha256']
            inventory_shas.add(sha)
            incomplete_refs[sha] = {'seq_id': sid,
                                    'attempt_id': prior_attempt_id}
        elif authorized_replacement['prior_evidence_kind'] == \
                'complete_manifest':
            attempt_refs[(sid, prior_attempt_id)] = {
                'seq_id': sid,
                'attempt_id': prior_attempt_id,
                'manifest_sha256':
                    authorized_replacement.get('prior_manifest_sha256'),
                'identity_sha256':
                    authorized_replacement.get('prior_identity_sha256'),
            }
    return {
        'attempts': [attempt_refs[k] for k in sorted(attempt_refs)],
        'decisions': sorted(decision_shas),
        'authorizations': sorted(auth_shas),
        'inventories': sorted(inventory_shas),
        'incomplete_attempts': [
            {'inventory_sha256': sha, **incomplete_refs[sha]}
            for sha in sorted(incomplete_refs)
        ],
    }


def _reconstruct_campaign_locked(root, lock, raw_result_observations=None):
    mode = lock.mode
    authority_errors = []
    cell_conflicts = []
    authority = None
    try:
        authority = load_campaign_authority(root)
    except EvidenceError as e:
        authority_errors.append(_error_summary(e, 'campaign_authority'))
    approved = bool(authority and authority.get('approved'))
    try:
        root_names = sorted(os.listdir(root))
    except OSError as e:
        authority_errors.append(_error_summary(
            IndeterminateError('campaign_root_enumeration_failed', str(e)),
            'root'))
        return _failed_assessment(root, mode, authority_errors)
    capture_names = []
    for name in root_names:
        if name in KNOWN_ROOT_ENTRIES:
            continue
        if name.startswith('capture-') and \
                validate_seq_id(name[len('capture-'):]):
            capture_names.append((name[len('capture-'):], name))
            continue
        authority_errors.append(_error_summary(
            AuthorityCorruption('unsupported_root_object', name), 'root',
            name))

    # Qualification corruption is gate-local and never blocks prefix-42
    # reconstruction; reconstruction does not inspect the qualification namespace.
    for namespace in ('authorizations', 'decisions', 'inventories'):
        if namespace in root_names:
            lst = _lstat_optional(os.path.join(root, namespace),
                                  label=namespace)
            if lst is not None and (
                    stat.S_ISLNK(lst.st_mode) or not stat.S_ISDIR(lst.st_mode)):
                authority_errors.append(_error_summary(
                    AuthorityCorruption('authority_namespace_unsupported',
                                        namespace), namespace))

    if authority and authority.get('empty'):
        has_evidence = any(
            name in ('authorizations', 'decisions', 'inventories',
                     'qualification')
            for name in root_names) or bool(capture_names)
        if has_evidence:
            authority_errors.append(_error_summary(
                AuthorityCorruption('campaign_authority_missing'),
                'campaign_authority'))

    auths, decisions, inventories = _collect_authority_records(
        root, authority, approved, raw_result_observations, authority_errors)
    attempts_by_seq = _collect_capture_attempts(
        root, authority, approved, capture_names, raw_result_observations,
        authority_errors, cell_conflicts)

    valid_decisions = [entry for sha, entry in sorted(decisions.items())
                       if entry.get('valid', False)]
    for cell_attempts in attempts_by_seq.values():
        for attempt in cell_attempts:
            if attempt['conflicts']:
                cell_conflicts.extend(attempt['conflicts'])
            rsha = attempt.get('replacement_decision_sha256')
            if rsha and rsha != 'none':
                scope = f'attempt:{attempt["seq_id"]}/{attempt["attempt_id"]}'
                dec = decisions.get(rsha)
                if dec is None or not dec.get('valid', False):
                    cell_conflicts.append(_conflict_record(
                        'attempt_replacement_decision_missing', scope,
                        rsha))
                else:
                    parsed = dec['parsed']
                    if parsed['decision_kind'] != 'replace' or \
                            parsed['seq_id'] != attempt['seq_id'] or \
                            parsed['replacement_attempt_id'] != \
                            attempt['attempt_id']:
                        cell_conflicts.append(_conflict_record(
                            'attempt_replacement_decision_mismatch', scope,
                            rsha))

    prefix_end = authority['prereg']['approved_prefix_end'] \
        if approved else 42
    cells = {}
    for seq_num in range(1, 51):
        sid = canonical_seq_id(seq_num)
        if sid in attempts_by_seq:
            cells[sid] = _analyze_capture_cell(
                sid, attempts_by_seq[sid], valid_decisions)
        elif seq_num <= prefix_end:
            cells[sid] = _analyze_capture_cell(sid, [], valid_decisions)
        else:
            continue
    for cell in cells.values():
        cell_conflicts.extend(cell['conflicts'])

    contiguous_prefix = []
    accepted_records = {}
    first_unresolved = None
    predecessor_status = None
    if approved and not authority_errors:
        for seq_num in range(1, prefix_end + 1):
            sid = canonical_seq_id(seq_num)
            cell = cells[sid]
            if cell['state'] != 'valid' or cell['conflicts'] or \
                    cell.get('accepted_record') is None:
                first_unresolved = sid
                break
            record = cell['accepted_record']
            if sid == '01':
                if record.get('predecessor_binding') != 'none':
                    cell_conflicts.append(_conflict_record(
                        'predecessor_mismatch', f'cell:{sid}'))
                    cell['state'] = 'conflict'
                    first_unresolved = sid
                    predecessor_status = 'predecessor_mismatch'
                    break
            else:
                prev_sid = canonical_seq_id(seq_num - 1)
                prev_record = cells[prev_sid].get('accepted_record')
                expected = compute_predecessor_binding(
                    prev_sid, prev_record['attempt_id'],
                    prev_record['identity_sha256'],
                    prev_record['manifest_sha256'])
                actual = record.get('predecessor_binding')
                if actual != expected:
                    code = 'predecessor_mismatch'
                    for other in cells[prev_sid]['attempts']:
                        if other.get('identity_sha256') and \
                                other.get('manifest_sha256') and \
                                compute_predecessor_binding(
                                    prev_sid, other['attempt_id'],
                                    other['identity_sha256'],
                                    other['manifest_sha256']) == actual:
                            code = 'predecessor_changed'
                            break
                    cell_conflicts.append(_conflict_record(code, f'cell:{sid}'))
                    cell['state'] = 'conflict'
                    first_unresolved = sid
                    predecessor_status = code
                    break
            contiguous_prefix.append(sid)
            accepted_records[sid] = record
        # Detect immutable successors whose predecessor was later excluded,
        # replaced or invalidated even when an earlier cell already blocks
        # contiguous progress.
        for seq_num in range(2, 51):
            sid = canonical_seq_id(seq_num)
            cell = cells.get(sid)
            if cell is None or sid in contiguous_prefix:
                continue
            record = cell.get('accepted_record')
            if record is None:
                continue
            prev_sid = canonical_seq_id(seq_num - 1)
            prev_cell = cells.get(prev_sid)
            if prev_cell is None:
                continue
            actual = record.get('predecessor_binding')
            for other in prev_cell.get('attempts', []):
                if other['attempt_id'] == (
                        prev_cell.get('accepted_attempt') or ''):
                    continue
                if other.get('identity_sha256') and \
                        other.get('manifest_sha256') and \
                        compute_predecessor_binding(
                            prev_sid, other['attempt_id'],
                            other['identity_sha256'],
                            other['manifest_sha256']) == actual:
                    cell_conflicts.append(_conflict_record(
                        'predecessor_changed', f'cell:{sid}'))
                    predecessor_status = 'predecessor_changed'
                    break
    post_gap_conflict = False
    if first_unresolved is not None:
        first_num = int(first_unresolved, 10)
        for seq_num in range(first_num + 1, 51):
            sid = canonical_seq_id(seq_num)
            cell = cells.get(sid)
            if cell is None:
                continue
            if cell['attempts'] or cell['state'] != 'empty':
                post_gap_conflict = True
                break
        if post_gap_conflict:
            cell_conflicts.append(_conflict_record(
                'post_gap_conflict', f'cell:{first_unresolved}'))

    terminal = None
    if approved and prefix_end == 42 and first_unresolved is None and \
            not authority_errors and not cell_conflicts:
        terminal = {
            'status': 'approved_prefix_complete_structural',
            'readonly_structural_only': True,
            'durability_acknowledged': False,
            'qualification_required': False,
        }
    exclusion_only_terminal = any(
        cell['state'] == 'excluded_only_terminal'
        for cell in cells.values()) and not authority_errors
    authorized_replacement = None
    next_admissible = None
    if not authority_errors and not terminal and not exclusion_only_terminal \
            and not post_gap_conflict and first_unresolved is not None:
        cell = cells[first_unresolved]
        if cell['state'] == 'pending_replacement':
            pending = cell['pending_replacement']
            decision = pending['decision']
            prior_evidence = decision.get('prior_evidence')
            if prior_evidence is None or cell_conflicts:
                authorized_replacement = None
            else:
                authorized_replacement = {
                    'seq_id': first_unresolved,
                    'attempt_id': pending['attempt_id'],
                    'prior_attempt_id': pending['prior_attempt_id'],
                    'decision_sha256': decision['sha256'],
                    'authorization_sha256':
                        decision['parsed']['authorization_sha256'],
                    'prior_evidence_kind': prior_evidence['kind'],
                    'prior_evidence_binding':
                        decision['parsed']['prior_evidence_binding'],
                    'prior_manifest_sha256':
                        prior_evidence.get('manifest_sha256'),
                    'prior_inventory_sha256':
                        prior_evidence.get('inventory_sha256'),
                    'prior_identity_sha256':
                        prior_evidence.get('identity_sha256'),
                }
        elif cell['state'] == 'empty' and not cell['attempts']:
            try:
                _prereg_capture_spec(authority['prereg'], first_unresolved)
                next_admissible = {
                    'seq_id': first_unresolved,
                    'attempt_id': 'attempt-1',
                    'kind': 'ordinary',
                }
            except EvidenceError as e:
                cell_conflicts.append(_error_summary(
                    e, f'cell:{first_unresolved}'))

    relied_evidence = _derive_relied_evidence(contiguous_prefix, cells)

    all_conflicts = list(authority_errors) + list(cell_conflicts)
    if authority_errors:
        # Corrupt/unreadable authority blocks eligibility and derived progress.
        contiguous_prefix = []
        accepted_records = {}
        first_unresolved = None
        next_admissible = None
        authorized_replacement = None
        terminal = None
        exclusion_only_terminal = False
        post_gap_conflict = False
        predecessor_status = None
        relied_evidence = {
            'attempts': [], 'decisions': [], 'authorizations': [],
            'inventories': [], 'incomplete_attempts': [],
        }
    conflicts_sorted = _sorted_unique_records(all_conflicts)
    if any(c['kind'] == 'conflict' for c in conflicts_sorted):
        state = 'conflict'
    elif any(c['kind'] == 'indeterminate' for c in conflicts_sorted):
        state = 'indeterminate'
    elif conflicts_sorted:
        state = 'conflict'
    else:
        state = 'ok'
    return {
        'root': root,
        'mode': mode,
        'state': state,
        'campaign_approved': approved,
        'authority_errors': _sorted_unique_records(authority_errors),
        'conflicts': conflicts_sorted,
        'cells': cells,
        'contiguous_prefix': contiguous_prefix,
        'contiguous_prefix_end': (
            contiguous_prefix[-1] if contiguous_prefix else None),
        'first_unresolved_cell': first_unresolved,
        'next_admissible_capture': next_admissible,
        'authorized_replacement_admission': authorized_replacement,
        'post_gap_conflict': post_gap_conflict,
        'predecessor_status': predecessor_status,
        'terminal': terminal,
        'exclusion_only_terminal': exclusion_only_terminal,
        'relied_evidence': relied_evidence,
    }


def reconstruct_campaign(root, lock, *, raw_result_observations=None):
    """Authoritative read-only reconstruction under an established campaign lock."""
    root = _require_campaign_lock(
        root, lock, allowed_modes=('exclusive', 'shared'))
    return _reconstruct_campaign_locked(
        root, lock, raw_result_observations=raw_result_observations)


def _reestablish_relied_evidence(root, authority, relied):
    rels = {
        'candidate/source-bundle.txt':
            authority['candidate']['source_bundle_sha256'],
        'candidate/fingerprint.txt':
            authority['candidate']['fingerprint_sha256'],
        'preregistration.txt': authority['prereg_sha256'],
        'RELEASE_APPROVED': authority['approval_sha256'],
    }
    for sha in relied.get('decisions', []):
        rels[f'decisions/decision-{sha}.txt'] = sha
    for sha in relied.get('authorizations', []):
        rels[f'authorizations/authorization-{sha}.txt'] = sha
    for sha in relied.get('inventories', []):
        rels[f'inventories/partial-inventory-{sha}.txt'] = sha
    reestablish_authority_durability(
        root, sorted(rels), expected_sha256=rels)
    for attempt in relied.get('attempts', []):
        attempt_dir = os.path.join(
            root, f"capture-{attempt['seq_id']}", attempt['attempt_id'])
        reestablish_attempt_durability(attempt_dir)
    for incomplete in relied.get('incomplete_attempts', []):
        sha = incomplete['inventory_sha256']
        seq_id = incomplete['seq_id']
        attempt_id = incomplete['attempt_id']
        parsed = _load_and_validate_inventory(
            root, authority, sha, seq_id, attempt_id)
        file_entries = [e for e in parsed['entries']
                        if e['object_type'] == 'file' and e['sha256']]
        if file_entries:
            expected = {e['path']: e['sha256'] for e in file_entries}
            reestablish_authority_durability(
                root, sorted(expected), expected_sha256=expected)
        else:
            for directory in (
                    os.path.join(root, f'capture-{seq_id}', attempt_id),
                    os.path.join(root, f'capture-{seq_id}'), root):
                try:
                    _fsync_dir(directory)
                except OSError as e:
                    raise PublicationError(
                        'incomplete_attempt_directory_sync_failed', str(e),
                        details={'directory': directory})
        _load_and_validate_inventory(root, authority, sha, seq_id, attempt_id)


def _admission_result(result, **fields):
    base = {'admitted': False, 'result': result, 'capture_allowed': False}
    base.update(fields)
    return base


def evaluate_capture_admission(root, lock, *, requested_seq_id=None,
                               requested_attempt_id=None,
                               quiescence_observation=None,
                               raw_result_observations=None):
    """Exclusive-lock admission policy; returns a structured assessment."""
    root = _require_campaign_lock(root, lock, allowed_modes=('exclusive',))
    assessment = _reconstruct_campaign_locked(
        root, lock, raw_result_observations=raw_result_observations)
    if assessment['state'] == 'conflict':
        primary = next(
            (c['code'] for c in assessment['conflicts']
             if c.get('code') == 'post_gap_conflict'), None)
        if primary is None and assessment['conflicts']:
            primary = assessment['conflicts'][0]['code']
        return _admission_result(
            'refused_conflict', reason=primary,
            conflicts=assessment['conflicts'], assessment=assessment)
    if assessment['state'] == 'indeterminate':
        primary = assessment['conflicts'][0]['code'] \
            if assessment['conflicts'] else 'indeterminate'
        return _admission_result(
            'refused_indeterminate', reason=primary,
            conflicts=assessment['conflicts'], assessment=assessment)
    if assessment['exclusion_only_terminal']:
        return _admission_result(
            'refused_exclusion_only_terminal', assessment=assessment)
    if assessment['terminal'] is not None:
        try:
            authority = load_campaign_authority(root)
            _reestablish_relied_evidence(
                root, authority, assessment['relied_evidence'])
            revalidated = _reconstruct_campaign_locked(
                root, lock,
                raw_result_observations=raw_result_observations)
            if revalidated['state'] != 'ok' or \
                    revalidated['terminal'] is None or \
                    revalidated['contiguous_prefix'] != \
                    assessment['contiguous_prefix']:
                raise PublicationError(
                    'terminal_revalidation_failed',
                    'post-durability reconstruction changed')
        except EvidenceError as e:
            return _admission_result(
                'prefix_durability_unconfirmed', terminal=True,
                exit_class=4, durability_established=False,
                cause_code=getattr(e, 'code', 'error'),
                cause_kind=getattr(e, 'kind', 'operational'),
                assessment=assessment)
        return _admission_result(
            'approved_prefix_complete', terminal=True, exit_class=3,
            durability_established=True, cell_43_capture_allowed=False,
            assessment=assessment)

    if not assessment['campaign_approved']:
        return _admission_result(
            'refused_campaign_not_approved', assessment=assessment)

    try:
        quiescence = validate_quiescence_observation(quiescence_observation)
    except EvidenceError as e:
        return _admission_result(
            'quiescence_refused', kind=getattr(e, 'kind', 'indeterminate'),
            reason=getattr(e, 'code', 'quiescence_observation_invalid'),
            assessment=assessment)

    authorized = assessment['authorized_replacement_admission']
    if authorized is not None:
        exact_request = (
            requested_seq_id == authorized['seq_id'] and
            requested_attempt_id == authorized['attempt_id'])
        if not exact_request:
            if requested_seq_id is None and requested_attempt_id is None:
                return _admission_result(
                    'replacement_pending_ordinary_continuation_blocked',
                    authorized_replacement=authorized,
                    assessment=assessment)
            return _admission_result(
                'refused_replacement_attempt_mismatch',
                authorized_replacement=authorized,
                assessment=assessment)
        replacement_dir = os.path.join(
            root, f"capture-{authorized['seq_id']}",
            authorized['attempt_id'])
        if _lstat_optional(replacement_dir,
                           label='replacement attempt') is not None:
            return _admission_result(
                'refused_replacement_attempt_consumed',
                authorized_replacement=authorized, assessment=assessment)
        try:
            authority = load_campaign_authority(root)
            relied = _derive_relied_evidence(
                assessment['contiguous_prefix'], assessment['cells'],
                authorized_replacement=authorized)
            _reestablish_relied_evidence(root, authority, relied)
            revalidated = _reconstruct_campaign_locked(
                root, lock,
                raw_result_observations=raw_result_observations)
            if revalidated['state'] != 'ok' or \
                    revalidated['authorized_replacement_admission'] != \
                    authorized:
                raise PublicationError(
                    'replacement_revalidation_failed',
                    'post-durability reconstruction changed')
        except EvidenceError as e:
            return _admission_result(
                'durability_unconfirmed', terminal=False, exit_class=4,
                durability_established=False,
                cause_code=getattr(e, 'code', 'error'),
                cause_kind=getattr(e, 'kind', 'operational'),
                assessment=assessment)
        return _admission_result(
            'authorized_replacement_admitted', admitted=True,
            capture_allowed=True, explicit_replacement=True,
            seq_id=authorized['seq_id'],
            attempt_id=authorized['attempt_id'],
            prior_attempt_id=authorized['prior_attempt_id'],
            replacement_decision_sha256=authorized['decision_sha256'],
            authorization_sha256=authorized['authorization_sha256'],
            quiescence=quiescence, assessment=assessment)

    next_capture = assessment['next_admissible_capture']
    if next_capture is None:
        reason = 'no_admissible_capture'
        if assessment['first_unresolved_cell'] is not None:
            cell = assessment['cells'].get(
                assessment['first_unresolved_cell'], {})
            reason = cell.get('state') or reason
        return _admission_result(
            'refused_no_admissible_capture', reason=reason,
            assessment=assessment)
    if requested_seq_id is not None or requested_attempt_id is not None:
        if requested_seq_id != next_capture['seq_id'] or \
                requested_attempt_id != next_capture['attempt_id']:
            return _admission_result(
                'refused_requested_capture_not_admissible',
                next_admissible_capture=next_capture,
                assessment=assessment)
    try:
        authority = load_campaign_authority(root)
        _reestablish_relied_evidence(
            root, authority, assessment['relied_evidence'])
        revalidated = _reconstruct_campaign_locked(
            root, lock, raw_result_observations=raw_result_observations)
        if revalidated['state'] != 'ok' or \
                revalidated['next_admissible_capture'] != next_capture:
            raise PublicationError(
                'admission_revalidation_failed',
                'post-durability reconstruction changed')
    except EvidenceError as e:
        return _admission_result(
            'durability_unconfirmed', terminal=False, exit_class=4,
            durability_established=False,
            cause_code=getattr(e, 'code', 'error'),
            cause_kind=getattr(e, 'kind', 'operational'),
            assessment=assessment)
    return _admission_result(
        'ordinary_capture_admitted', admitted=True, capture_allowed=True,
        explicit_replacement=False, seq_id=next_capture['seq_id'],
        attempt_id=next_capture['attempt_id'], quiescence=quiescence,
        assessment=assessment)
