#!/usr/bin/env python3
"""Focused Group A (Tasks 0-3) and Group B (Tasks 4-5) tests for Rev 4 evidence."""
import errno
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT_DIR = os.path.dirname(HERE)
sys.path.insert(0, PILOT_DIR)
import evidence  # noqa: E402

REAL_FSYNC_DIR = evidence._fsync_dir

# Correction-0001 uses its own synthetic evidence namespace so the preserved
# original Group A evidence root is never altered.
SYNTHETIC_BASE = os.environ.get(
    'GB_REV4_GROUP_A_CORRECTION_0003_SYNTHETIC_ROOT',
    os.environ.get('GB_REV4_GROUP_A_CORRECTION_0002_SYNTHETIC_ROOT',
                   os.environ.get('GB_REV4_GROUP_A_CORRECTION_SYNTHETIC_ROOT')))
if SYNTHETIC_BASE:
    os.makedirs(SYNTHETIC_BASE, exist_ok=True)


def H(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_file(path):
    with open(path, 'rb') as f:
        return f.read()


def write_file(path, data):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def reserialize(data, mutate, *, repeated_keys=()):
    fields = evidence.parse_checksummed_fields(
        data, repeated_keys=repeated_keys)
    return evidence.serialize_checksummed_fields(
        mutate(list(fields)), repeated_keys=repeated_keys)


def overflow_digits():
    limit = sys.get_int_max_str_digits()
    return '9' * ((limit + 1) if limit else 5000)


def extreme_negative_integer():
    limit = sys.get_int_max_str_digits()
    digits = (limit + 100) if limit else 5000
    return -(10 ** digits)


def replacing_on_open(target_path, data=None):
    real_open = os.open
    replaced = {'done': False}
    def fake_open(path, flags, *args, **kwargs):
        if not replaced['done'] and isinstance(path, str) and \
                os.path.abspath(path) == os.path.abspath(target_path):
            replaced['done'] = True
            payload = read_file(target_path) if data is None else data
            temp = target_path + '.replacement'
            with open(temp, 'wb') as f:
                f.write(payload)
            os.replace(temp, target_path)
        return real_open(path, flags, *args, **kwargs)
    return mock.patch.object(evidence.os, 'open', side_effect=fake_open)


def reservation_identity_field(reservation, key):
    path = os.path.join(reservation.attempt_dir, 'attempt-identity.txt')
    return evidence.parse_attempt_identity_bytes(read_file(path))[key]


class Base:
    def __init__(self, testcase=None, *, retain=None, temp_root=None):
        self._testcase = testcase
        self._retain = retain
        self._temp_root = temp_root

    def setUp(self):
        prefix = getattr(self._testcase, '_testMethodName', 'run')
        root_dir = self._temp_root if self._temp_root is not None else SYNTHETIC_BASE
        self.test_dir = tempfile.mkdtemp(prefix=prefix + '_', dir=root_dir)
        if self._testcase is not None:
            self._testcase.addCleanup(self._cleanup)
        self.root = os.path.join(self.test_dir, 'campaign')
        self.lock = evidence.initialize_campaign_root(self.root)
        self.lock.release()
        self.lock = None

    def _cleanup(self):
        retain = (SYNTHETIC_BASE is not None) if self._retain is None else self._retain
        if not retain:
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def tearDown(self):
        if self.lock is not None:
            try:
                self.lock.release()
            except Exception:
                pass
            self.lock = None

    def make_campaign_evidence(self, *, prefix_end=42, captures=None,
                               objective_criteria=(), root=None):
        root = root or self.root
        os.makedirs(os.path.join(root, 'candidate'), exist_ok=True)
        entries = [
            ('benches/gb-scaling-pilot/run-pilot.sh',
             b'#!/bin/sh\nexec python3 pilot.py "$@"\n'),
            ('benches/gb-scaling-pilot/pilot.py', b'# pilot\n'),
            ('benches/gb-scaling-pilot/evidence.py', b'# evidence\n'),
            ('benches/gb-scaling-pilot/profile_parser.py', b'# parser\n'),
        ]
        bundle_bytes, bundle_sha = evidence.serialize_source_bundle(entries)
        write_file(os.path.join(root, 'candidate', 'source-bundle.txt'),
                   bundle_bytes)
        design = H('design')
        plan = H('plan')
        fp_bytes = evidence.build_fingerprint_bytes(
            design_sha256=design, plan_sha256=plan,
            source_bundle_sha256=bundle_sha,
            harness_sha256=H('harness'), cargo_toml_sha256=H('toml'),
            cargo_lock_sha256=H('lock'), exe_ord_sha256=H('exe-ord'),
            exe_sym_sha256=H('exe-sym'), python_executable='/usr/bin/python3',
            python_version='3.14.6', created_utc='2026-12-21T12:00:00Z')
        write_file(os.path.join(root, 'candidate', 'fingerprint.txt'), fp_bytes)
        fp_sha = hashlib.sha256(fp_bytes).hexdigest()
        if captures is None:
            captures = ['seq=01 kind=legacy mode=timing',
                        'seq=02 kind=timing']
        prereg = evidence.build_preregistration_bytes(
            design_sha256=design, plan_sha256=plan,
            candidate_fingerprint_sha256=fp_sha,
            source_bundle_sha256=bundle_sha,
            approved_prefix_end=prefix_end,
            captures=captures,
            objective_criteria=objective_criteria)
        write_file(os.path.join(root, 'preregistration.txt'), prereg)
        approval = evidence.build_approval_bytes(
            preregistration_bytes=prereg,
            candidate_fingerprint_sha256=fp_sha,
            source_bundle_sha256=bundle_sha,
            exe_ord_sha256=H('exe-ord'), exe_sym_sha256=H('exe-sym'),
            campaign_root=root, design_sha256=design, plan_sha256=plan,
            approved_prefix_end=prefix_end)
        return {
            'bundle_sha': bundle_sha, 'fp_sha': fp_sha, 'design': design,
            'plan': plan, 'prereg': prereg, 'approval': approval,
            'fp_bytes': fp_bytes, 'bundle_bytes': bundle_bytes,
            'captures': list(captures),
        }

    def identity_fields(self, *, seq='01', attempt='attempt-1',
                        replacement=None, campaign_root=None):
        root = campaign_root or self.root
        cell_b64, cell_sha = evidence.encode_cell(
            'seq=01 kind=legacy mode=timing')
        return {
            'campaign_id': H('campaign'),
            'campaign_root': root,
            'preregistration_sha256': H('prereg'),
            'approval_sha256': H('approval'),
            'fingerprint_sha256': H('fingerprint'),
            'source_bundle_sha256': H('bundle'),
            'seq_id': seq,
            'cell_b64': cell_b64,
            'cell_sha256': cell_sha,
            'attempt_id': attempt,
            'replacement_decision_sha256': replacement,
            'predecessor_binding': 'none',
            'command_b64': evidence.encode_command_argv(['exe', 'timing']),
            'created_utc': '2026-12-21T12:00:00Z',
        }

    def create_attempt_files(self, reservation, capture_kind='legacy',
                             validation_status='pass',
                             outcome_class='decision_grade',
                             outcome_reason='ok'):
        required = evidence.required_artifacts_for_kind(capture_kind)
        for name in sorted(required):
            if name == 'attempt-identity.txt':
                continue
            if name == 'validation.txt':
                data = f'validation_status={validation_status}\n'.encode()
            elif name == 'exit-status.txt':
                data = b'0\n'
            elif name in ('start.txt', 'end.txt'):
                data = (b'start_utc=2026-12-21T12:00:00Z\n'
                        if name == 'start.txt'
                        else b'end_utc=2026-12-21T12:00:01Z\n')
            else:
                data = f'{name} synthetic\n'.encode()
            evidence.write_attempt_artifact(
                reservation.attempt_dir, name, data)
        return {
            'campaign_id': reservation_identity_field(reservation, 'campaign_id'),
            'seq_id': reservation.seq_id,
            'cell_b64': reservation_identity_field(reservation, 'cell_b64'),
            'cell_sha256': reservation_identity_field(reservation, 'cell_sha256'),
            'attempt_id': reservation.attempt_id,
            'attempt_identity_sha256': reservation.identity_sha256,
            'preregistration_sha256': reservation_identity_field(
                reservation, 'preregistration_sha256'),
            'approval_sha256': reservation_identity_field(
                reservation, 'approval_sha256'),
            'fingerprint_sha256': reservation_identity_field(
                reservation, 'fingerprint_sha256'),
            'source_bundle_sha256': reservation_identity_field(
                reservation, 'source_bundle_sha256'),
            'capture_kind': capture_kind,
            'exit_status': '0',
            'validation_status': validation_status,
            'outcome_class': outcome_class,
            'outcome_reason': outcome_reason,
            'started_utc': '2026-12-21T12:00:00Z',
            'ended_utc': '2026-12-21T12:00:01Z',
        }


class TestTask1Identity(unittest.TestCase):
    def test_sequence_canonical_aliases_and_transition(self):
        for i in range(1, 51):
            sid = evidence.canonical_seq_id(i)
            self.assertEqual(len(sid), 2)
            self.assertTrue(evidence.validate_seq_id(sid))
        self.assertEqual(evidence.canonical_seq_id('08'), '08')
        self.assertEqual(evidence.canonical_seq_id('09'), '09')
        self.assertEqual(evidence.parse_seq_input('8'),
                         ({'num': 8, 'id': '08'}, None))
        self.assertEqual(evidence.parse_seq_input('08'),
                         ({'num': 8, 'id': '08'}, None))
        self.assertEqual(evidence.parse_seq_input('0009'),
                         ({'num': 9, 'id': '09'}, None))
        for bad in ['', '0', '00', '51', '0051', 'a1', '-1', ' 1', '1.0']:
            res, err = evidence.parse_seq_input(bad)
            self.assertIsNone(res)
            self.assertIn(err, ('seq_format', 'seq_out_of_range'))
        self.assertEqual(evidence.next_seq_state('08', 'ledger'),
                         ({'num': 9, 'id': '09'}, None))
        self.assertEqual(evidence.next_seq_state('09', 'ledger'),
                         ({'num': 10, 'id': '10'}, None))
        self.assertEqual(evidence.next_seq_state('50', 'ledger'),
                         ({'num': 51, 'id': ''}, None))
        self.assertEqual(evidence.next_seq_state('1', 'ledger'),
                         (None, 'seq_format'))
        self.assertEqual(evidence.next_seq_state('01', 'plan'),
                         ({'num': 2, 'id': '02'}, None))
        self.assertEqual(evidence.attempt_relative_path('01', 'attempt-2'),
                         'capture-01/attempt-2')
        for bad in ['attempt-0', 'attempt-01', 'attempt-x', '1', 'attempt-']:
            with self.assertRaises(evidence.ValidationError):
                evidence.parse_attempt_id(bad)

    def test_utc_calendar_validation(self):
        for ok in ['2026-12-21T12:00:00Z', '2024-02-29T23:59:59.123456789Z',
                   '2026-01-01T00:00:00Z']:
            self.assertTrue(evidence.validate_utc_timestamp(ok), ok)
        for bad in ['2023-02-29T00:00:00Z', '2026-13-01T00:00:00Z',
                    '2026-04-31T00:00:00Z', '2026-01-01T24:00:00Z',
                    '2026-01-01T00:60:00Z', '2026-01-01T00:00:60Z',
                    '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00',
                    '2026-01-01', '0000-01-01T00:00:00Z', 123]:
            self.assertFalse(evidence.validate_utc_timestamp(bad), bad)

    def test_canonical_serialization_and_checksum(self):
        fields = [('schema', 'x-v1'), ('a', '1'), ('b', '2')]
        data = evidence.serialize_checksummed_fields(fields)
        self.assertEqual(evidence.parse_checksummed_fields(data), fields)
        with self.assertRaises(evidence.ValidationError):
            evidence.parse_checksummed_fields(data.replace(b'b=2', b'b=3'))
        with self.assertRaises(evidence.ValidationError):
            evidence.parse_checksummed_fields(data[:-5])
        with self.assertRaises(evidence.ValidationError):
            evidence.parse_checksummed_fields(data.replace(b'\n', b'\r\n', 1))
        with self.assertRaises(evidence.ValidationError):
            evidence.serialize_checksummed_fields([('a', '1'), ('a', '2')])
        repeated = evidence.serialize_checksummed_fields(
            [('schema', 'y'), ('artifact', 'one'), ('artifact', 'two')],
            repeated_keys={'artifact'})
        self.assertIn(b'artifact=one\nartifact=two\n', repeated)
        # Reserved checksum key in payload is rejected even if checksum matches.
        payload = b'schema=x-v1\nchecksum_sha256=' + H('x').encode() + b'\n'
        framed = payload + b'checksum_sha256=' + \
            hashlib.sha256(payload).hexdigest().encode() + b'\n'
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_checksummed_fields(framed)
        self.assertEqual(cm.exception.code, 'record_payload_checksum_key')
        dup = b'a=1\na=2\n'
        framed_dup = dup + b'checksum_sha256=' + \
            hashlib.sha256(dup).hexdigest().encode() + b'\n'
        with self.assertRaises(evidence.ValidationError):
            evidence.parse_checksummed_fields(framed_dup)

    def test_path_safety_and_artifact_framing(self):
        for bad in ['', '/abs', '../x', 'a/../b', 'a//b', 'a/', 'a\n', 'a\x00b']:
            with self.assertRaises(evidence.ValidationError):
                evidence.validate_relative_path(bad)
        rel = 'capture-01/attempt-1/测试 file.txt'
        self.assertEqual(evidence.decode_relpath(
            evidence.encode_relpath(rel)), rel)
        line = evidence.encode_artifact_line('stdout.log', 12, H('x'))
        self.assertEqual(evidence.decode_artifact_line(line),
                         ('stdout.log', 12, H('x')))
        for bad_line in ['x:file:1:' + H('x'), 'x:dir:1:' + H('x'),
                         'x:file:-1:' + H('x'), 'x:file:1:abc',
                         'x:file:05:' + H('x'), 'x:file:+5:' + H('x'),
                         'x:file:５:' + H('x'), 'x:file: 5:' + H('x')]:
            with self.assertRaises(evidence.ValidationError):
                evidence.decode_artifact_line(bad_line)

    def test_source_bundle_fingerprint_and_predecessor(self):
        entries = [('pilot.py', b'pilot'), ('evidence.py', b'evidence')]
        data, digest = evidence.serialize_source_bundle(entries)
        parsed = evidence.parse_source_bundle(data)
        self.assertEqual(parsed['sha256'], digest)
        self.assertEqual(parsed['files']['pilot.py']['size'], 5)
        with self.assertRaises(evidence.ValidationError):
            evidence.serialize_source_bundle([('../bad', b'x')])
        with self.assertRaises(evidence.ValidationError):
            evidence.parse_source_bundle(
                data.replace(b'path_count=2', b'path_count=3'))
        # Noncanonical persisted numeric forms are refused.
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_source_bundle(
                data.replace(b'path_count=2\n', b'path_count=02\n'))
        self.assertEqual(cm.exception.code, 'source_bundle_path_count')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_source_bundle(data.replace(b' size=5 ', b' size=05 '))
        self.assertEqual(cm.exception.code, 'source_bundle_size')
        for bad_size in [b' size=+5 ', b' size= 5 ',
                         ' size=５ '.encode('utf-8')]:
            with self.assertRaises(evidence.ValidationError):
                evidence.parse_source_bundle(data.replace(b' size=5 ', bad_size))
        fp = evidence.build_fingerprint_bytes(
            design_sha256=H('d'), plan_sha256=H('p'),
            source_bundle_sha256=digest, harness_sha256=H('h'),
            cargo_toml_sha256=H('t'), cargo_lock_sha256=H('l'),
            exe_ord_sha256=H('eo'), exe_sym_sha256=H('es'),
            python_executable='/usr/bin/python3', python_version='3.14',
            created_utc='2026-12-21T12:00:00Z')
        self.assertEqual(
            evidence.parse_fingerprint_bytes(fp)['source_bundle_sha256'], digest)
        # Self-digest with a valid recomputed checksum is rejected specifically.
        bad_fp = evidence.serialize_checksummed_fields(
            evidence.parse_checksummed_fields(fp) +
            [('fingerprint_sha256', H('self'))])
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_fingerprint_bytes(bad_fp)
        self.assertEqual(cm.exception.code, 'fingerprint_self_digest_forbidden')
        b1 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', H('i'), H('m'))
        b2 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', H('i'), H('m'))
        self.assertEqual(b1, b2)
        self.assertNotEqual(
            b1, evidence.compute_predecessor_binding(
                '01', 'attempt-1', H('i'), H('n')))
        self.assertEqual(evidence.require_predecessor_binding('none'), 'none')
        with self.assertRaises(evidence.ValidationError):
            evidence.require_predecessor_binding('bad')

    def test_prereg_approval_authorization_schemas(self):
        base = Base(self)
        base.setUp()
        try:
            ev = base.make_campaign_evidence()
            prereg = evidence.parse_preregistration_bytes(ev['prereg'])
            self.assertEqual(prereg['sha256'],
                             hashlib.sha256(ev['prereg']).hexdigest())
            self.assertNotIn('campaign_id', prereg)
            approval = evidence.parse_approval_bytes(
                ev['approval'], preregistration_bytes=ev['prereg'],
                expected_root=base.root)
            self.assertEqual(approval['campaign_id'],
                             evidence.derive_campaign_id(ev['prereg']))
            self.assertNotIn('approval_sha256', approval)
            auth = evidence.build_authorization_bytes(
                approval_bytes=ev['approval'], campaign_root=base.root,
                seq_id='01', cell_sha256=H('cell'),
                prior_attempt_id='attempt-1',
                prior_evidence_binding=H('prior'),
                authorization_kind='exclude_only',
                reason_code='interrupted_or_incomplete',
                authorization_ref='auth-1',
                created_utc='2026-12-21T12:00:00Z')
            parsed = evidence.parse_authorization_bytes(
                auth, approval_bytes=ev['approval'], expected_root=base.root)
            self.assertIsNone(parsed['replacement_attempt_id'])
            auth2 = evidence.build_authorization_bytes(
                approval_bytes=ev['approval'], campaign_root=base.root,
                seq_id='01', cell_sha256=H('cell'),
                prior_attempt_id='attempt-1',
                prior_evidence_binding=H('prior'),
                authorization_kind='replace',
                reason_code='operational_invalid',
                authorization_ref='auth-2',
                created_utc='2026-12-21T12:00:00Z',
                replacement_attempt_id='attempt-2')
            parsed2 = evidence.parse_authorization_bytes(
                auth2, approval_bytes=ev['approval'], expected_root=base.root)
            self.assertEqual(parsed2['replacement_attempt_id'], 'attempt-2')
            with self.assertRaises(evidence.ValidationError):
                evidence.build_authorization_bytes(
                    approval_bytes=ev['approval'], campaign_root=base.root,
                    seq_id='01', cell_sha256=H('cell'),
                    prior_attempt_id='attempt-1',
                    prior_evidence_binding=H('prior'),
                    authorization_kind='replace',
                    reason_code='operational_invalid',
                    authorization_ref='auth-3',
                    created_utc='2026-12-21T12:00:00Z')
            with self.assertRaises(evidence.ValidationError):
                evidence.build_authorization_bytes(
                    approval_bytes=ev['approval'], campaign_root=base.root,
                    seq_id='01', cell_sha256=H('cell'),
                    prior_attempt_id='attempt-1',
                    prior_evidence_binding=H('prior'),
                    authorization_kind='exclude_only',
                    reason_code='interrupted_or_incomplete',
                    authorization_ref='auth-4',
                    created_utc='2026-12-21T12:00:00Z',
                    replacement_attempt_id='attempt-2')
            # Checksum-valid terminal exclusion carrying replacement ID.
            bad_exclude_fields = evidence.parse_checksummed_fields(auth)
            bad_exclude = evidence.serialize_checksummed_fields(
                bad_exclude_fields[:-1] +
                [('replacement_attempt_id', 'attempt-2'),
                 bad_exclude_fields[-1]])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_authorization_bytes(
                    bad_exclude, approval_bytes=ev['approval'],
                    expected_root=base.root)
            self.assertEqual(cm.exception.code,
                             'terminal_exclusion_replacement_forbidden')
            # Checksum-valid replacement authorization missing replacement ID.
            bad_replace_fields = evidence.parse_checksummed_fields(auth2)
            bad_replace = evidence.serialize_checksummed_fields(
                [f for f in bad_replace_fields
                 if f[0] != 'replacement_attempt_id'])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_authorization_bytes(
                    bad_replace, approval_bytes=ev['approval'],
                    expected_root=base.root)
            self.assertEqual(cm.exception.code,
                             'replacement_authorization_id_required')
            # Content-addressed filename digest validation invokes schema check.
            auth_path = os.path.join(
                base.root, 'authorizations',
                evidence.content_addressed_name('authorization', auth))
            write_file(auth_path, auth)
            rec = evidence.validate_content_addressed_file(
                auth_path, 'authorization', approval_bytes=ev['approval'],
                expected_root=base.root)
            self.assertEqual(rec['sha256'],
                             hashlib.sha256(auth).hexdigest())
            self.assertEqual(rec['parsed']['seq_id'], '01')
        finally:
            base.tearDown()

    def test_publication_prerequisites_acyclic(self):
        base = Base(self)
        base.setUp()
        try:
            # Public fresh-verify authority shortcut was removed; boolean can
            # no longer establish authoritative source correctness.
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites('verify', base.root)
            self.assertEqual(cm.exception.code,
                             'verify_bootstrap_validation_deferred')
            with self.assertRaises(TypeError):
                evidence.validate_publication_prerequisites(
                    'verify', base.root, operational_sources_validated=True)
            with self.assertRaises(evidence.AuthorityCorruption):
                evidence.validate_publication_prerequisites(
                    'preregistration', base.root)
            ev = base.make_campaign_evidence()
            self.assertTrue(evidence.validate_publication_prerequisites(
                'preregistration', base.root,
                preregistration_bytes=ev['prereg'])['ok'])
            # Approval always validates persisted preregistration bytes.
            prereg_path = os.path.join(base.root, 'preregistration.txt')
            os.unlink(prereg_path)
            with self.assertRaises(evidence.AuthorityCorruption):
                evidence.validate_publication_prerequisites(
                    'approval', base.root, approval_bytes=ev['approval'])
            write_file(prereg_path, ev['prereg'])
            # Authorization requires established approval and applicable evidence.
            with self.assertRaises(evidence.AuthorityCorruption):
                evidence.validate_publication_prerequisites(
                    'authorization', base.root)
            approval_path = os.path.join(base.root, 'RELEASE_APPROVED')
            write_file(approval_path, ev['approval'])
            self.assertTrue(evidence.validate_publication_prerequisites(
                'approval', base.root,
                approval_bytes=ev['approval'])['ok'])
            write_file(os.path.join(base.root, 'prior-evidence.txt'),
                       b'prior evidence')
            auth = evidence.build_authorization_bytes(
                approval_bytes=ev['approval'], campaign_root=base.root,
                seq_id='01', cell_sha256=H('cell'),
                prior_attempt_id='attempt-1',
                prior_evidence_binding=H('prior'),
                authorization_kind='replace',
                reason_code='operational_invalid',
                authorization_ref='auth',
                created_utc='2026-12-21T12:00:00Z',
                replacement_attempt_id='attempt-2')
            result = evidence.validate_publication_prerequisites(
                'authorization', base.root, authorization_bytes=auth,
                required_evidence_digests=[(
                    'prior-evidence.txt',
                    hashlib.sha256(b'prior evidence').hexdigest())])
            self.assertTrue(result['ok'])
            with self.assertRaises(evidence.AuthorityCorruption):
                evidence.validate_publication_prerequisites(
                    'authorization', base.root, authorization_bytes=auth,
                    required_evidence_digests=[
                        ('prior-evidence.txt', H('wrong'))])
        finally:
            base.tearDown()

    def test_authority_cross_binding_and_path_containment(self):
        base = Base(self)
        base.setUp()
        try:
            ev = base.make_campaign_evidence()
            # Supplied candidate dictionaries are not accepted as evidence.
            with self.assertRaises(TypeError):
                evidence.validate_publication_prerequisites(
                    'preregistration', base.root,
                    candidate={'fingerprint_sha256': ev['fp_sha'],
                               'source_bundle_sha256': ev['bundle_sha']},
                    preregistration_bytes=ev['prereg'])
            # Unpublished preregistration bytes cannot satisfy approval.
            prereg_path = os.path.join(base.root, 'preregistration.txt')
            os.unlink(prereg_path)
            with self.assertRaises(evidence.AuthorityCorruption) as cm:
                evidence.validate_publication_prerequisites(
                    'approval', base.root,
                    preregistration_bytes=ev['prereg'],
                    approval_bytes=ev['approval'])
            self.assertEqual(cm.exception.code, 'authority_record_missing')
            write_file(prereg_path, ev['prereg'])
            # Supplied preregistration bytes must match persisted authority.
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites(
                    'approval', base.root, preregistration_bytes=b'other')
            self.assertEqual(cm.exception.code,
                             'preregistration_bytes_mismatch_persisted')
            # Individually valid prereg with mismatched candidate design binding.
            bad_prereg = evidence.build_preregistration_bytes(
                design_sha256=H('other-design'), plan_sha256=ev['plan'],
                candidate_fingerprint_sha256=ev['fp_sha'],
                source_bundle_sha256=ev['bundle_sha'],
                approved_prefix_end=42,
                captures=['seq=01 kind=legacy mode=timing',
                          'seq=02 kind=timing'])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites(
                    'preregistration', base.root,
                    preregistration_bytes=bad_prereg)
            self.assertEqual(cm.exception.code, 'preregistration_design_mismatch')
            # Individually valid approval with mismatched candidate/exe binding.
            bad_approval = evidence.build_approval_bytes(
                preregistration_bytes=ev['prereg'],
                candidate_fingerprint_sha256=ev['fp_sha'],
                source_bundle_sha256=ev['bundle_sha'],
                exe_ord_sha256=H('other-exe-ord'),
                exe_sym_sha256=H('exe-sym'),
                campaign_root=base.root, design_sha256=ev['design'],
                plan_sha256=ev['plan'], approved_prefix_end=42)
            write_file(os.path.join(base.root, 'RELEASE_APPROVED'), bad_approval)
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites(
                    'authorization', base.root)
            self.assertEqual(cm.exception.code,
                             'approval_exe_ord_sha256_mismatch')
            write_file(os.path.join(base.root, 'RELEASE_APPROVED'),
                       ev['approval'])
            bad_candidate_approval = evidence.build_approval_bytes(
                preregistration_bytes=ev['prereg'],
                candidate_fingerprint_sha256=H('other-fp'),
                source_bundle_sha256=ev['bundle_sha'],
                exe_ord_sha256=H('exe-ord'), exe_sym_sha256=H('exe-sym'),
                campaign_root=base.root, design_sha256=ev['design'],
                plan_sha256=ev['plan'], approved_prefix_end=42)
            write_file(os.path.join(base.root, 'RELEASE_APPROVED'),
                       bad_candidate_approval)
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites(
                    'authorization', base.root)
            self.assertEqual(cm.exception.code, 'approval_candidate_mismatch')
            write_file(os.path.join(base.root, 'RELEASE_APPROVED'),
                       ev['approval'])
            # Evidence path containment: absolute, traversal, symlink parent.
            write_file(os.path.join(base.root, 'prior-evidence.txt'),
                       b'prior evidence')
            digest = hashlib.sha256(b'prior evidence').hexdigest()
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites(
                    'authorization', base.root,
                    required_evidence_digests=[(
                        os.path.join(base.root, 'prior-evidence.txt'),
                        digest)])
            self.assertEqual(cm.exception.code, 'path_absolute')
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.validate_publication_prerequisites(
                    'authorization', base.root,
                    required_evidence_digests=[('../outside.txt', digest)])
            self.assertEqual(cm.exception.code, 'path_unsafe')
            outside = os.path.join(base.test_dir, 'outside')
            os.makedirs(outside)
            write_file(os.path.join(outside, 'evidence.txt'),
                       b'prior evidence')
            os.symlink(outside, os.path.join(base.root, 'linkdir'))
            with self.assertRaises(evidence.AuthorityCorruption) as cm:
                evidence.validate_publication_prerequisites(
                    'authorization', base.root,
                    required_evidence_digests=[
                        ('linkdir/evidence.txt', digest)])
            self.assertEqual(cm.exception.code,
                             'authority_path_symlink_component')
            # Candidate parent symlink traversal is rejected.
            os.rename(os.path.join(base.root, 'candidate'),
                      os.path.join(base.root, 'candidate_real'))
            os.symlink(os.path.join(base.root, 'candidate_real'),
                       os.path.join(base.root, 'candidate'))
            with self.assertRaises(evidence.AuthorityCorruption) as cm:
                evidence.validate_candidate_evidence(base.root)
            self.assertEqual(cm.exception.code,
                             'authority_path_symlink_component')
        finally:
            base.tearDown()

    def test_canonical_persisted_numeric_forms(self):
        base = Base(self)
        base.setUp()
        try:
            ev = base.make_campaign_evidence()
            # Preregistration numeric fields must be canonical ASCII decimals.
            for field_name, bad_value in [
                ('approved_prefix_end', '042'),
                ('capture_count', '02'),
                ('approved_prefix_end', '４２'),
                ('approved_prefix_end', '+42'),
            ]:
                bad = reserialize(
                    ev['prereg'],
                    lambda fields, n=field_name, v=bad_value: [
                        (k, v if k == n else val) for k, val in fields],
                    repeated_keys={'capture'})
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.parse_preregistration_bytes(bad)
                self.assertEqual(cm.exception.code, 'preregistration_int_field')
            # Approval numeric prefix representation.
            for bad_value in ['042', '+42', ' 42', '４２']:
                bad = reserialize(
                    ev['approval'],
                    lambda fields, v=bad_value: [
                        (k, v if k == 'approved_prefix_end' else val)
                        for k, val in fields])
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.parse_approval_bytes(bad)
                self.assertEqual(cm.exception.code, 'approval_prefix')
        finally:
            base.tearDown()


    @unittest.skipIf(sys.get_int_max_str_digits() == 0,
                     'interpreter integer-string conversion limit disabled')
    def test_extreme_numeric_and_attempt_id_conversion_failures(self):
        long_digits = overflow_digits()
        # Positive ordinary-value controls.
        self.assertEqual(evidence._parse_canonical_decimal('42', 'x'), 42)
        self.assertEqual(evidence.parse_attempt_id('attempt-2'), 2)
        self.assertEqual(evidence.canonical_attempt_id(2), 'attempt-2')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence._parse_canonical_decimal(long_digits, 'custom_error')
        self.assertEqual(cm.exception.code, 'custom_error')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_id('attempt-' + long_digits)
        self.assertEqual(cm.exception.code, 'attempt_id_format')
        # Source bundle numeric conversions.
        bundle, _digest = evidence.serialize_source_bundle([('a.txt', b'abc')])
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_source_bundle(bundle.replace(
                b'path_count=1\n', f'path_count={long_digits}\n'.encode()))
        self.assertEqual(cm.exception.code, 'source_bundle_path_count')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_source_bundle(bundle.replace(
                b' size=3 ', f' size={long_digits} '.encode()))
        self.assertEqual(cm.exception.code, 'source_bundle_size')
        base = Base(self)
        base.setUp()
        try:
            ev = base.make_campaign_evidence()
            bad = reserialize(
                ev['prereg'],
                lambda fields: [(k, long_digits if k == 'approved_prefix_end' else v)
                                for k, v in fields],
                repeated_keys={'capture'})
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_preregistration_bytes(bad)
            self.assertEqual(cm.exception.code, 'preregistration_int_field')
            bad = reserialize(
                ev['prereg'],
                lambda fields: [(k, long_digits if k == 'capture_count' else v)
                                for k, v in fields],
                repeated_keys={'capture'})
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_preregistration_bytes(bad)
            self.assertEqual(cm.exception.code, 'preregistration_int_field')
            bad = reserialize(
                ev['approval'],
                lambda fields: [(k, long_digits if k == 'approved_prefix_end' else v)
                                for k, v in fields])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_approval_bytes(bad)
            self.assertEqual(cm.exception.code, 'approval_prefix')
            auth = evidence.build_authorization_bytes(
                approval_bytes=ev['approval'], campaign_root=base.root,
                seq_id='01', cell_sha256=H('cell'),
                prior_attempt_id='attempt-1',
                prior_evidence_binding=H('prior'),
                authorization_kind='exclude_only',
                reason_code='interrupted_or_incomplete',
                authorization_ref='auth-1',
                created_utc='2026-12-21T12:00:00Z')
            bad = reserialize(
                auth,
                lambda fields: [(k, 'attempt-' + long_digits
                                 if k == 'prior_attempt_id' else v)
                                for k, v in fields])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_authorization_bytes(
                    bad, approval_bytes=ev['approval'],
                    expected_root=base.root)
            self.assertEqual(cm.exception.code, 'attempt_id_format')
            auth_replace = evidence.build_authorization_bytes(
                approval_bytes=ev['approval'], campaign_root=base.root,
                seq_id='01', cell_sha256=H('cell'),
                prior_attempt_id='attempt-1',
                prior_evidence_binding=H('prior'),
                authorization_kind='replace',
                reason_code='operational_invalid',
                authorization_ref='auth-2',
                created_utc='2026-12-21T12:00:00Z',
                replacement_attempt_id='attempt-2')
            bad = reserialize(
                auth_replace,
                lambda fields: [(k, 'attempt-' + long_digits
                                 if k == 'replacement_attempt_id' else v)
                                for k, v in fields])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_authorization_bytes(
                    bad, approval_bytes=ev['approval'],
                    expected_root=base.root)
            self.assertEqual(cm.exception.code, 'attempt_id_format')
            fields = base.identity_fields(campaign_root=base.root)
            identity = evidence.build_attempt_identity_bytes(**fields)
            bad = reserialize(
                identity,
                lambda rows: [(k, 'attempt-' + long_digits
                               if k == 'attempt_id' else v)
                              for k, v in rows])
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_attempt_identity_bytes(bad)
            self.assertEqual(cm.exception.code, 'attempt_id_format')
            long_attempt = 'attempt-' + long_digits
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.attempt_relative_path('01', long_attempt)
            self.assertEqual(cm.exception.code, 'attempt_id_format')
            long_fields = dict(fields, attempt_id=long_attempt)
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.build_attempt_identity_bytes(**long_fields)
            self.assertEqual(cm.exception.code, 'attempt_id_format')
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.reserve_attempt(base.root, '01', long_attempt,
                                         long_fields)
            self.assertEqual(cm.exception.code, 'attempt_id_format')
            self.assertFalse(
                os.path.exists(os.path.join(base.root, 'capture-01')))
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.decode_artifact_line(
                    f'{evidence.encode_relpath("x.log")}:file:{long_digits}:{H("x")}')
            self.assertEqual(cm.exception.code, 'artifact_size_invalid')
        finally:
            base.tearDown()
        huge = 10 ** (sys.get_int_max_str_digits() + 10)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.canonical_attempt_id(huge)
        self.assertEqual(cm.exception.code, 'attempt_id_history')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.encode_artifact_line('x.log', huge, H('x'))
        self.assertEqual(cm.exception.code, 'artifact_size_invalid')

    @unittest.skipIf(sys.get_int_max_str_digits() == 0,
                     'interpreter integer-string conversion limit disabled')
    def test_m1_extreme_negative_diagnostic_formatting(self):
        huge_negative = extreme_negative_integer()

        def assert_structured(exc_type, fn, expected_code):
            with self.assertRaises(exc_type) as cm:
                fn()
            exc = cm.exception
            self.assertEqual(exc.code, expected_code)
            rendered = str(exc)
            self.assertIsInstance(rendered, str)
            self.assertIn(expected_code, rendered)
            return exc

        # A. _format_canonical_uint + ordinary controls.
        assert_structured(
            evidence.ValidationError,
            lambda: evidence._format_canonical_uint(
                huge_negative, 'custom_uint_code'),
            'custom_uint_code')
        self.assertEqual(evidence._format_canonical_uint(0, 'x'), '0')
        self.assertEqual(evidence._format_canonical_uint(42, 'x'), '42')
        for bad in (-1, True, False, '42', None):
            assert_structured(
                evidence.ValidationError,
                lambda bad=bad: evidence._format_canonical_uint(
                    bad, 'custom_uint_code'),
                'custom_uint_code')

        # B. encode_artifact_line.
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.encode_artifact_line(
                'x.log', huge_negative, H('x')),
            'artifact_size_invalid')
        for bad_size in (-1, True, '0'):
            assert_structured(
                evidence.ValidationError,
                lambda bad_size=bad_size: evidence.encode_artifact_line(
                    'x.log', bad_size, H('x')),
                'artifact_size_invalid')
        ordinary_line = evidence.encode_artifact_line('x.log', 0, H('x'))
        self.assertEqual(evidence.decode_artifact_line(ordinary_line)[1], 0)

        base = Base(self)
        base.setUp()
        try:
            fields = base.identity_fields(campaign_root=base.root)
            res = evidence.reserve_attempt(base.root, '01', 'attempt-1', fields)
            mf = base.create_attempt_files(res)
            artifacts = []
            for name in sorted(evidence.required_artifacts_for_kind('legacy')):
                payload = read_file(os.path.join(res.attempt_dir, name))
                artifacts.append(
                    (name, len(payload), hashlib.sha256(payload).hexdigest()))
            # C. build_attempt_manifest_bytes extreme negative exit status.
            bad_fields = dict(mf)
            bad_fields['exit_status'] = huge_negative
            assert_structured(
                evidence.ValidationError,
                lambda: evidence.build_attempt_manifest_bytes(
                    bad_fields, artifacts),
                'manifest_exit_status')
            for bad_exit in (-1, True):
                ordinary_bad = dict(mf)
                ordinary_bad['exit_status'] = bad_exit
                assert_structured(
                    evidence.ValidationError,
                    lambda ordinary_bad=ordinary_bad:
                        evidence.build_attempt_manifest_bytes(
                            ordinary_bad, artifacts),
                    'manifest_exit_status')
            good_fields = dict(mf)
            good_fields['exit_status'] = 0
            built = evidence.build_attempt_manifest_bytes(good_fields, artifacts)
            self.assertEqual(
                evidence.parse_attempt_manifest_bytes(built)['exit_status'], 0)
            assert_structured(
                evidence.ValidationError,
                lambda: evidence.build_attempt_manifest_bytes(
                    mf, [('stdout.log', huge_negative, H('x'))]),
                'artifact_size_invalid')
            assert_structured(
                evidence.ValidationError,
                lambda: evidence.required_artifacts_for_kind(huge_negative),
                'capture_kind_unknown')
            # No invalid publication or unintended mutation.
            identity_path = os.path.join(
                res.attempt_dir, 'attempt-identity.txt')
            identity_before = read_file(identity_path)
            manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
            pub_fields = dict(mf)
            pub_fields['exit_status'] = huge_negative
            assert_structured(
                evidence.ValidationError,
                lambda: evidence.publish_attempt_manifest(
                    res.attempt_dir, capture_kind='legacy',
                    manifest_fields=pub_fields),
                'manifest_exit_status')
            self.assertFalse(os.path.exists(manifest_path))
            self.assertEqual(read_file(identity_path), identity_before)
            assert_structured(
                evidence.ValidationError,
                lambda: evidence.create_directory_exclusive(
                    base.root, huge_negative),
                'directory_name_invalid')
        finally:
            base.tearDown()

        # D. canonical_attempt_id.
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.canonical_attempt_id(huge_negative),
            'attempt_id_history')
        for bad in (0, -1, True, False, '1'):
            assert_structured(
                evidence.ValidationError,
                lambda bad=bad: evidence.canonical_attempt_id(bad),
                'attempt_id_history')
        self.assertEqual(evidence.canonical_attempt_id(1), 'attempt-1')

        # E. parse_attempt_id.
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.parse_attempt_id(huge_negative),
            'attempt_id_format')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.parse_attempt_id(-huge_negative),
            'attempt_id_format')
        self.assertEqual(evidence.parse_attempt_id('attempt-2'), 2)
        for bad in ('attempt-0', 'attempt-01', 0, None):
            assert_structured(
                evidence.ValidationError,
                lambda bad=bad: evidence.parse_attempt_id(bad),
                'attempt_id_format')

        # F. _parse_canonical_decimal.
        assert_structured(
            evidence.ValidationError,
            lambda: evidence._parse_canonical_decimal(
                huge_negative, 'custom_decimal_code'),
            'custom_decimal_code')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence._parse_canonical_decimal(
                -huge_negative, 'custom_decimal_code'),
            'custom_decimal_code')
        self.assertEqual(evidence._parse_canonical_decimal('0', 'x'), 0)
        self.assertEqual(evidence._parse_canonical_decimal('42', 'x'), 42)
        for bad in ('-1', '+1', ' 1', '01', '４２'):
            assert_structured(
                evidence.ValidationError,
                lambda bad=bad: evidence._parse_canonical_decimal(
                    bad, 'custom_decimal_code'),
                'custom_decimal_code')

        # G. Directly equivalent validation diagnostic helpers.
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.require_seq_id(huge_negative),
            'seq_format')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.require_hex64(huge_negative, 'digest'),
            'digest_format')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence._measurement_lock_path_for(
                huge_negative, 'hostA'),
            'measurement_lock_uid_invalid')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence._measurement_lock_path_for(
                1000, huge_negative),
            'host_identity_invalid')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.require_utc_timestamp(
                huge_negative, 'started'),
            'calendar_timestamp_invalid')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.decode_relpath(huge_negative),
            'path_encoding_invalid')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence.canonical_root_string(huge_negative),
            'campaign_root_not_absolute')
        assert_structured(
            evidence.LockRefusal,
            lambda: evidence.initialize_campaign_root(huge_negative),
            'campaign_root_not_canonical')
        assert_structured(
            evidence.ValidationError,
            lambda: evidence._validate_attempt_dir_path(huge_negative),
            'attempt_path_invalid')

class TestTask2LocksAndAuthority(unittest.TestCase):
    def setUp(self):
        self.base = Base(self)
        self.base.setUp()
        self.root = self.base.root

    def tearDown(self):
        self.base.tearDown()

    def test_root_lock_lifecycle_missing_multilink_symlink(self):
        lock = evidence.acquire_campaign_lock(self.root, 'exclusive')
        self.assertFalse(os.get_inheritable(lock.fd))
        self.assertEqual(lock.identity()['nlink'], 1)
        lock.release()
        shared = evidence.acquire_campaign_lock(self.root, 'shared')
        shared.release()
        # established root missing lock refuses and does not recreate
        write_file(os.path.join(self.root, 'preregistration.txt'), b'x')
        os.unlink(os.path.join(self.root, 'writer.lock'))
        with self.assertRaises(evidence.LockRefusal) as cm:
            evidence.acquire_campaign_lock(self.root, 'exclusive')
        self.assertEqual(cm.exception.code, 'lock_missing_established_campaign')
        self.assertFalse(os.path.exists(os.path.join(self.root, 'writer.lock')))
        # symlink lock
        other = os.path.join(self.base.test_dir, 'other.lock')
        write_file(other, b'')
        os.symlink(other, os.path.join(self.root, 'writer.lock'))
        with self.assertRaises(evidence.LockRefusal) as cm:
            evidence.acquire_campaign_lock(self.root, 'exclusive')
        self.assertEqual(cm.exception.code, 'lock_unsupported_object')
        # multilink regular lock
        root2 = os.path.join(self.base.test_dir, 'multilink_root')
        os.mkdir(root2)
        lock2 = os.path.join(root2, 'writer.lock')
        write_file(lock2, b'')
        os.link(lock2, os.path.join(root2, 'lock-alias'))
        with self.assertRaises(evidence.LockRefusal) as cm:
            evidence.acquire_campaign_lock(root2, 'exclusive')
        self.assertEqual(cm.exception.code, 'lock_multilink')
        # fstat failure is structured LockRefusal
        root3 = os.path.join(self.base.test_dir, 'fstat_root')
        evidence.initialize_campaign_root(root3).release()
        def bad_fstat(fd):
            raise OSError('fstat eio')
        with mock.patch.object(evidence.os, 'fstat', side_effect=bad_fstat):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence.acquire_campaign_lock(root3, 'exclusive')
        self.assertEqual(cm.exception.code, 'lock_fstat_failed')

    def test_initialize_campaign_root_structured_errors(self):
        # Enumeration failure on a pre-existing root is structured.
        with mock.patch.object(evidence.os, 'listdir',
                               side_effect=PermissionError('denied')):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence.initialize_campaign_root(self.root)
        self.assertEqual(cm.exception.code, 'campaign_root_enumeration_failed')
        # lstat failure is structured rather than treated as absence.
        missing_root = os.path.join(self.base.test_dir, 'missing_root')
        real_lstat = os.lstat
        def deny_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(missing_root):
                raise PermissionError('denied')
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat', side_effect=deny_lstat):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence.initialize_campaign_root(missing_root)
        self.assertEqual(cm.exception.code, 'campaign_root_inspection_failed')

    def test_lock_contention_and_shared_compatibility_subprocess(self):
        code = (
            "import sys; sys.path.insert(0, %r); import evidence; "
            "\nroot, mode = sys.argv[1], sys.argv[2]\n"
            "try:\n"
            " l = evidence.acquire_campaign_lock(root, mode); print('ACQUIRED'); l.release(); sys.exit(0)\n"
            "except evidence.EvidenceError as e:\n"
            " print(e.code); sys.exit(3)\n"
        ) % PILOT_DIR
        # parent holds exclusive: child exclusive and shared both refuse
        lock = evidence.acquire_campaign_lock(self.root, 'exclusive')
        for mode in ('exclusive', 'shared'):
            p = subprocess.run([sys.executable, '-B', '-c', code, self.root, mode],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
            self.assertIn('lock_busy', p.stdout)
        lock.release()
        # parent holds shared: child shared succeeds, child exclusive refuses
        shared = evidence.acquire_campaign_lock(self.root, 'shared')
        p = subprocess.run([sys.executable, '-B', '-c', code, self.root, 'shared'],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn('ACQUIRED', p.stdout)
        p = subprocess.run([sys.executable, '-B', '-c', code, self.root, 'exclusive'],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        shared.release()

    def test_measurement_lock_paths_and_synthetic_locking(self):
        p1 = evidence._measurement_lock_path_for(1000, 'hostA')
        self.assertEqual(p1, '/tmp/seqvex-gb-scaling-pilot-measure-1000-hostA.lock')
        with self.assertRaises(evidence.ValidationError):
            evidence._measurement_lock_path_for(1000, 'bad/name')
        with self.assertRaises(evidence.ValidationError):
            evidence._measurement_lock_path_for(-1, 'hostA')
        # Operational canonical path derives euid and host identity only.
        with mock.patch.object(evidence.os, 'geteuid', return_value=1000), \
                mock.patch.object(evidence, '_machine_id_digest',
                                  return_value='hostdigest'):
            self.assertEqual(
                evidence.canonical_measurement_lock_path(),
                evidence._measurement_lock_path_for(1000, 'hostdigest'))
        mpath = os.path.join(self.base.test_dir, 'measurement.lock')
        ml = evidence._acquire_synthetic_measurement_lock(mpath)
        self.assertFalse(os.get_inheritable(ml.fd))
        ml.release()
        ml = evidence._acquire_synthetic_measurement_lock(mpath)
        ml.release()
        # Ordered acquisition uses the canonical operational path without a
        # caller-provided path override (patched here to a synthetic path).
        with mock.patch.object(evidence, 'canonical_measurement_lock_path',
                               return_value=mpath):
            cl, ml2 = evidence.acquire_ordered_locks(self.root)
            self.assertEqual(ml2.path, mpath)
            self.assertFalse(os.get_inheritable(ml2.fd))
            cl.release()
            ml2.release()
        cl2, ml3 = evidence._acquire_ordered_synthetic_locks(self.root, mpath)
        cl2.release()
        ml3.release()

    def test_ordered_lock_acquisition_failure_releases_campaign_lock(self):
        mpath = os.path.join(self.base.test_dir, 'held_measurement.lock')
        holder_code = (
            "import sys; sys.path.insert(0, %r); import evidence\n"
            "l = evidence._acquire_synthetic_measurement_lock(sys.argv[1])\n"
            "print('READY', flush=True)\n"
            "sys.stdin.read()\n"
            "l.release()\n"
        ) % PILOT_DIR
        proc = subprocess.Popen(
            [sys.executable, '-B', '-c', holder_code, mpath],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
        try:
            ready = proc.stdout.readline().strip()
            self.assertEqual(ready, 'READY')
            with mock.patch.object(evidence, 'canonical_measurement_lock_path',
                                   return_value=mpath):
                with self.assertRaises(evidence.LockRefusal) as cm:
                    evidence.acquire_ordered_locks(self.root)
            self.assertEqual(cm.exception.code, 'lock_busy')
        finally:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=10)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        # Campaign lock must have been released after measurement failure.
        lock = evidence.acquire_campaign_lock(self.root, 'exclusive')
        lock.release()

    def test_measurement_lock_primitive_failures(self):
        mdir = self.base.test_dir
        # Creation file-sync failure is not swallowed.
        mpath = os.path.join(mdir, 'sync_fail.lock')
        with mock.patch.object(evidence, '_fsync_fd',
                               side_effect=OSError('sync eio')):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence._acquire_synthetic_measurement_lock(mpath)
        self.assertEqual(cm.exception.code, 'measurement_lock_sync_failed')
        self.assertTrue(os.path.exists(mpath))
        os.unlink(mpath)
        # Parent directory sync failure.
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=OSError('parent eio')):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence._acquire_synthetic_measurement_lock(mpath)
        self.assertEqual(cm.exception.code,
                         'measurement_lock_parent_sync_failed')
        self.assertTrue(os.path.exists(mpath))
        os.unlink(mpath)
        # lstat failure on the lock path itself.
        real_lstat = os.lstat
        def deny_lock_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(mpath):
                raise PermissionError('denied')
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=deny_lock_lstat):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence._acquire_synthetic_measurement_lock(mpath)
        self.assertEqual(cm.exception.code, 'measurement_lock_lstat_failed')
        # Open failure on an existing lock path.
        write_file(mpath, b'')
        with mock.patch.object(evidence.os, 'open',
                               side_effect=PermissionError('denied')):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence._acquire_synthetic_measurement_lock(mpath)
        self.assertEqual(cm.exception.code, 'measurement_lock_open_failed')
        # fstat failure.
        with mock.patch.object(evidence.os, 'fstat',
                               side_effect=OSError('fstat eio')):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence._acquire_synthetic_measurement_lock(mpath)
        self.assertEqual(cm.exception.code, 'measurement_lock_fstat_failed')
        # Existing symlink and multi-link objects are refused.
        sym = os.path.join(mdir, 'sym.lock')
        os.symlink(mpath, sym)
        with self.assertRaises(evidence.LockRefusal) as cm:
            evidence._acquire_synthetic_measurement_lock(sym)
        self.assertEqual(cm.exception.code,
                         'measurement_lock_unsupported_object')
        multi = os.path.join(mdir, 'multi.lock')
        write_file(multi, b'')
        os.link(multi, multi + '.alias')
        with self.assertRaises(evidence.LockRefusal) as cm:
            evidence._acquire_synthetic_measurement_lock(multi)
        self.assertEqual(cm.exception.code, 'measurement_lock_multilink')
        # Bounded subprocess contention on a synthetic measurement lock.
        held = evidence._acquire_synthetic_measurement_lock(mpath)
        code = (
            "import sys; sys.path.insert(0, %r); import evidence\n"
            "try:\n"
            " l = evidence._acquire_synthetic_measurement_lock(sys.argv[1])\n"
            " print('ACQUIRED'); l.release(); sys.exit(0)\n"
            "except evidence.EvidenceError as e:\n"
            " print(e.code); sys.exit(3)\n"
        ) % PILOT_DIR
        p = subprocess.run([sys.executable, '-B', '-c', code, mpath],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        self.assertIn('lock_busy', p.stdout)
        held.release()
        # Cleanup/lifetime: reacquisition after release succeeds.
        again = evidence._acquire_synthetic_measurement_lock(mpath)
        again.release()
        # Creation close failure is structured and closed exactly once.
        close_path = os.path.join(mdir, 'close_fail.lock')
        close_calls = []
        real_close = os.close
        def bad_create_close(fd):
            close_calls.append(fd)
            real_close(fd)
            raise OSError('lock close eio')
        with mock.patch.object(evidence, '_close_fd',
                               side_effect=bad_create_close):
            with self.assertRaises(evidence.LockRefusal) as cm:
                evidence._acquire_synthetic_measurement_lock(close_path)
        self.assertEqual(cm.exception.code, 'measurement_lock_close_failed')
        self.assertEqual(len(close_calls), 1)

    def test_fixed_authority_corruption_and_self_digest_rejection(self):
        ev = self.base.make_campaign_evidence()
        prereg_path = os.path.join(self.root, 'preregistration.txt')
        write_file(prereg_path, ev['prereg'][:-5])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_fixed_authority_file(prereg_path, 'preregistration')
        self.assertEqual(cm.exception.code, 'authority_record_malformed')
        self.assertEqual(read_file(prereg_path), ev['prereg'][:-5])
        # Self digest fields are forbidden with valid recomputed checksums.
        fields = evidence.parse_checksummed_fields(
            ev['prereg'], repeated_keys={'capture'})
        bad_prereg = evidence.serialize_checksummed_fields(
            fields + [('campaign_id', H('self'))],
            repeated_keys={'capture'})
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_preregistration_bytes(bad_prereg)
        self.assertEqual(cm.exception.code,
                         'preregistration_self_digest_forbidden')
        approval_fields = evidence.parse_checksummed_fields(ev['approval'])
        bad_approval = evidence.serialize_checksummed_fields(
            approval_fields + [('approval_sha256', H('self'))])
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_approval_bytes(bad_approval)
        self.assertEqual(cm.exception.code, 'approval_self_digest_forbidden')
        auth = evidence.build_authorization_bytes(
            approval_bytes=ev['approval'], campaign_root=self.root, seq_id='01',
            cell_sha256=H('cell'), prior_attempt_id='attempt-1',
            prior_evidence_binding=H('prior'),
            authorization_kind='exclude_only',
            reason_code='interrupted_or_incomplete',
            authorization_ref='auth-1',
            created_utc='2026-12-21T12:00:00Z')
        auth_fields = evidence.parse_checksummed_fields(auth)
        bad_auth = evidence.serialize_checksummed_fields(
            auth_fields[:-1] + [('authorization_sha256', H('self')),
                                auth_fields[-1]])
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_authorization_bytes(bad_auth)
        self.assertEqual(cm.exception.code,
                         'authorization_self_digest_forbidden')
        approval_path = os.path.join(self.root, 'RELEASE_APPROVED')
        write_file(approval_path, ev['approval'][:-7])
        with self.assertRaises(evidence.AuthorityCorruption):
            evidence.validate_fixed_authority_file(approval_path, 'approval')
        self.assertEqual(read_file(approval_path), ev['approval'][:-7])

    def test_content_addressed_authority_corruption(self):
        ev = self.base.make_campaign_evidence()
        auth_dir = os.path.join(self.root, 'authorizations')
        os.makedirs(auth_dir)
        authorization = evidence.build_authorization_bytes(
            approval_bytes=ev['approval'], campaign_root=self.root, seq_id='01',
            cell_sha256=H('cell'), prior_attempt_id='attempt-1',
            prior_evidence_binding=H('prior'),
            authorization_kind='exclude_only',
            reason_code='interrupted_or_incomplete',
            authorization_ref='auth-1',
            created_utc='2026-12-21T12:00:00Z')
        valid = os.path.join(
            auth_dir,
            evidence.content_addressed_name('authorization', authorization))
        write_file(valid, authorization)
        rec = evidence.validate_content_addressed_file(
            valid, 'authorization', approval_bytes=ev['approval'],
            expected_root=self.root)
        self.assertEqual(rec['sha256'],
                         hashlib.sha256(authorization).hexdigest())
        scan = evidence.scan_content_addressed_namespace(
            auth_dir, 'authorization', approval_bytes=ev['approval'],
            expected_root=self.root)
        self.assertEqual(list(scan['files']), [os.path.basename(valid)])
        self.assertEqual(scan['files'][os.path.basename(valid)]['parsed']['seq_id'],
                         '01')
        # Wrong-schema but checksummed/filename-matched file is not authority.
        wrong_data = evidence.serialize_checksummed_fields(
            [('schema', 'test-v1'), ('x', '1')])
        wrong = os.path.join(
            auth_dir,
            evidence.content_addressed_name('authorization', wrong_data))
        write_file(wrong, wrong_data)
        framing = evidence.validate_content_addressed_framing(
            wrong, 'authorization')
        self.assertEqual(framing['sha256'],
                         hashlib.sha256(wrong_data).hexdigest())
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_content_addressed_file(
                wrong, 'authorization', approval_bytes=ev['approval'])
        self.assertEqual(cm.exception.code, 'authority_record_schema_invalid')
        # Corrupt checksum with matching filename digest; bytes preserved.
        bad_data = evidence.serialize_checksummed_fields(
            [('schema', 'test-v1'), ('x', '1')]).replace(b'x=1', b'x=2')
        bad_name = os.path.join(
            auth_dir,
            evidence.content_addressed_name('authorization', bad_data))
        write_file(bad_name, bad_data)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_content_addressed_file(
                bad_name, 'authorization', approval_bytes=ev['approval'])
        self.assertEqual(cm.exception.code, 'authority_record_malformed')
        self.assertEqual(read_file(bad_name), bad_data)
        # Truncated file with matching digest name.
        trunc_data = authorization[:-4]
        trunc = os.path.join(
            auth_dir,
            evidence.content_addressed_name('authorization', trunc_data))
        write_file(trunc, trunc_data)
        with self.assertRaises(evidence.AuthorityCorruption):
            evidence.validate_content_addressed_file(
                trunc, 'authorization', approval_bytes=ev['approval'])
        # Filename digest mismatch (valid content under wrong name).
        mismatch = os.path.join(
            auth_dir,
            evidence.content_addressed_name('authorization', b'other'))
        write_file(mismatch, authorization)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_content_addressed_file(
                mismatch, 'authorization', approval_bytes=ev['approval'])
        self.assertEqual(cm.exception.code,
                         'authority_record_filename_digest_mismatch')
        # Symlink object refused.
        sym = os.path.join(
            auth_dir,
            evidence.content_addressed_name('authorization', b'sym'))
        os.symlink(valid, sym)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_content_addressed_file(
                sym, 'authorization', approval_bytes=ev['approval'])
        self.assertEqual(cm.exception.code,
                         'authority_record_unsupported_object')
        # Namespace scan refuses unexpected/corrupt files without modifying.
        with self.assertRaises(evidence.AuthorityCorruption):
            evidence.scan_content_addressed_namespace(
                auth_dir, 'authorization', approval_bytes=ev['approval'])
        self.assertTrue(os.path.exists(bad_name))
        # Deferred schema requires an explicit validator; framing alone is not
        # authoritative acceptance.
        dec_dir = os.path.join(self.root, 'decisions')
        os.makedirs(dec_dir)
        dec_data = evidence.serialize_checksummed_fields(
            [('schema', 'deferred-decision-v1')])
        dec = os.path.join(
            dec_dir, evidence.content_addressed_name('decision', dec_data))
        write_file(dec, dec_data)
        evidence.validate_content_addressed_framing(dec, 'decision')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.validate_content_addressed_file(dec, 'decision')
        self.assertEqual(cm.exception.code, 'authority_validator_required')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.scan_content_addressed_namespace(dec_dir, 'decision')
        self.assertEqual(cm.exception.code, 'authority_validator_required')

    def test_authority_publication_directory_sync_and_no_overwrite(self):
        auth_dir = os.path.join(self.root, 'authorizations')
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=OSError('sync boom')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.create_directory_exclusive(self.root, 'authorizations')
            self.assertEqual(cm.exception.code, 'directory_parent_sync_failed')
            self.assertTrue(os.path.isdir(auth_dir))
        root2 = os.path.join(self.base.test_dir, 'authority_root')
        evidence.initialize_campaign_root(root2).release()
        d = evidence.create_directory_exclusive(root2, 'decisions')
        p = os.path.join(d, 'decision-' + H('data') + '.txt')
        r = evidence.publish_immutable_authority_file(p, b'data')
        self.assertTrue(r['readback_verified'])
        with self.assertRaises(evidence.PublicationError) as cm:
            evidence.publish_immutable_authority_file(p, b'data2')
        self.assertEqual(cm.exception.code, 'file_exists_no_overwrite')
        self.assertEqual(read_file(p), b'data')

    def test_authority_durability_reestablishment(self):
        ev = self.base.make_campaign_evidence()
        rels = ['preregistration.txt', 'candidate/source-bundle.txt']
        expected = {
            'preregistration.txt': hashlib.sha256(ev['prereg']).hexdigest(),
            'candidate/source-bundle.txt':
                hashlib.sha256(ev['bundle_bytes']).hexdigest(),
        }
        dir_calls = []
        file_calls = []
        def record_dir(path):
            dir_calls.append(path)
            return REAL_FSYNC_DIR(path)
        def record_file(path, *, expected_sha256=None):
            file_calls.append(path)
            return real_reest(path, expected_sha256=expected_sha256)
        real_reest = evidence.reestablish_file_durability
        with mock.patch.object(evidence, '_fsync_dir', side_effect=record_dir), \
                mock.patch.object(evidence, 'reestablish_file_durability',
                                  side_effect=record_file):
            res = evidence.reestablish_authority_durability(
                self.root, rels, expected_sha256=expected)
        self.assertTrue(res['ok'])
        self.assertEqual(sorted(res['files']), sorted(rels))
        self.assertEqual(len(file_calls), len(rels))
        self.assertEqual(len(set(file_calls)), len(rels))
        normalized_dirs = {os.path.abspath(p) for p in dir_calls}
        self.assertIn(os.path.abspath(self.root), normalized_dirs)
        self.assertIn(os.path.abspath(os.path.join(self.root, 'candidate')),
                      normalized_dirs)
        self.assertEqual(
            read_file(os.path.join(self.root, 'preregistration.txt')),
            ev['prereg'])
        # Containing-directory sync failure is structured and preserves bytes.
        candidate_dir = os.path.join(self.root, 'candidate')
        def fail_candidate_dir(path):
            if os.path.abspath(path) == os.path.abspath(candidate_dir):
                raise OSError('candidate dir sync eio')
            return REAL_FSYNC_DIR(path)
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_candidate_dir):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_authority_durability(
                    self.root, ['candidate/source-bundle.txt'],
                    expected_sha256={
                        'candidate/source-bundle.txt':
                            expected['candidate/source-bundle.txt']})
        self.assertEqual(cm.exception.code, 'authority_directory_sync_failed')
        self.assertEqual(
            read_file(os.path.join(self.root, 'candidate',
                                   'source-bundle.txt')),
            ev['bundle_bytes'])
        # Expected digest mismatch refuses before mutation.
        with self.assertRaises(evidence.PublicationError) as cm:
            evidence.reestablish_authority_durability(
                self.root, ['preregistration.txt'],
                expected_sha256={'preregistration.txt': H('wrong')})
        self.assertEqual(cm.exception.code,
                         'authority_durability_expected_mismatch')
        # File-level fsync, close and readback failures.
        path = os.path.join(self.root, 'authority.txt')
        write_file(path, b'authority bytes')
        with mock.patch.object(evidence, '_fsync_fd',
                               side_effect=OSError('fsync eio')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_file_durability(path)
        self.assertEqual(cm.exception.code, 'durability_fsync_failed')
        close_calls = []
        real_close = os.close
        def bad_close(fd):
            close_calls.append(fd)
            real_close(fd)
            raise OSError('close eio')
        with mock.patch.object(evidence, '_close_fd', side_effect=bad_close):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_file_durability(path)
        self.assertEqual(cm.exception.code, 'durability_close_failed')
        self.assertEqual(len(close_calls), 1)
        with mock.patch.object(evidence, '_read_published_bytes',
                               side_effect=OSError('readback eio')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_file_durability(path)
        self.assertEqual(cm.exception.code, 'durability_readback_failed')
        with self.assertRaises(evidence.PublicationError) as cm:
            evidence.reestablish_file_durability(
                path, expected_sha256=H('wrong'))
        self.assertEqual(cm.exception.code, 'durability_readback_mismatch')
        # Post-directory synchronization revalidation failure is structured.
        real_read_regular = evidence._read_regular_bytes
        reval_calls = []
        def fail_revalidation(path, *, label='file',
                              missing_is_indeterminate=False,
                              expected_identity=None):
            reval_calls.append(path)
            if len(reval_calls) == 2:
                raise evidence.IndeterminateError(
                    'revalidation_read_failed', 'injected revalidation failure')
            return real_read_regular(
                path, label=label,
                missing_is_indeterminate=missing_is_indeterminate,
                expected_identity=expected_identity)
        with mock.patch.object(evidence, '_read_regular_bytes',
                               side_effect=fail_revalidation):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_authority_durability(
                    self.root, ['preregistration.txt'],
                    expected_sha256={
                        'preregistration.txt': expected['preregistration.txt']})
        self.assertEqual(cm.exception.code, 'authority_revalidation_failed')
        self.assertEqual(cm.exception.details.get('cause_code'),
                         'revalidation_read_failed')
        self.assertEqual(
            read_file(os.path.join(self.root, 'preregistration.txt')),
            ev['prereg'])


class TestTask3AttemptsAndPublication(unittest.TestCase):
    def setUp(self):
        self.base = Base(self)
        self.base.setUp()
        self.root = self.base.root

    def tearDown(self):
        self.base.tearDown()

    def make_reservation(self, name='reserve', **kw):
        root = os.path.join(self.base.test_dir, name)
        evidence.initialize_campaign_root(root).release()
        fields = self.base.identity_fields(campaign_root=root, **kw)
        return root, fields

    def make_complete_attempt(self, name, capture_kind='legacy', **kw):
        root, fields = self.make_reservation(name)
        res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        mf = self.base.create_attempt_files(res, capture_kind=capture_kind,
                                            **kw)
        evidence.publish_attempt_manifest(
            res.attempt_dir, capture_kind=capture_kind,
            manifest_fields=mf)
        return root, res, mf

    def test_short_partial_writes_complete_single_close_and_failures(self):
        root = os.path.join(self.base.test_dir, 'pub')
        evidence.initialize_campaign_root(root).release()
        path = os.path.join(root, 'file.bin')
        calls = []
        real_write = os.write
        def partial(fd, chunk):
            calls.append(len(chunk))
            return real_write(fd, bytes(chunk)[:3])
        with mock.patch.object(evidence, '_write_once', side_effect=partial):
            r = evidence.publish_new_file(path, b'abcdefgh')
        self.assertTrue(r['readback_verified'])
        self.assertEqual(read_file(path), b'abcdefgh')
        self.assertGreater(len(calls), 1)
        # partial write failure preserves bytes
        path2 = os.path.join(root, 'partial.bin')
        write_calls = []
        def fail_after_one(fd, chunk):
            if len(write_calls) == 0:
                write_calls.append(1)
                return real_write(fd, bytes(chunk)[:2])
            raise OSError('write eio')
        with mock.patch.object(evidence, '_write_once',
                               side_effect=fail_after_one):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path2, b'abcdef')
        self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        self.assertTrue(os.path.exists(path2))
        self.assertEqual(read_file(path2), b'ab')
        # zero-progress write is refused and preserves the empty file.
        path_zero = os.path.join(root, 'zero.bin')
        with mock.patch.object(evidence, '_write_once', return_value=0):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path_zero, b'abcdef')
        self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        self.assertTrue(os.path.exists(path_zero))
        self.assertEqual(read_file(path_zero), b'')
        # open failure is structured and creates nothing.
        path_open = os.path.join(root, 'open.bin')
        with mock.patch.object(evidence, '_open_exclusive',
                               side_effect=PermissionError('denied')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path_open, b'content')
        self.assertEqual(cm.exception.code, 'file_open_failed')
        self.assertFalse(os.path.exists(path_open))
        # fsync failure preserves bytes
        path3 = os.path.join(root, 'fsync.bin')
        with mock.patch.object(evidence, '_fsync_fd',
                               side_effect=OSError('fsync eio')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path3, b'content')
        self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        self.assertTrue(os.path.exists(path3))
        # close failure: exactly one close attempt, no retry, no ack
        path4 = os.path.join(root, 'close.bin')
        close_count = []
        real_close = os.close
        def bad_close(fd):
            close_count.append(fd)
            real_close(fd)
            raise OSError('close eio')
        with mock.patch.object(evidence, '_close_fd', side_effect=bad_close):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path4, b'content')
        self.assertEqual(cm.exception.code, 'file_close_failed')
        self.assertEqual(len(close_count), 1)
        # cleanup failure during write-error handling preserves primary error
        path_cleanup = os.path.join(root, 'cleanup.bin')
        cleanup_calls = []
        def bad_cleanup_close(fd):
            cleanup_calls.append(fd)
            real_close(fd)
            raise OSError('cleanup close eio')
        with mock.patch.object(evidence, '_write_once',
                               side_effect=OSError('write eio')), \
                mock.patch.object(evidence, '_close_fd',
                                  side_effect=bad_cleanup_close):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path_cleanup, b'content')
        self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        self.assertEqual(len(cleanup_calls), 1)
        self.assertTrue(os.path.exists(path_cleanup))
        # parent directory sync failure: visible file preserved, no ack
        path5 = os.path.join(root, 'parentsync.bin')
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=OSError('dir eio')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path5, b'content')
        self.assertEqual(cm.exception.code, 'file_parent_sync_failed')
        self.assertTrue(cm.exception.details.get('visible'))
        self.assertEqual(read_file(path5), b'content')
        # readback mismatch
        path6 = os.path.join(root, 'readback.bin')
        with mock.patch.object(evidence, '_read_published_bytes',
                               return_value=b'wrong'):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_new_file(path6, b'content',
                                          sync_parent=False)
        self.assertEqual(cm.exception.code, 'file_readback_mismatch')
        # Directory close failure surfaces as OSError rather than disappearing.
        dir_close_calls = []
        def bad_dir_close(fd):
            dir_close_calls.append(fd)
            real_close(fd)
            raise OSError('dir close eio')
        with mock.patch.object(evidence, '_close_fd',
                               side_effect=bad_dir_close):
            with self.assertRaises(OSError):
                evidence._fsync_dir(root)
        self.assertEqual(len(dir_close_calls), 1)

    def test_reserve_attempt_path_durable_identity_and_no_reuse(self):
        root, fields = self.make_reservation('r1')
        witness = []
        res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        witness.append('launched-only-if-success')
        self.assertTrue(res.launch_eligible)
        self.assertEqual(os.path.relpath(res.attempt_dir, root),
                         'capture-01/attempt-1')
        identity_path = os.path.join(res.attempt_dir, 'attempt-identity.txt')
        self.assertTrue(os.path.exists(identity_path))
        parsed = evidence.parse_attempt_identity_bytes(read_file(identity_path))
        self.assertEqual(parsed['attempt_id'], 'attempt-1')
        self.assertEqual(
            hashlib.sha256(read_file(identity_path)).hexdigest(),
            res.identity_sha256)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        self.assertEqual(cm.exception.code, 'attempt_reservation_exists')
        self.assertEqual(len(witness), 1)

    def test_prelaunch_sync_failures_no_launch_and_preservation(self):
        # 1. identity fsync failure after exclusive reservation
        root, fields = self.make_reservation('sync_identity')
        witness = []
        caught = None
        with mock.patch.object(evidence, '_fsync_fd',
                               side_effect=OSError('identity fsync')):
            try:
                evidence.reserve_attempt(root, '01', 'attempt-1', fields)
                witness.append('should-not-happen')
            except evidence.ReservationPersistenceError as e:
                caught = e
        self.assertIsNotNone(caught)
        self.assertFalse(caught.launch_eligible)
        attempt = os.path.join(root, 'capture-01', 'attempt-1')
        self.assertTrue(os.path.isdir(attempt))
        self.assertEqual(witness, [])
        with self.assertRaises(evidence.ValidationError):
            evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        # 2. failure syncing capture directory for new attempt entry
        root2, fields2 = self.make_reservation('sync_attempt_dir')
        capture2 = os.path.join(root2, 'capture-01')
        def fail_capture(path):
            if os.path.abspath(path) == os.path.abspath(capture2):
                raise OSError('capture dir sync')
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_capture):
            with self.assertRaises(evidence.ReservationPersistenceError) as cm:
                evidence.reserve_attempt(root2, '01', 'attempt-1', fields2)
        self.assertFalse(cm.exception.launch_eligible)
        self.assertTrue(os.path.isdir(os.path.join(capture2, 'attempt-1')))
        # 3. failure syncing attempt directory after identity publication
        root3, fields3 = self.make_reservation('sync_attempt_identity_dir')
        attempt3 = os.path.join(root3, 'capture-01', 'attempt-1')
        def fail_on_attempt_dir(path):
            if os.path.abspath(path) == os.path.abspath(attempt3):
                raise OSError('attempt dir sync')
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_on_attempt_dir):
            with self.assertRaises(evidence.ReservationPersistenceError) as cm:
                evidence.reserve_attempt(root3, '01', 'attempt-1', fields3)
        self.assertFalse(cm.exception.launch_eligible)
        self.assertTrue(cm.exception.identity_published)
        self.assertTrue(os.path.exists(
            os.path.join(attempt3, 'attempt-identity.txt')))
        # 4. failure syncing campaign root for new capture dir entry
        root4, fields4 = self.make_reservation('sync_root_capture')
        def fail_root(path):
            if os.path.abspath(path) == os.path.abspath(root4):
                raise OSError('root sync')
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_root):
            with self.assertRaises(evidence.ReservationPersistenceError) as cm:
                evidence.reserve_attempt(root4, '01', 'attempt-1', fields4)
        self.assertFalse(cm.exception.launch_eligible)
        self.assertTrue(os.path.isdir(os.path.join(root4, 'capture-01')))
        # 5. post-identity capture-dir synchronization failure
        root5, fields5 = self.make_reservation('sync_capture_after_identity')
        capture5 = os.path.join(root5, 'capture-01')
        attempt5 = os.path.join(capture5, 'attempt-1')
        calls5 = {'n': 0}
        def fail_second_capture(path):
            if os.path.abspath(path) == os.path.abspath(capture5):
                calls5['n'] += 1
                if calls5['n'] >= 2:
                    raise OSError('post-identity capture sync')
            return REAL_FSYNC_DIR(path)
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_second_capture):
            with self.assertRaises(evidence.ReservationPersistenceError) as cm:
                evidence.reserve_attempt(root5, '01', 'attempt-1', fields5)
        self.assertFalse(cm.exception.launch_eligible)
        self.assertTrue(cm.exception.identity_published)
        self.assertEqual(cm.exception.details.get('failed_dir'), capture5)
        self.assertTrue(os.path.exists(
            os.path.join(attempt5, 'attempt-identity.txt')))
        # 6. post-identity campaign-root synchronization failure
        root6, fields6 = self.make_reservation('sync_root_after_identity')
        capture6 = os.path.join(root6, 'capture-01')
        attempt6 = os.path.join(capture6, 'attempt-1')
        calls6 = {'n': 0}
        def fail_second_root_after_identity(path):
            if os.path.abspath(path) == os.path.abspath(root6):
                calls6['n'] += 1
                if calls6['n'] >= 2:
                    raise OSError('post-identity root sync')
            return REAL_FSYNC_DIR(path)
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_second_root_after_identity):
            with self.assertRaises(evidence.ReservationPersistenceError) as cm:
                evidence.reserve_attempt(root6, '01', 'attempt-1', fields6)
        self.assertFalse(cm.exception.launch_eligible)
        self.assertTrue(cm.exception.identity_published)
        self.assertEqual(cm.exception.details.get('failed_dir'), root6)
        self.assertTrue(os.path.exists(
            os.path.join(attempt6, 'attempt-identity.txt')))

    def test_required_artifact_set_manifest_publication_and_durability(self):
        root, fields = self.make_reservation('manifest')
        res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        manifest_fields = self.base.create_attempt_files(res)
        result = evidence.publish_attempt_manifest(
            res.attempt_dir, capture_kind='legacy',
            manifest_fields=manifest_fields)
        self.assertTrue(result['structurally_complete'])
        self.assertTrue(result['acknowledged'])
        manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
        manifest = evidence.parse_attempt_manifest_bytes(read_file(manifest_path))
        self.assertEqual(manifest['attempt_id'], 'attempt-1')
        self.assertEqual(set(manifest['artifacts']),
                         evidence.required_artifacts_for_kind('legacy'))
        self.assertEqual(
            evidence.classify_attempt_structural_state(res.attempt_dir)['state'],
            'structurally_complete')
        # Capture-kind required artifact sets are explicit and checked.
        legacy = evidence.required_artifacts_for_kind('legacy')
        profile = evidence.required_artifacts_for_kind('profile')
        self.assertIn('child.txt', legacy)
        self.assertIn('validation.txt', legacy)
        self.assertTrue(legacy.issubset(profile))
        self.assertIn('perf.data', profile)
        self.assertTrue(evidence.required_artifacts_for_kind('timing'))
        self.assertTrue(evidence.required_artifacts_for_kind('memory'))
        with self.assertRaises(evidence.ValidationError):
            evidence.required_artifacts_for_kind('unknown-kind')
        # Profile capture kind publishes with its full required set.
        root_prof, fields_prof = self.make_reservation('profile_manifest')
        res_prof = evidence.reserve_attempt(
            root_prof, '01', 'attempt-1', fields_prof)
        mf_prof = self.base.create_attempt_files(
            res_prof, capture_kind='profile')
        evidence.publish_attempt_manifest(
            res_prof.attempt_dir, capture_kind='profile',
            manifest_fields=mf_prof)
        self.assertEqual(
            evidence.classify_attempt_structural_state(
                res_prof.attempt_dir)['state'], 'structurally_complete')
        # manifest-already-exists no overwrite
        with self.assertRaises(evidence.PublicationError) as cm:
            evidence.publish_attempt_manifest(
                res.attempt_dir, capture_kind='legacy',
                manifest_fields=manifest_fields)
        self.assertEqual(cm.exception.code, 'manifest_already_exists')
        # extra file prevents publication
        root2, fields2 = self.make_reservation('manifest_extra')
        res2 = evidence.reserve_attempt(root2, '01', 'attempt-1', fields2)
        mf2 = self.base.create_attempt_files(res2)
        write_file(os.path.join(res2.attempt_dir, 'extra.tmp'), b'x')
        with self.assertRaises(evidence.ValidationError):
            evidence.publish_attempt_manifest(
                res2.attempt_dir, capture_kind='legacy',
                manifest_fields=mf2)
        # missing child.txt prevents publication
        root3, fields3 = self.make_reservation('manifest_missing')
        res3 = evidence.reserve_attempt(root3, '01', 'attempt-1', fields3)
        mf3 = self.base.create_attempt_files(res3)
        os.unlink(os.path.join(res3.attempt_dir, 'child.txt'))
        with self.assertRaises(evidence.ValidationError):
            evidence.publish_attempt_manifest(
                res3.attempt_dir, capture_kind='legacy',
                manifest_fields=mf3)
        # missing validation.txt prevents publication
        root4, fields4 = self.make_reservation('manifest_no_validation')
        res4 = evidence.reserve_attempt(root4, '01', 'attempt-1', fields4)
        mf4 = self.base.create_attempt_files(res4)
        os.unlink(os.path.join(res4.attempt_dir, 'validation.txt'))
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.publish_attempt_manifest(
                res4.attempt_dir, capture_kind='legacy',
                manifest_fields=mf4)
        self.assertEqual(cm.exception.code, 'attempt_artifact_set_mismatch')
        # unsupported artifact object (symlink in required set) is refused.
        root5, fields5 = self.make_reservation('manifest_symlink_artifact')
        res5 = evidence.reserve_attempt(root5, '01', 'attempt-1', fields5)
        mf5 = self.base.create_attempt_files(res5)
        stdout_path = os.path.join(res5.attempt_dir, 'stdout.log')
        os.unlink(stdout_path)
        other = os.path.join(root5, 'other.txt')
        write_file(other, b'other')
        os.symlink(other, stdout_path)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.publish_attempt_manifest(
                res5.attempt_dir, capture_kind='legacy',
                manifest_fields=mf5)
        self.assertEqual(cm.exception.code,
                         'authority_record_unsupported_object')
        # extra directory object prevents publication.
        root6, fields6 = self.make_reservation('manifest_extra_dir')
        res6 = evidence.reserve_attempt(root6, '01', 'attempt-1', fields6)
        mf6 = self.base.create_attempt_files(res6)
        os.mkdir(os.path.join(res6.attempt_dir, 'weird-dir'))
        with self.assertRaises(evidence.ValidationError):
            evidence.publish_attempt_manifest(
                res6.attempt_dir, capture_kind='legacy',
                manifest_fields=mf6)

    def test_manifest_canonical_numeric_and_unknown_fields(self):
        root, res, _mf = self.make_complete_attempt('manifest_schema')
        manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
        data = read_file(manifest_path)
        evidence.parse_attempt_manifest_bytes(data)  # positive control
        repeated = {'artifact'}

        def mutate_field(name, new):
            def mutate(fields):
                return [(k, new if k == name else v) for k, v in fields]
            return reserialize(data, mutate, repeated_keys=repeated)

        # Derive the actual count so the leading-zero mutation is canonical+1.
        count_value = dict(evidence.parse_checksummed_fields(
            data, repeated_keys=repeated))['artifact_count']
        bad_count = mutate_field('artifact_count', '0' + count_value)
        bad_exit = mutate_field('exit_status', '00')
        for bad in (bad_exit, bad_count,
                    mutate_field('exit_status', '０')):
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_attempt_manifest_bytes(bad)
            self.assertEqual(cm.exception.code, 'manifest_int_field')

        def mutate_artifact(fields):
            out = []
            for k, v in fields:
                if k == 'artifact' and v.split(':')[0] == \
                        evidence.encode_relpath('validation.txt'):
                    parts = v.split(':')
                    parts[2] = '0' + parts[2]
                    v = ':'.join(parts)
                out.append((k, v))
            return out

        bad_artifact_size = reserialize(data, mutate_artifact,
                                        repeated_keys=repeated)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_manifest_bytes(bad_artifact_size)
        self.assertEqual(cm.exception.code, 'artifact_size_invalid')
        extra_field = reserialize(
            data, lambda fields: fields + [('extra_field', 'x')],
            repeated_keys=repeated)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_manifest_bytes(extra_field)
        self.assertEqual(cm.exception.code, 'manifest_unexpected_field')
        self_digest = reserialize(
            data, lambda fields: fields + [('manifest_sha256', H('self'))],
            repeated_keys=repeated)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_manifest_bytes(self_digest)
        self.assertEqual(cm.exception.code, 'manifest_self_digest_forbidden')

        def malformed_artifact(fields):
            out = []
            done = False
            for k, v in fields:
                if k == 'artifact' and not done:
                    out.append((k, 'bad-artifact-line'))
                    done = True
                else:
                    out.append((k, v))
            return out

        bad_artifact = reserialize(data, malformed_artifact,
                                   repeated_keys=repeated)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_manifest_bytes(bad_artifact)
        self.assertEqual(cm.exception.code, 'artifact_line_format')

    def test_valid_visible_after_publication_failure_and_reestablish(self):
        root, fields = self.make_reservation('visible')
        res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        mf = self.base.create_attempt_files(res)
        manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
        def fail_attempt_dir_sync(path):
            if os.path.abspath(path) == os.path.abspath(res.attempt_dir):
                raise OSError('final dir sync')
            return REAL_FSYNC_DIR(path)
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_attempt_dir_sync):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_attempt_manifest(
                    res.attempt_dir, capture_kind='legacy',
                    manifest_fields=mf)
        self.assertIn('manifest_visible', cm.exception.details)
        self.assertTrue(cm.exception.details['manifest_visible'])
        self.assertFalse(cm.exception.details['acknowledged'])
        self.assertTrue(os.path.exists(manifest_path))
        state = evidence.classify_attempt_structural_state(res.attempt_dir)
        self.assertEqual(state['state'], 'structurally_complete')
        self.assertTrue(state['scientifically_valid'])
        # no duplicate capture: same attempt id reserved/refused
        with self.assertRaises(evidence.ValidationError):
            evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        # re-establish success, deduplicating attempt-identity.txt
        synced = []
        real_reest = evidence.reestablish_file_durability
        def record_sync(path, *, expected_sha256=None):
            synced.append(os.path.basename(path))
            return real_reest(path, expected_sha256=expected_sha256)
        with mock.patch.object(evidence, 'reestablish_file_durability',
                               side_effect=record_sync):
            rr = evidence.reestablish_attempt_durability(res.attempt_dir)
        self.assertTrue(rr['ok'])
        self.assertEqual(synced.count('attempt-identity.txt'), 1)
        self.assertEqual(synced.count('attempt.manifest'), 1)
        # re-establish failure explicit
        with mock.patch.object(evidence, '_fsync_fd',
                               side_effect=OSError('re-fsync eio')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_attempt_durability(res.attempt_dir)
        self.assertIn(cm.exception.code,
                      ('durability_fsync_failed',
                       'attempt_durability_reestablishment_failed'))
        # reestablish-directory synchronization failure
        capture_dir = os.path.dirname(res.attempt_dir)
        def fail_capture_sync(path):
            if os.path.abspath(path) == os.path.abspath(capture_dir):
                raise OSError('capture sync eio')
            return REAL_FSYNC_DIR(path)
        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_capture_sync):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_attempt_durability(res.attempt_dir)
        self.assertEqual(cm.exception.code, 'attempt_directory_sync_failed')

    def test_classify_states_and_incomplete_valid_result(self):
        root, fields = self.make_reservation('states')
        capture = os.path.join(root, 'capture-01')
        attempt = os.path.join(capture, 'attempt-1')
        self.assertEqual(
            evidence.classify_attempt_structural_state(attempt)['state'],
            'absent')
        os.makedirs(attempt)
        self.assertEqual(
            evidence.classify_attempt_structural_state(attempt)['state'],
            'reserved_identity_missing')
        identity_bytes = evidence.build_attempt_identity_bytes(**fields)
        write_file(os.path.join(attempt, 'attempt-identity.txt'),
                   identity_bytes)
        st = evidence.classify_attempt_structural_state(
            attempt, raw_result_valid=True)
        self.assertEqual(st['state'],
                         'incomplete_publication_with_valid_result')
        self.assertTrue(st['scientifically_valid_visible'])
        self.assertFalse(st['structurally_complete'])
        # complete valid-but-inconclusive outcome
        root2, fields2 = self.make_reservation('inconclusive')
        res2 = evidence.reserve_attempt(root2, '01', 'attempt-1', fields2)
        mf2 = self.base.create_attempt_files(
            res2, validation_status='pass',
            outcome_class='valid_but_inconclusive',
            outcome_reason='loss_window')
        evidence.publish_attempt_manifest(
            res2.attempt_dir, capture_kind='legacy', manifest_fields=mf2)
        st2 = evidence.classify_attempt_structural_state(res2.attempt_dir)
        self.assertEqual(st2['state'], 'structurally_complete')
        self.assertEqual(st2['outcome_class'], 'valid_but_inconclusive')
        # complete invalid outcome
        root3, fields3 = self.make_reservation('invalid_result')
        res3 = evidence.reserve_attempt(root3, '01', 'attempt-1', fields3)
        mf3 = self.base.create_attempt_files(
            res3, validation_status='invalid', outcome_class='invalid',
            outcome_reason='nonzero_exit')
        evidence.publish_attempt_manifest(
            res3.attempt_dir, capture_kind='legacy', manifest_fields=mf3)
        st3 = evidence.classify_attempt_structural_state(res3.attempt_dir)
        self.assertEqual(st3['state'], 'structurally_complete')
        self.assertFalse(st3['scientifically_valid'])
        # structurally invalid corrupt manifest contents preserved / conflict
        root4, fields4 = self.make_reservation('bad_manifest')
        os.makedirs(os.path.join(root4, 'capture-01'))
        bad_dir = os.path.join(root4, 'capture-01', 'attempt-1')
        os.makedirs(bad_dir)
        write_file(os.path.join(bad_dir, 'attempt.manifest'), b'partial')
        st4 = evidence.classify_attempt_structural_state(bad_dir)
        self.assertEqual(st4['state'], 'structurally_invalid')
        self.assertEqual(
            read_file(os.path.join(bad_dir, 'attempt.manifest')), b'partial')

    def test_classify_fail_closed_filesystem_failures(self):
        root, fields = self.make_reservation('classify_faults')
        res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        attempt = res.attempt_dir
        identity_path = os.path.join(attempt, 'attempt-identity.txt')
        # PermissionError opening identity with missing manifest is indeterminate.
        real_open = os.open
        def deny_identity_open(path, flags, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(identity_path):
                raise PermissionError('denied')
            return real_open(path, flags, *a, **kw)
        with mock.patch.object(evidence.os, 'open',
                               side_effect=deny_identity_open):
            st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'authority_record_unreadable')
        self.assertFalse(st['structurally_complete'])
        # EIO reading identity is indeterminate.
        def eio_read(fd, n):
            raise OSError(errno.EIO, 'EIO')
        with mock.patch.object(evidence.os, 'read', side_effect=eio_read):
            st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'authority_record_unreadable')
        # lstat failure on the manifest path is indeterminate, not absence.
        manifest_path = os.path.join(attempt, 'attempt.manifest')
        real_lstat = os.lstat
        def deny_manifest_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(manifest_path):
                raise PermissionError('denied')
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=deny_manifest_lstat):
            st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'filesystem_inspection_failed')
        # lstat EIO on the attempt directory itself is indeterminate.
        def eio_attempt_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(attempt):
                raise OSError(errno.EIO, 'EIO')
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=eio_attempt_lstat):
            st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'filesystem_inspection_failed')
        # listdir PermissionError on a structurally complete attempt.
        root2, fields2 = self.make_reservation('classify_listdir')
        res2 = evidence.reserve_attempt(root2, '01', 'attempt-1', fields2)
        mf2 = self.base.create_attempt_files(res2)
        evidence.publish_attempt_manifest(
            res2.attempt_dir, capture_kind='legacy', manifest_fields=mf2)
        real_listdir = os.listdir
        def deny_listdir(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(res2.attempt_dir):
                raise PermissionError('denied')
            return real_listdir(path, *a, **kw)
        with mock.patch.object(evidence.os, 'listdir',
                               side_effect=deny_listdir):
            st = evidence.classify_attempt_structural_state(res2.attempt_dir)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'attempt_enumeration_failed')
        with mock.patch.object(evidence.os, 'listdir',
                               side_effect=deny_listdir):
            with self.assertRaises(evidence.IndeterminateError) as cm:
                evidence._validate_attempt_files_on_disk(res2.attempt_dir)
        self.assertEqual(cm.exception.code, 'attempt_enumeration_failed')

    def test_classify_malformed_identity_and_disappearance(self):
        root, fields = self.make_reservation('identity_faults')
        capture = os.path.join(root, 'capture-01')
        attempt = os.path.join(capture, 'attempt-1')
        os.makedirs(attempt)
        identity_path = os.path.join(attempt, 'attempt-identity.txt')
        # Malformed identity is not ordinary incomplete evidence.
        write_file(identity_path, b'bad identity')
        st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'corrupt_identity')
        self.assertFalse(st.get('identity_valid', True))
        # Symlinked identity is corrupt/unsupported, not inspectable incomplete.
        other = os.path.join(root, 'other.txt')
        write_file(other, b'x')
        os.unlink(identity_path)
        os.symlink(other, identity_path)
        st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'corrupt_identity')
        self.assertEqual(st['reason'], 'identity_unsupported_object')
        # Identity campaign-root mismatch is corrupt identity.
        other_root = os.path.join(self.base.test_dir, 'other_root')
        evidence.initialize_campaign_root(other_root).release()
        wrong_fields = self.base.identity_fields(campaign_root=other_root)
        os.unlink(identity_path)
        write_file(identity_path,
                   evidence.build_attempt_identity_bytes(**wrong_fields))
        st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'corrupt_identity')
        self.assertEqual(st['reason'], 'identity_campaign_root_mismatch')
        # Disappearance after successful preliminary lstat of identity.
        write_file(identity_path,
                   evidence.build_attempt_identity_bytes(**fields))
        calls = {'n': 0}
        real_lstat = os.lstat
        def vanish_identity_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(identity_path):
                calls['n'] += 1
                if calls['n'] == 1:
                    return real_lstat(path, *a, **kw)
                try:
                    os.unlink(identity_path)
                except FileNotFoundError:
                    pass
                raise FileNotFoundError(identity_path)
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=vanish_identity_lstat):
            st = evidence.classify_attempt_structural_state(attempt)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'filesystem_object_disappeared')
        # Corrupt completed manifest is structurally invalid and preserved.
        root2, res2, _mf2 = self.make_complete_attempt('corrupt_manifest')
        manifest_path = os.path.join(res2.attempt_dir, 'attempt.manifest')
        write_file(manifest_path, b'corrupt')
        st = evidence.classify_attempt_structural_state(res2.attempt_dir)
        self.assertEqual(st['state'], 'structurally_invalid')
        self.assertEqual(st['reason'], 'manifest_malformed')
        self.assertEqual(read_file(manifest_path), b'corrupt')
        # Disappearance of an artifact after entries enumeration.
        root3, res3, _mf3 = self.make_complete_attempt('vanish_artifact')
        artifact = os.path.join(res3.attempt_dir, 'stdout.log')
        calls3 = {'n': 0}
        def vanish_artifact_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(artifact):
                calls3['n'] += 1
                if calls3['n'] == 1:
                    return real_lstat(path, *a, **kw)
                try:
                    os.unlink(artifact)
                except FileNotFoundError:
                    pass
                raise FileNotFoundError(artifact)
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=vanish_artifact_lstat):
            st = evidence.classify_attempt_structural_state(res3.attempt_dir)
        self.assertEqual(st['state'], 'indeterminate')
        self.assertEqual(st['reason'], 'filesystem_object_disappeared')

    def test_attempt_validation_structured_filesystem_failures(self):
        root, res, _mf = self.make_complete_attempt('validate_faults')
        attempt = res.attempt_dir
        artifact = os.path.join(attempt, 'stdout.log')
        real_open = os.open
        def deny_artifact_open(path, flags, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(artifact):
                raise PermissionError('denied')
            return real_open(path, flags, *a, **kw)
        with mock.patch.object(evidence.os, 'open',
                               side_effect=deny_artifact_open):
            with self.assertRaises(evidence.IndeterminateError) as cm:
                evidence._validate_attempt_files_on_disk(attempt)
        self.assertEqual(cm.exception.code, 'authority_record_unreadable')
        def eio_read(fd, n):
            raise OSError(errno.EIO, 'EIO')
        with mock.patch.object(evidence.os, 'read', side_effect=eio_read):
            with self.assertRaises(evidence.IndeterminateError) as cm:
                evidence._validate_attempt_files_on_disk(attempt)
        self.assertEqual(cm.exception.code, 'authority_record_unreadable')
        real_lstat = os.lstat
        def deny_artifact_lstat(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(artifact):
                raise PermissionError('denied')
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=deny_artifact_lstat):
            with self.assertRaises(evidence.IndeterminateError) as cm:
                evidence._validate_attempt_files_on_disk(attempt)
        self.assertEqual(cm.exception.code, 'filesystem_inspection_failed')

    def test_attempt_identity_path_and_campaign_root_bindings(self):
        root = self.root
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.classify_attempt_structural_state(
                os.path.join(root, 'capture-1', 'attempt-1'))
        self.assertEqual(cm.exception.code, 'attempt_path_seq_invalid')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.classify_attempt_structural_state(
                os.path.join(root, 'capture-01', 'attempt-01'))
        self.assertEqual(cm.exception.code, 'attempt_path_id_invalid')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.classify_attempt_structural_state(
                os.path.join(root, 'capture-01', '.', 'attempt-1'))
        self.assertEqual(cm.exception.code, 'attempt_path_not_canonical')
        other_root = os.path.join(self.base.test_dir, 'other_root')
        evidence.initialize_campaign_root(other_root).release()
        wrong_fields = self.base.identity_fields(campaign_root=other_root)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.reserve_attempt(root, '01', 'attempt-1', wrong_fields)
        self.assertEqual(cm.exception.code, 'attempt_identity_root_mismatch')
        # Manually replaced identity with mismatched campaign_root is rejected.
        root2, fields2 = self.make_reservation('root_binding')
        res2 = evidence.reserve_attempt(root2, '01', 'attempt-1', fields2)
        wrong2 = dict(fields2)
        wrong2['campaign_root'] = other_root
        write_file(os.path.join(res2.attempt_dir, 'attempt-identity.txt'),
                   evidence.build_attempt_identity_bytes(**wrong2))
        mf2 = self.base.create_attempt_files(res2)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.publish_attempt_manifest(
                res2.attempt_dir, capture_kind='legacy',
                manifest_fields=mf2)
        self.assertEqual(cm.exception.code,
                         'attempt_identity_campaign_root_mismatch')
        # Symlinked capture namespace is refused for classification/publication.
        root3 = os.path.join(self.base.test_dir, 'symlink_capture_root')
        evidence.initialize_campaign_root(root3).release()
        external = os.path.join(self.base.test_dir, 'external_capture')
        os.makedirs(os.path.join(external, 'attempt-1'))
        os.symlink(external, os.path.join(root3, 'capture-01'))
        st = evidence.classify_attempt_structural_state(
            os.path.join(root3, 'capture-01', 'attempt-1'))
        self.assertEqual(st['state'], 'unsupported_object')
        self.assertEqual(st['reason'], 'capture_namespace_unsupported')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence._validate_attempt_files_on_disk(
                os.path.join(root3, 'capture-01', 'attempt-1'))
        self.assertEqual(cm.exception.code, 'capture_namespace_unsupported')
        # Manifest fields must bind to the exact path seq/attempt.
        root4, fields4 = self.make_reservation('manifest_path')
        res4 = evidence.reserve_attempt(root4, '01', 'attempt-1', fields4)
        mf4 = self.base.create_attempt_files(res4)
        bad_mf = dict(mf4)
        bad_mf['seq_id'] = '02'
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.publish_attempt_manifest(
                res4.attempt_dir, capture_kind='legacy', manifest_fields=bad_mf)
        self.assertEqual(cm.exception.code, 'manifest_attempt_path_mismatch')

    @unittest.skipIf(sys.get_int_max_str_digits() == 0,
                     'interpreter integer-string conversion limit disabled')
    def test_manifest_extreme_numeric_classification_and_preservation(self):
        long_digits = overflow_digits()
        root, res, mf = self.make_complete_attempt('manifest_extreme')
        manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
        data = read_file(manifest_path)
        required = sorted(evidence.required_artifacts_for_kind('legacy'))
        artifacts = []
        for name in required:
            payload = read_file(os.path.join(res.attempt_dir, name))
            artifacts.append((name, len(payload), hashlib.sha256(payload).hexdigest()))
        repeated = {'artifact'}

        def mutate_field(name, new):
            return reserialize(
                data, lambda fields: [(k, new if k == name else v)
                                      for k, v in fields],
                repeated_keys=repeated)

        for field_name in ('exit_status', 'artifact_count'):
            bad = mutate_field(field_name, long_digits)
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_attempt_manifest_bytes(bad)
            self.assertEqual(cm.exception.code, 'manifest_int_field')
        bad_attempt_id = mutate_field('attempt_id', 'attempt-' + long_digits)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_manifest_bytes(bad_attempt_id)
        self.assertEqual(cm.exception.code, 'attempt_id_format')
        def mutate_size(fields):
            out = []
            for k, v in fields:
                if k == 'artifact' and v.split(':')[0] == \
                        evidence.encode_relpath('validation.txt'):
                    parts = v.split(':')
                    parts[2] = long_digits
                    v = ':'.join(parts)
                out.append((k, v))
            return out
        bad_size = reserialize(data, mutate_size, repeated_keys=repeated)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_attempt_manifest_bytes(bad_size)
        self.assertEqual(cm.exception.code, 'artifact_size_invalid')
        # Builder-side extreme integer formatting.
        huge = 10 ** (sys.get_int_max_str_digits() + 10)
        fields = dict(mf)
        fields['exit_status'] = huge
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.build_attempt_manifest_bytes(fields, artifacts)
        self.assertEqual(cm.exception.code, 'manifest_exit_status')
        fields['exit_status'] = long_digits
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.build_attempt_manifest_bytes(fields, artifacts)
        self.assertEqual(cm.exception.code, 'manifest_exit_status')
        # Publication boundary converts extreme numeric data structurally and
        # leaves no manifest behind.
        root_pub, fields_pub = self.make_reservation('manifest_extreme_publish')
        res_pub = evidence.reserve_attempt(root_pub, '01', 'attempt-1', fields_pub)
        mf_pub = self.base.create_attempt_files(res_pub)
        bad_pub_fields = dict(mf_pub)
        bad_pub_fields['exit_status'] = long_digits
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.publish_attempt_manifest(
                res_pub.attempt_dir, capture_kind='legacy',
                manifest_fields=bad_pub_fields)
        self.assertEqual(cm.exception.code, 'manifest_exit_status')
        self.assertFalse(os.path.exists(
            os.path.join(res_pub.attempt_dir, 'attempt.manifest')))
        # Extreme checksum-valid manifest classified fail-closed, not raw ValueError.
        bad_manifest = mutate_field('exit_status', long_digits)
        write_file(manifest_path, bad_manifest)
        st = evidence.classify_attempt_structural_state(res.attempt_dir)
        self.assertEqual(st['state'], 'structurally_invalid')
        self.assertEqual(st['reason'], 'manifest_malformed')
        self.assertFalse(st['structurally_complete'])
        self.assertEqual(read_file(manifest_path), bad_manifest)
        # Extreme attempt ID in checksum-valid identity record.
        root2, fields2 = self.make_reservation('identity_extreme')
        res2 = evidence.reserve_attempt(root2, '01', 'attempt-1', fields2)
        identity_path = os.path.join(res2.attempt_dir, 'attempt-identity.txt')
        identity_data = read_file(identity_path)
        bad_identity = reserialize(
            identity_data,
            lambda rows: [(k, 'attempt-' + long_digits
                           if k == 'attempt_id' else v)
                          for k, v in rows])
        write_file(identity_path, bad_identity)
        st2 = evidence.classify_attempt_structural_state(res2.attempt_dir)
        self.assertEqual(st2['state'], 'corrupt_identity')
        self.assertEqual(st2['reason'], 'attempt_id_format')
        self.assertFalse(st2['identity_valid'])
        self.assertFalse(st2['structurally_complete'])
        self.assertEqual(read_file(identity_path), bad_identity)

    def test_manifest_utc_ordering_fractional_precision_matrix(self):
        root, res, mf = self.make_complete_attempt('utc_order')
        manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
        base_manifest = read_file(manifest_path)
        artifacts = []
        for name in sorted(evidence.required_artifacts_for_kind('legacy')):
            payload = read_file(os.path.join(res.attempt_dir, name))
            artifacts.append((name, len(payload), hashlib.sha256(payload).hexdigest()))

        valid_pairs = [
            ('2026-12-21T12:00:00Z', '2026-12-21T12:00:00.5Z'),
            ('2026-12-21T12:00:00.1Z', '2026-12-21T12:00:00.10Z'),
            ('2026-12-21T12:00:00.10Z', '2026-12-21T12:00:00.1Z'),
            ('2026-12-21T12:00:00Z', '2026-12-21T12:00:00.000000000Z'),
            ('2026-12-21T12:00:00.000000000Z', '2026-12-21T12:00:00Z'),
            ('2026-12-21T12:00:00.000000001Z', '2026-12-21T12:00:00.000000002Z'),
            ('2026-12-21T12:00:00.999999999Z', '2026-12-21T12:00:01Z'),
            ('2026-12-21T12:00:59.999999999Z', '2026-12-21T12:01:00Z'),
            ('2026-12-21T23:59:59.999999999Z', '2026-12-22T00:00:00Z'),
            ('2026-12-31T23:59:59.999999999Z', '2027-01-01T00:00:00Z'),
        ]
        invalid_pairs = [
            ('2026-12-21T12:00:00.5Z', '2026-12-21T12:00:00Z'),
            ('2026-12-21T12:00:00.000000002Z', '2026-12-21T12:00:00.000000001Z'),
            ('2026-12-21T12:00:01Z', '2026-12-21T12:00:00.999999999Z'),
            ('2026-12-21T12:01:00Z', '2026-12-21T12:00:59.999999999Z'),
            ('2026-12-22T00:00:00Z', '2026-12-21T23:59:59.999999999Z'),
            ('2027-01-01T00:00:00Z', '2026-12-31T23:59:59.999999999Z'),
        ]

        def build_with(started, ended):
            fields = dict(mf)
            fields['started_utc'] = started
            fields['ended_utc'] = ended
            return evidence.build_attempt_manifest_bytes(fields, artifacts)

        def parse_with(started, ended):
            def mutate(fields):
                out = []
                for k, v in fields:
                    if k == 'started_utc':
                        v = started
                    elif k == 'ended_utc':
                        v = ended
                    out.append((k, v))
                return out
            return reserialize(base_manifest, mutate,
                               repeated_keys={'artifact'})

        for started, ended in valid_pairs:
            built = build_with(started, ended)
            built_parsed = evidence.parse_attempt_manifest_bytes(built)
            self.assertEqual(built_parsed['started_utc'], started)
            self.assertEqual(built_parsed['ended_utc'], ended)
            parsed = evidence.parse_attempt_manifest_bytes(
                parse_with(started, ended))
            self.assertEqual(parsed['started_utc'], started)
            self.assertEqual(parsed['ended_utc'], ended)
        for started, ended in invalid_pairs:
            with self.assertRaises(evidence.ValidationError) as cm:
                build_with(started, ended)
            self.assertEqual(cm.exception.code, 'manifest_time_order')
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_attempt_manifest_bytes(
                    parse_with(started, ended))
            self.assertEqual(cm.exception.code, 'manifest_time_order')
        # Existing invalid-calendar/format controls at manifest boundary.
        for started, ended in [
            ('2026-02-29T12:00:00Z', '2026-03-01T12:00:00Z'),
            ('2026-12-21T12:00:00+00:00', '2026-12-21T12:00:01Z'),
        ]:
            with self.assertRaises(evidence.ValidationError) as cm:
                build_with(started, ended)
            self.assertEqual(cm.exception.code, 'calendar_timestamp_invalid')
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_attempt_manifest_bytes(
                    parse_with(started, ended))
            self.assertEqual(cm.exception.code, 'calendar_timestamp_invalid')

    def test_classify_initial_root_inspection_and_stable_controls(self):
        absent = os.path.join(self.root, 'capture-01', 'attempt-1')
        self.assertEqual(evidence.classify_attempt_structural_state(absent)['state'],
                         'absent')
        real_lstat = os.lstat
        for exc in (PermissionError('denied'), OSError(errno.EIO, 'EIO')):
            def deny_root(path, *a, _exc=exc, **kw):
                if isinstance(path, str) and \
                        os.path.abspath(path) == os.path.abspath(self.root):
                    raise _exc
                return real_lstat(path, *a, **kw)
            with mock.patch.object(evidence.os, 'lstat', side_effect=deny_root):
                st = evidence.classify_attempt_structural_state(absent)
            self.assertEqual(st['state'], 'indeterminate')
            self.assertEqual(st['reason'], 'campaign_root_inspection_failed')
            self.assertFalse(st['structurally_complete'])
        # Stable digest mismatch remains structurally invalid, not indeterminate.
        root2, res2, _mf2 = self.make_complete_attempt('stable_digest')
        artifact = os.path.join(res2.attempt_dir, 'stdout.log')
        changed = b'stable corrupted artifact bytes\n'
        write_file(artifact, changed)
        st = evidence.classify_attempt_structural_state(res2.attempt_dir)
        self.assertEqual(st['state'], 'structurally_invalid')
        self.assertEqual(st['reason'], 'attempt_artifact_digest_mismatch')
        self.assertEqual(read_file(artifact), changed)
        # Stable malformed identity remains corrupt_identity.
        root3, fields3 = self.make_reservation('stable_malformed')
        os.makedirs(os.path.join(root3, 'capture-01', 'attempt-1'))
        attempt3 = os.path.join(root3, 'capture-01', 'attempt-1')
        identity3 = os.path.join(attempt3, 'attempt-identity.txt')
        write_file(identity3, b'stable malformed identity')
        st3 = evidence.classify_attempt_structural_state(attempt3)
        self.assertEqual(st3['state'], 'corrupt_identity')
        self.assertFalse(st3['identity_valid'])
        self.assertEqual(read_file(identity3), b'stable malformed identity')

    def test_classify_post_observation_disappearance_and_identity_change(self):
        real_lstat = os.lstat

        def assert_indeterminate(state, reason):
            self.assertEqual(state['state'], 'indeterminate')
            self.assertEqual(state['reason'], reason)
            self.assertFalse(state['structurally_complete'])
            self.assertNotIn(state['state'],
                             ('absent', 'structurally_complete',
                              'identity_present_manifest_missing',
                              'incomplete_publication_with_valid_result',
                              'reserved_identity_missing'))

        # Campaign-root disappearance after manifest observation.
        root, res, _mf = self.make_complete_attempt('root_vanish_manifest')
        manifest_path = os.path.join(res.attempt_dir, 'attempt.manifest')
        def vanish_root_on_manifest(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(manifest_path):
                lst = real_lstat(path, *a, **kw)
                os.rename(root, root + '.gone')
                return lst
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=vanish_root_on_manifest):
            st = evidence.classify_attempt_structural_state(res.attempt_dir)
        assert_indeterminate(st, 'filesystem_object_disappeared')

        # Equivalent identity-only campaign-root disappearance.
        root, fields = self.make_reservation('root_vanish_identity')
        res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
        identity_path = os.path.join(res.attempt_dir, 'attempt-identity.txt')
        def vanish_root_on_identity(path, *a, **kw):
            if isinstance(path, str) and \
                    os.path.abspath(path) == os.path.abspath(identity_path):
                lst = real_lstat(path, *a, **kw)
                os.rename(root, root + '.gone')
                return lst
            return real_lstat(path, *a, **kw)
        with mock.patch.object(evidence.os, 'lstat',
                               side_effect=vanish_root_on_identity):
            st = evidence.classify_attempt_structural_state(res.attempt_dir)
        assert_indeterminate(st, 'filesystem_object_disappeared')

        # Direct validation root-missing boundary is structured indeterminate.
        root_direct, res_direct, _mf = self.make_complete_attempt('root_vanish_direct')
        os.rename(root_direct, root_direct + '.gone')
        with self.assertRaises(evidence.IndeterminateError) as cm:
            evidence._validate_attempt_files_on_disk(res_direct.attempt_dir)
        self.assertEqual(cm.exception.code, 'filesystem_object_disappeared')

        # Capture/attempt directory disappearance after observation, both modes.
        for mode in ('manifest', 'identity'):
            for target_kind in ('capture', 'attempt'):
                if mode == 'manifest':
                    root, res, _mf = self.make_complete_attempt(
                        f'vanish_{mode}_{target_kind}')
                    observed = os.path.join(res.attempt_dir, 'attempt.manifest')
                else:
                    root, fields = self.make_reservation(
                        f'vanish_{mode}_{target_kind}')
                    res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
                    observed = os.path.join(res.attempt_dir, 'attempt-identity.txt')
                target_dir = (os.path.join(root, 'capture-01')
                              if target_kind == 'capture' else res.attempt_dir)
                def vanish_dir(path, *a, _obs=observed, _dir=target_dir, **kw):
                    if isinstance(path, str) and \
                            os.path.abspath(path) == os.path.abspath(_obs):
                        lst = real_lstat(path, *a, **kw)
                        os.rename(_dir, _dir + '.gone')
                        return lst
                    return real_lstat(path, *a, **kw)
                with mock.patch.object(evidence.os, 'lstat',
                                       side_effect=vanish_dir):
                    st = evidence.classify_attempt_structural_state(res.attempt_dir)
                assert_indeterminate(st, 'filesystem_object_disappeared')

        # Manifest/identity/artifact identity change between lstat and fstat.
        for mode, target_name in [
            ('identity_only', 'attempt-identity.txt'),
            ('manifest', 'attempt.manifest'),
            ('manifest', 'attempt-identity.txt'),
            ('manifest', 'stdout.log'),
        ]:
            if mode == 'manifest':
                root, res, _mf = self.make_complete_attempt(
                    f'replace_{mode}_{target_name}')
            else:
                root, fields = self.make_reservation(
                    f'replace_{mode}_{target_name}')
                res = evidence.reserve_attempt(root, '01', 'attempt-1', fields)
            target = os.path.join(res.attempt_dir, target_name)
            original = read_file(target)
            with replacing_on_open(target, original):
                st = evidence.classify_attempt_structural_state(res.attempt_dir)
            assert_indeterminate(st, 'filesystem_object_identity_changed')
            self.assertEqual(read_file(target), original)

        # Direct lstat-identity change check on the read primitive.
        path = os.path.join(self.base.test_dir, 'identity_change.txt')
        write_file(path, b'same bytes')
        old_identity = evidence._stat_identity(os.lstat(path))
        write_file(path + '.new', b'same bytes')
        os.replace(path + '.new', path)
        with self.assertRaises(evidence.IndeterminateError) as cm:
            evidence._read_regular_bytes(
                path, label='identity_change.txt',
                expected_identity=old_identity)
        self.assertEqual(cm.exception.code, 'filesystem_object_identity_changed')

    def test_attempt_reestablishment_close_and_readback_failures(self):
        root, res, _mf = self.make_complete_attempt('attempt_durability_fail')
        attempt = res.attempt_dir
        with mock.patch.object(evidence, '_read_published_bytes',
                               side_effect=OSError('readback eio')):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_attempt_durability(attempt)
        self.assertEqual(cm.exception.code, 'durability_readback_failed')
        real_open = os.open
        real_close = os.close
        rdwr_fds = set()
        def tracking_open(path, flags, *a, **kw):
            fd = real_open(path, flags, *a, **kw)
            if flags & os.O_RDWR:
                rdwr_fds.add(fd)
            return fd
        def fail_rdwr_close(fd):
            real_close(fd)
            if fd in rdwr_fds:
                rdwr_fds.discard(fd)
                raise OSError('reestablish close eio')
        with mock.patch.object(evidence.os, 'open', side_effect=tracking_open), \
                mock.patch.object(evidence, '_close_fd', side_effect=fail_rdwr_close):
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.reestablish_attempt_durability(attempt)
        self.assertEqual(cm.exception.code, 'durability_close_failed')
        self.assertEqual(evidence.classify_attempt_structural_state(attempt)['state'],
                         'structurally_complete')



GROUP_B_CRITERIA = ('measurement_invalid', 'attempt_incomplete')


class GroupBCase(unittest.TestCase):
    def setUp(self):
        self.base = Base(self)
        self.base.setUp()
        self.root = self.base.root

    def tearDown(self):
        self.base.tearDown()

    def captures(self, count=42):
        return [f'seq={i:02d} kind=legacy mode=timing'
                for i in range(1, count + 1)]

    def new_campaign(self, name, *, prefix_end=42, criteria=GROUP_B_CRITERIA,
                     publish=True):
        root = os.path.join(self.base.test_dir, name)
        evidence.initialize_campaign_root(root).release()
        ev = self.base.make_campaign_evidence(
            root=root, prefix_end=prefix_end,
            captures=self.captures(prefix_end),
            objective_criteria=criteria)
        if publish:
            os.unlink(os.path.join(root, 'preregistration.txt'))
            lock = evidence.acquire_campaign_lock(root, 'exclusive')
            try:
                evidence.publish_preregistration_record(
                    root, ev['prereg'], lock=lock)
                evidence.publish_approval_record(
                    root, ev['approval'], lock=lock)
            finally:
                lock.release()
        return root, ev

    def cell(self, seq, kind='legacy'):
        return evidence.encode_cell(f'seq={seq} kind={kind} mode=timing')

    def identity_fields(self, ev, seq='01', attempt='attempt-1', *,
                        predecessor='none', replacement=None, root=None):
        root = root or self.root
        cell_b64, cell_sha = self.cell(seq)
        return {
            'campaign_id': evidence.derive_campaign_id(ev['prereg']),
            'campaign_root': root,
            'preregistration_sha256': hashlib.sha256(ev['prereg']).hexdigest(),
            'approval_sha256': hashlib.sha256(ev['approval']).hexdigest(),
            'fingerprint_sha256': ev['fp_sha'],
            'source_bundle_sha256': ev['bundle_sha'],
            'seq_id': seq,
            'cell_b64': cell_b64,
            'cell_sha256': cell_sha,
            'attempt_id': attempt,
            'replacement_decision_sha256': replacement,
            'predecessor_binding': predecessor,
            'command_b64': evidence.encode_command_argv(['exe', 'timing']),
            'created_utc': '2026-12-21T12:00:00Z',
        }

    def make_attempt(self, ev, seq='01', attempt='attempt-1', *,
                     predecessor='none', replacement=None,
                     validation_status='pass', outcome_class='decision_grade',
                     outcome_reason='ok', capture_kind='legacy', root=None):
        root = root or self.root
        fields = self.identity_fields(
            ev, seq, attempt, predecessor=predecessor,
            replacement=replacement, root=root)
        res = evidence.reserve_attempt(root, seq, attempt, fields)
        manifest_fields = self.base.create_attempt_files(
            res, capture_kind=capture_kind,
            validation_status=validation_status, outcome_class=outcome_class,
            outcome_reason=outcome_reason)
        evidence.publish_attempt_manifest(
            res.attempt_dir, capture_kind=capture_kind,
            manifest_fields=manifest_fields)
        manifest_sha = hashlib.sha256(
            read_file(os.path.join(res.attempt_dir,
                                   'attempt.manifest'))).hexdigest()
        return res, {
            'seq_id': seq, 'attempt_id': attempt,
            'identity_sha256': res.identity_sha256,
            'manifest_sha256': manifest_sha,
        }

    def make_incomplete_attempt(self, ev, seq='01', attempt='attempt-1', *,
                                files=None, predecessor='none', root=None):
        root = root or self.root
        fields = self.identity_fields(
            ev, seq, attempt, predecessor=predecessor, root=root)
        res = evidence.reserve_attempt(root, seq, attempt, fields)
        for name, data in sorted((files or {}).items()):
            evidence.write_attempt_artifact(res.attempt_dir, name, data)
        return res

    def reserve_identity_failure(self, ev, seq='01', attempt='attempt-1', *,
                                 replacement=None, root=None):
        root = root or self.root
        fields = self.identity_fields(
            ev, seq, attempt, replacement=replacement, root=root)
        real_publish = evidence.publish_new_file

        def fail_identity(path, data, **kw):
            if os.path.basename(path) == 'attempt-identity.txt':
                raise evidence.PublicationError(
                    'injected_identity_publication_failure', path)
            return real_publish(path, data, **kw)

        with mock.patch.object(evidence, 'publish_new_file',
                               side_effect=fail_identity):
            with self.assertRaises(evidence.ReservationPersistenceError) as cm:
                evidence.reserve_attempt(root, seq, attempt, fields)
        return cm.exception

    def quiescence(self):
        return {'status': 'positive_quiescent',
                'observed_utc': '2026-12-21T12:01:00Z',
                'source': 'synthetic_positive_quiescence'}

    def raw_obs(self, inventory_sha256, *, seq='01', attempt='attempt-1',
                determination='no_valid_result_established',
                observed='2026-12-21T12:03:00Z'):
        return {
            'schema': 'gb-scaling-pilot-raw-result-observation-v1',
            'seq_id': seq,
            'attempt_id': attempt,
            'inventory_sha256': inventory_sha256,
            'determination': determination,
            'validator_identity': 'synthetic-capture-validator',
            'observed_utc': observed,
        }

    def record_inventory(self, root, seq='01', attempt='attempt-1', *,
                         observed='2026-12-21T12:02:00Z'):
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            return evidence.record_partial_inventory(
                root, seq, attempt, lock=lock, observation_utc=observed,
                quiescence_observation=self.quiescence())
        finally:
            lock.release()

    def make_invalid_attempt(self, ev, seq='01', attempt='attempt-1', *,
                             predecessor='none', replacement=None,
                             root=None):
        return self.make_attempt(
            ev, seq, attempt, predecessor=predecessor,
            replacement=replacement, validation_status='invalid',
            outcome_class='invalid', outcome_reason='invalid evidence',
            root=root)

    def build_auth(self, ev, seq, prior_attempt, binding, kind, reason, *,
                   replacement=None, root=None, ref='synthetic-auth'):
        root = root or self.root
        return evidence.build_authorization_bytes(
            approval_bytes=ev['approval'], campaign_root=root,
            seq_id=seq, cell_sha256=self.cell(seq)[1],
            prior_attempt_id=prior_attempt,
            prior_evidence_binding=binding,
            authorization_kind=kind, reason_code=reason,
            authorization_ref=ref,
            created_utc='2026-12-21T12:02:00Z',
            replacement_attempt_id=replacement)

    def build_receipt(self, kind, ev, root, *, outcome='success',
                      host='synthetic-host', perf='synthetic-perf',
                      version='synthetic-perf-version-1', event='cycles',
                      frequency='99', command=None,
                      created='2026-12-21T12:10:00Z'):
        return evidence.build_qualification_receipt_bytes(
            kind, approval_bytes=ev['approval'], campaign_root=root,
            host_identity=host, perf_identity=perf,
            perf_version=version, perf_event=event,
            perf_frequency=frequency,
            command_argv=command or ['perf', 'record'],
            outcome=outcome, created_utc=created)

    def publish_receipt(self, root, kind, receipt):
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            return evidence.publish_qualification_receipt(
                root, kind, receipt, lock=lock)
        finally:
            lock.release()

    def gate_args(self, sha, *, host='synthetic-host',
                  perf='synthetic-perf',
                  version='synthetic-perf-version-1', event='cycles',
                  frequency='99', command=None):
        return {
            'qualification_sha256': sha,
            'expected_host_identity': host,
            'expected_perf_identity': perf,
            'expected_perf_version': version,
            'expected_perf_event': event,
            'expected_perf_frequency': frequency,
            'expected_command_argv': command or ['perf', 'record'],
        }

    def assert_gate_refused(self, cm, cause_code):
        self.assertEqual(cm.exception.code, 'qualification_gate_refused')
        self.assertEqual(cm.exception.details.get('cause_code'), cause_code)

    def publish_auth(self, root, auth, *, raw_obs=None):
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            return evidence.publish_authorization_record(
                root, auth, lock=lock,
                raw_result_observation=raw_obs)
        finally:
            lock.release()

    def build_decision(self, ev, auth, *, root=None,
                       created='2026-12-21T12:04:00Z'):
        root = root or self.root
        return evidence.build_decision_bytes(
            auth, approval_bytes=ev['approval'], expected_root=root,
            created_utc=created)

    def publish_decision(self, root, decision, *, raw_obs=None):
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            return evidence.publish_decision_record(
                root, decision, lock=lock,
                raw_result_observation=raw_obs)
        finally:
            lock.release()

    def reconstruct(self, root=None, *, raw_result_observations=None,
                    shared=True):
        root = root or self.root
        lock = evidence.acquire_campaign_lock(
            root, 'shared' if shared else 'exclusive')
        try:
            return evidence.reconstruct_campaign(
                root, lock,
                raw_result_observations=raw_result_observations)
        finally:
            lock.release()

    def admit(self, root=None, *, seq=None, attempt=None,
              quiescence=True, raw_result_observations=None):
        root = root or self.root
        q = self.quiescence() if quiescence is True else quiescence
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            return evidence.evaluate_capture_admission(
                root, lock, requested_seq_id=seq,
                requested_attempt_id=attempt,
                quiescence_observation=q,
                raw_result_observations=raw_result_observations)
        finally:
            lock.release()

    def tree_snapshot(self, root=None):
        root = root or self.root
        snap = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in dirnames + filenames:
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root)
                if os.path.islink(path):
                    snap[rel] = ('link', os.readlink(path))
                elif os.path.isdir(path):
                    snap[rel] = ('dir', None)
                else:
                    snap[rel] = ('file', read_file(path))
        return snap


class TestTask4AuthorityAndInventory(GroupBCase):
    def test_authority_publication_binding_and_no_overwrite(self):
        root, ev = self.new_campaign('authority')
        prereg_path = os.path.join(root, 'preregistration.txt')
        approval_path = os.path.join(root, 'RELEASE_APPROVED')
        self.assertEqual(read_file(prereg_path), ev['prereg'])
        self.assertEqual(read_file(approval_path), ev['approval'])
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_preregistration_record(
                    root, ev['prereg'], lock=lock)
            self.assertEqual(cm.exception.code, 'file_exists_no_overwrite')
            self.assertEqual(read_file(prereg_path), ev['prereg'])
            with self.assertRaises(evidence.PublicationError) as cm:
                evidence.publish_approval_record(
                    root, ev['approval'], lock=lock)
            self.assertEqual(cm.exception.code, 'file_exists_no_overwrite')
        finally:
            lock.release()
        res, info = self.make_invalid_attempt(ev, '01', root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root)
        auth_rec = self.publish_auth(root, auth)
        self.assertEqual(auth_rec['sha256'],
                         hashlib.sha256(auth).hexdigest())
        decision = self.build_decision(ev, auth, root=root)
        dec_rec = self.publish_decision(root, decision)
        parsed_dec = evidence.parse_decision_bytes(
            decision, approval_bytes=ev['approval'],
            authorization_bytes=auth, expected_root=root,
            require_authorization=True)
        self.assertEqual(parsed_dec['authorization_sha256'],
                         hashlib.sha256(auth).hexdigest())
        self.assertEqual(parsed_dec['campaign_id'],
                         evidence.derive_campaign_id(ev['prereg']))
        self.assertEqual(parsed_dec['decision_kind'], 'exclude_only')
        self.assertIsNone(parsed_dec['replacement_attempt_id'])
        self.assertEqual(
            os.path.basename(dec_rec['path']),
            evidence.content_addressed_name('decision', decision))
        # Decision creation never creates its own authorization.
        res2, info2 = self.make_invalid_attempt(ev, '02', root=root)
        missing_auth = self.build_auth(
            ev, '02', 'attempt-1', info2['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root, ref='unpublished')
        self.assertFalse(os.path.exists(os.path.join(
            root, 'authorizations',
            evidence.content_addressed_name('authorization', missing_auth))))
        missing_decision = self.build_decision(ev, missing_auth, root=root)
        with self.assertRaises(evidence.AuthorityCorruption):
            self.publish_decision(root, missing_decision)
        self.assertFalse(os.path.exists(os.path.join(
            root, 'decisions',
            evidence.content_addressed_name('decision', missing_decision))))
        # Same campaign ID but different canonical root refuses.
        other_root = os.path.join(self.base.test_dir, 'other-root')
        evidence.initialize_campaign_root(other_root).release()
        other_approval = evidence.build_approval_bytes(
            preregistration_bytes=ev['prereg'],
            candidate_fingerprint_sha256=ev['fp_sha'],
            source_bundle_sha256=ev['bundle_sha'],
            exe_ord_sha256=H('exe-ord'), exe_sym_sha256=H('exe-sym'),
            campaign_root=other_root, design_sha256=ev['design'],
            plan_sha256=ev['plan'], approved_prefix_end=42)
        other_approval_parsed = evidence.parse_approval_bytes(
            other_approval, preregistration_bytes=ev['prereg'],
            expected_root=other_root)
        self.assertEqual(other_approval_parsed['campaign_id'],
                         evidence.derive_campaign_id(ev['prereg']))
        self.assertNotEqual(other_approval_parsed['campaign_root'], root)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_authorization_bytes(
                auth, approval_bytes=ev['approval'],
                expected_root=other_root)
        self.assertEqual(cm.exception.code, 'authorization_root_mismatch')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_decision_bytes(
                decision, approval_bytes=ev['approval'],
                expected_root=other_root, require_authorization=True)
        self.assertEqual(cm.exception.code, 'decision_root_mismatch')
        self.assertIsNotNone(other_approval)
        # Different approval revision refuses even at the same root.
        other_approval_rev = evidence.build_approval_bytes(
            preregistration_bytes=ev['prereg'],
            candidate_fingerprint_sha256=ev['fp_sha'],
            source_bundle_sha256=ev['bundle_sha'],
            exe_ord_sha256=H('other-exe-ord'), exe_sym_sha256=H('exe-sym'),
            campaign_root=root, design_sha256=ev['design'],
            plan_sha256=ev['plan'], approved_prefix_end=42)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_authorization_bytes(
                auth, approval_bytes=other_approval_rev, expected_root=root)
        self.assertEqual(cm.exception.code, 'authorization_approval_mismatch')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_decision_bytes(
                decision, approval_bytes=other_approval_rev,
                expected_root=root)
        self.assertEqual(cm.exception.code, 'decision_approval_mismatch')
        # Authorization requires valid candidate/fingerprint/source bundle.
        bad_fp = evidence.build_fingerprint_bytes(
            design_sha256=ev['design'], plan_sha256=ev['plan'],
            source_bundle_sha256=H('wrong-bundle'),
            harness_sha256=H('harness'), cargo_toml_sha256=H('toml'),
            cargo_lock_sha256=H('lock'), exe_ord_sha256=H('exe-ord'),
            exe_sym_sha256=H('exe-sym'), python_executable='/usr/bin/python3',
            python_version='3.14.6', created_utc='2026-12-21T12:00:00Z')
        write_file(os.path.join(root, 'candidate', 'fingerprint.txt'), bad_fp)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_candidate_evidence(root)
        self.assertEqual(cm.exception.code, 'candidate_bundle_digest_mismatch')

    def test_decision_schema_corruption_and_publication_faults(self):
        root, ev = self.new_campaign('corrupt')
        res, info = self.make_invalid_attempt(ev, '01', root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        self.publish_decision(root, decision)
        fields = evidence.parse_checksummed_fields(decision)
        bad_schema = evidence.serialize_checksummed_fields(
            [(k, 'other-schema' if k == 'schema' else v)
             for k, v in fields])
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_decision_bytes(bad_schema)
        self.assertEqual(cm.exception.code, 'decision_schema')
        bad_checksum = decision.replace(b'decision_kind=exclude_only',
                                        b'decision_kind=replace')
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_decision_bytes(bad_checksum)
        self.assertIn(cm.exception.code,
                      ('record_checksum_mismatch', 'record_malformed_line'))
        self_digest = evidence.serialize_checksummed_fields(
            fields + [('decision_sha256', H('self'))])
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_decision_bytes(self_digest)
        self.assertEqual(cm.exception.code, 'decision_self_digest_forbidden')
        wrong_name = os.path.join(
            self.base.test_dir,
            evidence.content_addressed_name('decision', b'other'))
        write_file(wrong_name, decision)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_content_addressed_file(
                wrong_name, 'decision', approval_bytes=ev['approval'],
                expected_root=root,
                validator=lambda data: evidence.parse_decision_bytes(
                    data, approval_bytes=ev['approval'],
                    expected_root=root))
        self.assertEqual(cm.exception.code,
                         'authority_record_filename_digest_mismatch')
        # Corrupt published decision: reconstruction reports conflict and
        # preserves the damaged bytes.
        decision_path = os.path.join(
            root, 'decisions',
            evidence.content_addressed_name('decision', decision))
        damaged = decision[:-4]
        write_file(decision_path, damaged)
        result = self.reconstruct(root)
        self.assertEqual(result['state'], 'conflict')
        self.assertTrue(result['authority_errors'])
        self.assertEqual(read_file(decision_path), damaged)
        # Publication faults preserve visible evidence and never overwrite.
        fault_root, fault_ev = self.new_campaign('publication-faults')
        fr, fi = self.make_invalid_attempt(fault_ev, '01', root=fault_root)
        fauth = self.build_auth(
            fault_ev, '01', 'attempt-1', fi['manifest_sha256'],
            'exclude_only', 'measurement_invalid', root=fault_root)
        def partial_write(fd, chunk):
            os.write(fd, chunk[:5])
            raise OSError('injected partial write failure')
        lock = evidence.acquire_campaign_lock(fault_root, 'exclusive')
        try:
            with mock.patch.object(
                    evidence, '_write_once', side_effect=partial_write):
                with self.assertRaises(evidence.PublicationError) as cm:
                    evidence.publish_authorization_record(
                        fault_root, fauth, lock=lock)
            self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        finally:
            lock.release()
        partial_path = os.path.join(
            fault_root, 'authorizations',
            evidence.content_addressed_name('authorization', fauth))
        self.assertTrue(os.path.exists(partial_path))
        partial_bytes = read_file(partial_path)
        self.assertLess(len(partial_bytes), len(fauth))
        self.assertEqual(
            self.reconstruct(fault_root)['state'], 'conflict')
        self.assertEqual(read_file(partial_path), partial_bytes)
        with self.assertRaises(evidence.PublicationError) as cm:
            self.publish_auth(fault_root, fauth)
        self.assertEqual(cm.exception.code, 'file_exists_no_overwrite')
        self.assertEqual(read_file(partial_path), partial_bytes)
        # Parent sync and readback failures are structured; visible file kept.
        for fault, expected_code in [
            ('parent_sync', 'file_parent_sync_failed'),
            ('readback', 'file_readback_mismatch'),
        ]:
            tag = 'fault-' + fault
            r2, ev2 = self.new_campaign(tag)
            _res, info2 = self.make_invalid_attempt(ev2, '01', root=r2)
            a2 = self.build_auth(
                ev2, '01', 'attempt-1', info2['manifest_sha256'],
                'exclude_only', 'measurement_invalid', root=r2)
            lock2 = evidence.acquire_campaign_lock(r2, 'exclusive')
            try:
                if fault == 'parent_sync':
                    real_fsync = evidence._fsync_dir
                    def fail_auth_dir(path):
                        if os.path.basename(path) == 'authorizations':
                            raise OSError('dir eio')
                        return real_fsync(path)
                    patcher = mock.patch.object(
                        evidence, '_fsync_dir', side_effect=fail_auth_dir)
                else:
                    patcher = mock.patch.object(
                        evidence, '_read_published_bytes',
                        return_value=b'wrong')
                with patcher:
                    with self.assertRaises(evidence.PublicationError) as cm:
                        evidence.publish_authorization_record(
                            r2, a2, lock=lock2)
                self.assertEqual(cm.exception.code, expected_code)
            finally:
                lock2.release()
            visible = os.path.join(
                r2, 'authorizations',
                evidence.content_addressed_name('authorization', a2))
            self.assertEqual(read_file(visible), a2)

    def test_partial_inventory_binding_and_quiescence(self):
        root, ev = self.new_campaign('inventory')
        res = self.make_incomplete_attempt(
            ev, '01', 'attempt-1',
            files={'stdout.log': b'partial output\n',
                   'start.txt': b'start_utc=2026-12-21T12:00:00Z\n'},
            root=root)
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            with self.assertRaises(evidence.IndeterminateError):
                evidence.record_partial_inventory(
                    root, '01', 'attempt-1', lock=lock,
                    observation_utc='2026-12-21T12:02:00Z',
                    quiescence_observation=None)
            with self.assertRaises(evidence.IndeterminateError):
                evidence.record_partial_inventory(
                    root, '01', 'attempt-1', lock=lock,
                    observation_utc='2026-12-21T12:02:00Z',
                    quiescence_observation={
                        'status': 'unknown', 'observed_utc':
                        '2026-12-21T12:02:00Z', 'source': 'synthetic'})
            rec = evidence.record_partial_inventory(
                root, '01', 'attempt-1', lock=lock,
                observation_utc='2026-12-21T12:02:00Z',
                quiescence_observation=self.quiescence())
        finally:
            lock.release()
        parsed = rec['parsed']
        self.assertEqual(parsed['seq_id'], '01')
        self.assertEqual(parsed['attempt_id'], 'attempt-1')
        self.assertEqual(parsed['capture_kind'], 'legacy')
        self.assertEqual(parsed['quiescence_state'], 'positive_quiescent')
        paths = [e['path'] for e in parsed['entries']]
        self.assertEqual(paths, sorted(paths, key=lambda p: p.encode()))
        self.assertIn('capture-01/attempt-1/stdout.log', paths)
        missing = parsed['missing_expected']
        self.assertIn('capture-01/attempt-1/child.txt', missing)
        self.assertIn('capture-01/attempt-1/command.txt', missing)
        self.assertIn('capture-01/attempt-1/validation.txt', missing)
        self.assertEqual(parsed['observation_failures'], {})
        self.assertEqual(
            os.path.basename(rec['path']),
            evidence.content_addressed_name(
                'partial-inventory', read_file(rec['path'])))
        self.assertFalse(os.path.exists(
            os.path.join(res.attempt_dir, 'attempt.manifest')))
        # Deterministic builder independent of input ordering and stable across
        # a later observation timestamp.
        entries = [('capture-01/attempt-1/stdout.log', 'file', 15,
                    hashlib.sha256(b'partial output\n').hexdigest()),
                   ('capture-01/attempt-1', 'directory', None, None)]
        inv_a = evidence.build_partial_inventory_bytes(
            campaign_id=evidence.derive_campaign_id(ev['prereg']),
            campaign_root=root, seq_id='01', attempt_id='attempt-1',
            capture_kind='legacy',
            observation_utc='2026-12-21T12:02:00Z',
            quiescence_observation=self.quiescence(),
            entries=entries, missing_expected=['capture-01/attempt-1/child.txt'],
            observation_failures={})
        inv_b = evidence.build_partial_inventory_bytes(
            campaign_id=evidence.derive_campaign_id(ev['prereg']),
            campaign_root=root, seq_id='01', attempt_id='attempt-1',
            capture_kind='legacy',
            observation_utc='2026-12-21T12:02:00Z',
            quiescence_observation=self.quiescence(),
            entries=list(reversed(entries)),
            missing_expected=['capture-01/attempt-1/child.txt'],
            observation_failures={})
        self.assertEqual(inv_a, inv_b)
        # Authorization binds the original inventory; later observation time
        # does not invalidate unchanged evidence.
        obs = self.raw_obs(rec['sha256'])
        auth = self.build_auth(
            ev, '01', 'attempt-1', rec['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root)
        self.publish_auth(root, auth, raw_obs=obs)
        # Changed evidence after authorization invalidates the binding.
        write_file(os.path.join(res.attempt_dir, 'stdout.log'),
                   b'changed output\n')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_authorization_policy(
                root, auth, raw_result_observation=obs)
        self.assertEqual(cm.exception.code, 'prior_evidence_changed')
        # Inaccessible/indeterminate evidence is recorded and denies binding.
        root2, ev2 = self.new_campaign('inventory-indeterminate')
        res2 = self.make_incomplete_attempt(
            ev2, '01', 'attempt-1',
            files={'stdout.log': b'partial\n'}, root=root2)
        real_read = evidence._read_regular_bytes

        def fail_stdout(path, *, label='file', **kw):
            if os.path.basename(path) == 'stdout.log':
                raise evidence.IndeterminateError(
                    'authority_record_unreadable', 'injected')
            return real_read(path, label=label, **kw)

        lock2 = evidence.acquire_campaign_lock(root2, 'exclusive')
        try:
            with mock.patch.object(evidence, '_read_regular_bytes',
                                   side_effect=fail_stdout):
                bad_rec = evidence.record_partial_inventory(
                    root2, '01', 'attempt-1', lock=lock2,
                    observation_utc='2026-12-21T12:02:00Z',
                    quiescence_observation=self.quiescence())
        finally:
            lock2.release()
        self.assertTrue(bad_rec['parsed']['observation_failures'])
        bad_auth = self.build_auth(
            ev2, '01', 'attempt-1', bad_rec['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root2)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            self.publish_auth(root2, bad_auth,
                              raw_obs=self.raw_obs(bad_rec['sha256']))
        self.assertEqual(cm.exception.code, 'inventory_indeterminate_evidence')
        # Missing raw-result observation fails closed.
        rail = self.build_auth(
            ev2, '01', 'attempt-1', H('missing'), 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root2)
        with self.assertRaises(evidence.IndeterminateError) as cm:
            self.publish_auth(root2, rail, raw_obs=None)
        self.assertEqual(cm.exception.code, 'raw_result_observation_required')

    def test_objective_selection_and_selection_bias_safeguards(self):
        root, ev = self.new_campaign('selection')
        # Valid unexpectedly slow/fast measurements remain valid progress.
        res1, info1 = self.make_attempt(
            ev, '01', outcome_reason='unexpectedly_slow_runtime', root=root)
        pred2 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', info1['identity_sha256'],
            info1['manifest_sha256'])
        res2, info2 = self.make_attempt(
            ev, '02', predecessor=pred2,
            outcome_reason='unexpectedly_fast_runtime', root=root)
        assessment = self.reconstruct(root)
        self.assertEqual(assessment['state'], 'ok')
        self.assertEqual(assessment['contiguous_prefix'], ['01', '02'])
        self.assertEqual(assessment['first_unresolved_cell'], '03')
        # Closed criterion identifiers; no token heuristics or unsupported names.
        for bad_code in ('unexpectedly_slow', 'faster_result',
                         'protocol_violation', 'capture_interrupted_incomplete'):
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence._validate_objective_criterion(bad_code)
            self.assertEqual(cm.exception.code, 'objective_criterion_unsupported')
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.build_preregistration_bytes(
                    design_sha256=ev['design'], plan_sha256=ev['plan'],
                    candidate_fingerprint_sha256=ev['fp_sha'],
                    source_bundle_sha256=ev['bundle_sha'],
                    approved_prefix_end=42, captures=self.captures(42),
                    objective_criteria=[bad_code])
            self.assertEqual(cm.exception.code, 'objective_criterion_unsupported')
        # Unsupported/retrospective/performance names cannot authorize.
        for bad_code in ('retrospective_invented', 'faster_result',
                         'capture_interrupted_incomplete'):
            auth = self.build_auth(
                ev, '01', 'attempt-1', info1['manifest_sha256'], 'replace',
                bad_code, replacement='attempt-2', root=root)
            with self.assertRaises(evidence.ValidationError) as cm:
                self.publish_auth(root, auth)
            self.assertEqual(cm.exception.code,
                             'objective_criterion_unsupported')
        # A valid complete attempt cannot satisfy measurement_invalid.
        valid_auth = self.build_auth(
            ev, '01', 'attempt-1', info1['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root)
        with self.assertRaises(evidence.ValidationError) as cm:
            self.publish_auth(root, valid_auth)
        self.assertEqual(cm.exception.code, 'objective_criterion_not_satisfied')
        # Supported measurement_invalid applies to a scientifically invalid
        # structurally complete attempt.
        root_inv, ev_inv = self.new_campaign('measurement-invalid')
        _ri, info_inv = self.make_invalid_attempt(ev_inv, '01', root=root_inv)
        inv_auth = self.build_auth(
            ev_inv, '01', 'attempt-1', info_inv['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_inv)
        self.publish_auth(root_inv, inv_auth)
        inv_dec = self.build_decision(ev_inv, inv_auth, root=root_inv)
        self.publish_decision(root_inv, inv_dec)
        inv_assess = self.reconstruct(root_inv)
        self.assertEqual(inv_assess['state'], 'ok')
        self.assertEqual(inv_assess['authorized_replacement_admission']
                         ['attempt_id'], 'attempt-2')
        # Supported attempt_incomplete applies to an incomplete attempt with
        # valid bound inventory and typed no_valid_result_established.
        root_inc_ok, ev_inc_ok = self.new_campaign('attempt-incomplete-ok')
        self.make_incomplete_attempt(
            ev_inc_ok, '01', 'attempt-1',
            files={'stdout.log': b'partial\n'}, root=root_inc_ok)
        inv_ok = self.record_inventory(root_inc_ok)
        obs_ok = self.raw_obs(inv_ok['sha256'])
        inc_ok_auth = self.build_auth(
            ev_inc_ok, '01', 'attempt-1', inv_ok['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root_inc_ok)
        self.publish_auth(root_inc_ok, inc_ok_auth, raw_obs=obs_ok)
        inc_ok_dec = self.build_decision(ev_inc_ok, inc_ok_auth,
                                         root=root_inc_ok)
        self.publish_decision(root_inc_ok, inc_ok_dec, raw_obs=obs_ok)
        inc_ok_assess = self.reconstruct(
            root_inc_ok,
            raw_result_observations={'capture-01/attempt-1': obs_ok})
        self.assertEqual(inc_ok_assess['state'], 'ok')
        self.assertEqual(inc_ok_assess['authorized_replacement_admission']
                         ['attempt_id'], 'attempt-2')
        # Valid-but-inconclusive distinction is preserved and cannot be
        # invalidated under measurement_invalid.
        root_vb, ev_vb = self.new_campaign('valid-but-inconclusive')
        _r, info_vb = self.make_attempt(
            ev_vb, '01', validation_status='pass',
            outcome_class='valid_but_inconclusive',
            outcome_reason='loss_window', root=root_vb)
        vb = self.reconstruct(root_vb)
        self.assertEqual(vb['contiguous_prefix'], ['01'])
        cell = vb['cells']['01']
        self.assertTrue(cell['attempts'][0]['scientifically_valid'])
        self.assertFalse(cell['decision_grade'])
        self.assertEqual(cell['outcome_class'], 'valid_but_inconclusive')
        vb_auth = self.build_auth(
            ev_vb, '01', 'attempt-1', info_vb['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_vb)
        with self.assertRaises(evidence.ValidationError) as cm:
            self.publish_auth(root_vb, vb_auth)
        self.assertEqual(cm.exception.code, 'objective_criterion_not_satisfied')
        # Visible valid raw result with incomplete publication blocks
        # attempt_incomplete.
        root_inc, ev_inc = self.new_campaign('incomplete-valid')
        res_inc = self.make_incomplete_attempt(
            ev_inc, '01', 'attempt-1',
            files={'stdout.log': b'raw result\n'}, root=root_inc)
        inv = self.record_inventory(root_inc)
        raw_valid = {
            'capture-01/attempt-1': self.raw_obs(
                inv['sha256'], determination='valid_visible_result')}
        st = evidence.classify_attempt_structural_state(
            res_inc.attempt_dir, raw_result_valid=True)
        self.assertEqual(st['state'],
                         'incomplete_publication_with_valid_result')
        inc_assess = self.reconstruct(
            root_inc, raw_result_observations=raw_valid)
        self.assertEqual(inc_assess['cells']['01']['state'],
                         'incomplete_publication_with_valid_result')
        inc_auth = self.build_auth(
            ev_inc, '01', 'attempt-1', inv['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root_inc)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            self.publish_auth(root_inc, inc_auth,
                              raw_obs=raw_valid['capture-01/attempt-1'])
        self.assertEqual(cm.exception.code,
                         'incomplete_publication_with_valid_result')
        # Lost acknowledgement/final synchronization cannot authorize
        # replacement of otherwise valid evidence under any closed criterion.
        root_ack, ev_ack = self.new_campaign('ack-loss')
        _r, info_ack = self.make_attempt(ev_ack, '01', root=root_ack)
        for code in ('measurement_invalid', 'attempt_incomplete'):
            ack_auth = self.build_auth(
                ev_ack, '01', 'attempt-1', info_ack['manifest_sha256'],
                'replace', code, replacement='attempt-2', root=root_ack)
            with self.assertRaises(evidence.ValidationError) as cm:
                self.publish_auth(root_ack, ack_auth)
            self.assertEqual(cm.exception.code,
                             'objective_criterion_not_satisfied')

    def test_f1_typed_raw_result_observation_contract(self):
        root, ev = self.new_campaign('raw-observation')
        res = self.make_incomplete_attempt(
            ev, '01', 'attempt-1',
            files={'stdout.log': b'partial\n'}, root=root)
        inv = self.record_inventory(root)
        good = self.raw_obs(inv['sha256'])
        auth = self.build_auth(
            ev, '01', 'attempt-1', inv['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root)
        # Missing/Boolean/malformed/mismatched/stale/indeterminate refuse.
        bad_observations = [
            (None, 'raw_result_observation_required'),
            ({'scientifically_valid_visible': False, 'source': 'legacy'},
             'raw_result_observation_invalid'),
            (dict(good, schema='wrong-schema'),
             'raw_result_observation_schema'),
            (dict(good, seq_id='02'),
             'raw_result_observation_attempt_mismatch'),
            (dict(good, attempt_id='attempt-2'),
             'raw_result_observation_attempt_mismatch'),
            (dict(good, inventory_sha256=H('other-inventory')),
             'raw_result_observation_inventory_mismatch'),
            (dict(good, determination='unknown'),
             'raw_result_observation_determination'),
            (dict(good, determination='indeterminate'),
             'raw_result_observation_indeterminate'),
            (dict(good, observed_utc='not-a-timestamp'),
             'calendar_timestamp_invalid'),
            (dict(good, validator_identity=''),
             'raw_result_observation_invalid'),
            (dict(good, extra_field='x'),
             'raw_result_observation_invalid'),
            (dict(good, determination=[]),
             'raw_result_observation_determination'),
            (dict(good, determination={}),
             'raw_result_observation_determination'),
            (dict(good, determination=None),
             'raw_result_observation_determination'),
            (dict(good, determination=True),
             'raw_result_observation_determination'),
            (dict(good, determination=1),
             'raw_result_observation_determination'),
        ]
        for obs, expected in bad_observations:
            with self.subTest(expected=expected):
                err_type = (evidence.IndeterminateError
                            if expected in (
                                'raw_result_observation_required',
                                'raw_result_observation_indeterminate')
                            else evidence.ValidationError)
                with self.assertRaises((evidence.ValidationError,
                                        evidence.IndeterminateError)) as cm:
                    self.publish_auth(root, auth, raw_obs=obs)
                self.assertEqual(cm.exception.code, expected)
                self.assertIsInstance(cm.exception, err_type)
        # Missing observation during read-only reconstruction is explicit
        # indeterminate rather than silently generic incomplete.
        assess_missing = self.reconstruct(root)
        self.assertEqual(assess_missing['state'], 'indeterminate')
        self.assertEqual(assess_missing['cells']['01']['state'], 'incomplete')
        self.assertIn('raw_result_observation_required',
                      [c['code'] for c in assess_missing['conflicts']])
        self.assertEqual(
            assess_missing['cells']['01']['attempts'][0]['state'],
            'identity_present_manifest_missing')
        malformed_map = {
            'capture-01/attempt-1': {
                'scientifically_valid_visible': False, 'source': 'legacy'}}
        assess_malformed = self.reconstruct(
            root, raw_result_observations=malformed_map)
        self.assertEqual(assess_malformed['state'], 'conflict')
        self.assertIn('raw_result_observation_invalid',
                      [c['code'] for c in assess_malformed['conflicts']])
        self.assertEqual(
            self.admit(root, seq='01', attempt='attempt-2',
                       raw_result_observations=malformed_map)['result'],
            'refused_conflict')
        unhashable_map = {
            'capture-01/attempt-1': dict(good, determination=[])}
        assess_unhashable = self.reconstruct(
            root, raw_result_observations=unhashable_map)
        self.assertEqual(assess_unhashable['state'], 'conflict')
        self.assertIn('raw_result_observation_determination',
                      [c['code'] for c in assess_unhashable['conflicts']])
        self.assertEqual(
            self.admit(root, seq='01', attempt='attempt-2',
                       raw_result_observations=unhashable_map)['result'],
            'refused_conflict')
        # Model-authored valid observation permits publication; decision
        # publication also requires the valid typed observation.
        self.publish_auth(root, auth, raw_obs=good)
        decision = self.build_decision(ev, auth, root=root)
        with self.assertRaises(evidence.IndeterminateError) as cm:
            self.publish_decision(root, decision, raw_obs=None)
        self.assertEqual(cm.exception.code, 'raw_result_observation_required')
        self.assertFalse(os.path.exists(os.path.join(
            root, 'decisions',
            evidence.content_addressed_name('decision', decision))))
        self.publish_decision(root, decision, raw_obs=good)
        ok = self.reconstruct(
            root, raw_result_observations={'capture-01/attempt-1': good})
        self.assertEqual(ok['state'], 'ok')
        self.assertEqual(ok['authorized_replacement_admission']['attempt_id'],
                         'attempt-2')
        # Current evidence changed under the observation/inventory binding.
        write_file(os.path.join(res.attempt_dir, 'stdout.log'), b'changed\n')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_decision_policy(
                root, decision, raw_result_observation=good)
        self.assertEqual(cm.exception.code, 'prior_evidence_changed')

    def test_f1_preregistration_criterion_serialization(self):
        root, ev = self.new_campaign('criterion-serialization')
        # Simple sorted unique canonical values; no parameter encoding.
        raw = evidence.build_preregistration_bytes(
            design_sha256=ev['design'], plan_sha256=ev['plan'],
            candidate_fingerprint_sha256=ev['fp_sha'],
            source_bundle_sha256=ev['bundle_sha'],
            approved_prefix_end=42, captures=self.captures(42),
            objective_criteria=['measurement_invalid', 'attempt_incomplete',
                                'measurement_invalid'])
        parsed = evidence.parse_preregistration_bytes(raw)
        self.assertEqual(parsed['objective_criteria'],
                         ['attempt_incomplete', 'measurement_invalid'])
        self.assertEqual(
            raw.count(b'objective_criterion='), 2)
        self.assertNotIn(b':', raw.split(b'objective_criterion=')[1]
                         .split(b'\n', 1)[0])
        # Empty criteria preserve existing Group A bytes/field absence.
        empty_twice = evidence.build_preregistration_bytes(
            design_sha256=ev['design'], plan_sha256=ev['plan'],
            candidate_fingerprint_sha256=ev['fp_sha'],
            source_bundle_sha256=ev['bundle_sha'],
            approved_prefix_end=42, captures=self.captures(42))
        self.assertNotIn(b'objective_criterion', empty_twice)
        self.assertEqual(evidence.parse_preregistration_bytes(
            empty_twice)['objective_criteria'], [])
        # Duplicate/unsorted/unsupported/parameterized raw values refuse.
        fields = evidence.parse_checksummed_fields(
            raw, repeated_keys={'capture', 'objective_criterion'})
        base_fields = [(k, v) for k, v in fields
                       if k != 'objective_criterion']
        for extra, expected in [
            ([(b'objective_criterion', b'measurement_invalid'),
              (b'objective_criterion', b'measurement_invalid')],
             'preregistration_objective_criteria_order'),
            ([(b'objective_criterion', b'measurement_invalid'),
              (b'objective_criterion', b'attempt_incomplete')],
             'preregistration_objective_criteria_order'),
            ([(b'objective_criterion', b'protocol_violation')],
             'objective_criterion_unsupported'),
            ([(b'objective_criterion', b'measurement_invalid:x')],
             'objective_criterion_invalid'),
        ]:
            bad = evidence.serialize_checksummed_fields(
                base_fields + [(k.decode(), v.decode()) for k, v in extra],
                repeated_keys={'capture', 'objective_criterion'})
            with self.assertRaises(evidence.ValidationError) as cm:
                evidence.parse_preregistration_bytes(bad)
            self.assertEqual(cm.exception.code, expected)

    def test_f1_later_invalidation_policy_split(self):
        # Supported invalidation of an invalid precursor changes accepted
        # predecessor; immutable successor reports predecessor_changed.
        root, ev = self.new_campaign('supported-predecessor-change')
        _r1, info1 = self.make_invalid_attempt(ev, '01', root=root)
        pred2 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', info1['identity_sha256'],
            info1['manifest_sha256'])
        _r2, info2 = self.make_attempt(
            ev, '02', predecessor=pred2, root=root)
        pred3 = evidence.compute_predecessor_binding(
            '02', 'attempt-1', info2['identity_sha256'],
            info2['manifest_sha256'])
        self.make_attempt(ev, '03', predecessor=pred3, root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info1['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        self.publish_decision(root, decision)
        sha = hashlib.sha256(decision).hexdigest()
        _r3, info3 = self.make_attempt(
            ev, '01', 'attempt-2', replacement=sha, root=root)
        changed = self.reconstruct(root)
        self.assertEqual(changed['predecessor_status'],
                         'predecessor_changed')
        self.assertIn('predecessor_changed',
                      [c['code'] for c in changed['conflicts']])
        self.assertTrue(changed['post_gap_conflict'])
        self.assertEqual(changed['contiguous_prefix'], ['01'])
        self.assertEqual(changed['first_unresolved_cell'], '02')
        self.assertIsNone(changed['next_admissible_capture'])
        # Unsupported valid-result invalidation is refused and preserved.
        root_u, ev_u = self.new_campaign('unsupported-valid-invalidation')
        _ru, info_u = self.make_attempt(ev_u, '01', root=root_u)
        unsupported = self.build_auth(
            ev_u, '01', 'attempt-1', info_u['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_u)
        with self.assertRaises(evidence.ValidationError) as cm:
            self.publish_auth(root_u, unsupported)
        self.assertEqual(cm.exception.code, 'objective_criterion_not_satisfied')
        self.assertEqual(self.reconstruct(root_u)['contiguous_prefix'], ['01'])


    def test_f3_qualification_outcomes_applicability_and_conflicts(self):
        root, ev = self.new_campaign('qualification-matrix')
        success = self.build_receipt('host-qualification', ev, root)
        q_success = self.publish_receipt(root, 'host-qualification', success)
        gate = evidence.validate_qualification_gate(
            root, 'host-qualification',
            **self.gate_args(q_success['sha256']))
        self.assertTrue(gate['ok'])
        self.assertEqual(gate['applicable_sha256s'], [q_success['sha256']])
        # Mandatory operational expectations have no unchecked None defaults.
        with self.assertRaises(TypeError):
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                qualification_sha256=q_success['sha256'])
        # Missing named receipt refuses.
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                **self.gate_args(H('missing-qualification-receipt')))
        self.assert_gate_refused(cm, 'qualification_missing')
        # Malformed-schema record with valid content-addressed name refuses.
        root_sch, ev_sch = self.new_campaign('qualification-bad-schema')
        receipt_sch = self.build_receipt(
            'host-qualification', ev_sch, root_sch)
        fields_sch = evidence.parse_checksummed_fields(receipt_sch)
        bad_receipt = evidence.serialize_checksummed_fields(
            [(k, 'wrong-schema' if k == 'schema' else v)
             for k, v in fields_sch])
        bad_name = evidence.content_addressed_name(
            'host-qualification', bad_receipt)
        write_file(os.path.join(root_sch, 'qualification', bad_name),
                   bad_receipt)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_sch, 'host-qualification',
                **self.gate_args(bad_name[len('host-qualification-'):-4]))
        self.assert_gate_refused(cm, 'authority_record_schema_invalid')
        self.assertEqual(
            read_file(os.path.join(root_sch, 'qualification', bad_name)),
            bad_receipt)
        # Wrong-kind / cross-gate refusal and kind independence.
        attribution = self.build_receipt(
            'attribution-validation', ev, root)
        q_attr = self.publish_receipt(
            root, 'attribution-validation', attribution)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                **self.gate_args(q_attr['sha256']))
        self.assert_gate_refused(cm, 'qualification_missing')
        self.assertTrue(evidence.validate_qualification_gate(
            root, 'host-qualification',
            **self.gate_args(q_success['sha256']))['ok'])
        # Mismatched mandatory operational expectations refuse.
        for override, cause in [
            ({'host': 'other-host'}, 'qualification_applicability_mismatch'),
            ({'perf': 'other-perf'}, 'qualification_applicability_mismatch'),
            ({'version': 'other-perf-version'},
             'qualification_applicability_mismatch'),
            ({'event': 'other-event'}, 'qualification_applicability_mismatch'),
            ({'frequency': 'other-freq'}, 'qualification_applicability_mismatch'),
            ({'command': ['perf', 'other']},
             'qualification_applicability_mismatch'),
        ]:
            with self.subTest(expectation=override):
                with self.assertRaises(evidence.AuthorityCorruption) as cm:
                    evidence.validate_qualification_gate(
                        root, 'host-qualification',
                        **self.gate_args(q_success['sha256'], **override))
                self.assert_gate_refused(cm, cause)
        # Genuinely different applicability does not conflict with this gate.
        fail_diff = self.build_receipt(
            'host-qualification', ev, root, outcome='failed',
            host='other-host')
        q_fail_diff = self.publish_receipt(
            root, 'host-qualification', fail_diff)
        self.assertTrue(evidence.validate_qualification_gate(
            root, 'host-qualification',
            **self.gate_args(q_success['sha256']))['ok'])
        self.assertEqual(read_file(q_fail_diff['path']), fail_diff)
        # Same applicability with different timestamp/digest conflicts.
        fail_same = self.build_receipt(
            'host-qualification', ev, root, outcome='failed',
            created='2026-12-21T12:11:00Z')
        q_fail_same = self.publish_receipt(
            root, 'host-qualification', fail_same)
        self.assertNotEqual(q_fail_same['sha256'], q_success['sha256'])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                **self.gate_args(q_success['sha256']))
        self.assert_gate_refused(cm, 'qualification_outcome_conflict')
        self.assertEqual(read_file(q_success['path']), success)
        self.assertEqual(read_file(q_fail_same['path']), fail_same)
        self.assertTrue(evidence.validate_qualification_gate(
            root, 'attribution-validation',
            **self.gate_args(q_attr['sha256']))['ok'])
        # Failed-only and incomplete-only receipts refuse and are preserved.
        root_f, ev_f = self.new_campaign('qualification-failed')
        failed = self.build_receipt(
            'host-qualification', ev_f, root_f, outcome='failed')
        q_failed = self.publish_receipt(root_f, 'host-qualification', failed)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_f, 'host-qualification',
                **self.gate_args(q_failed['sha256']))
        self.assert_gate_refused(cm, 'qualification_failed')
        self.assertEqual(read_file(q_failed['path']), failed)
        root_i, ev_i = self.new_campaign('qualification-incomplete')
        incomplete = self.build_receipt(
            'host-qualification', ev_i, root_i, outcome='incomplete')
        q_incomplete = self.publish_receipt(
            root_i, 'host-qualification', incomplete)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_i, 'host-qualification',
                **self.gate_args(q_incomplete['sha256']))
        self.assert_gate_refused(cm, 'qualification_incomplete')
        self.assertEqual(read_file(q_incomplete['path']), incomplete)
        # Multiple applicable successful receipts are allowed.
        root_m, ev_m = self.new_campaign('qualification-multiple-success')
        succ1 = self.build_receipt('host-qualification', ev_m, root_m)
        succ2 = self.build_receipt(
            'host-qualification', ev_m, root_m,
            created='2026-12-21T12:12:00Z')
        q1 = self.publish_receipt(root_m, 'host-qualification', succ1)
        q2 = self.publish_receipt(root_m, 'host-qualification', succ2)
        self.assertNotEqual(q1['sha256'], q2['sha256'])
        for q, receipt in ((q1, succ1), (q2, succ2)):
            gate = evidence.validate_qualification_gate(
                root_m, 'host-qualification',
                **self.gate_args(q['sha256']))
            self.assertTrue(gate['ok'])
            self.assertEqual(gate['applicable_sha256s'],
                             sorted([q1['sha256'], q2['sha256']]))
            self.assertEqual(read_file(q['path']), receipt)
        # Success plus incomplete under identical applicability conflicts.
        root_mi, ev_mi = self.new_campaign('qualification-success-incomplete')
        succ_mi = self.build_receipt(
            'host-qualification', ev_mi, root_mi)
        inc_mi = self.build_receipt(
            'host-qualification', ev_mi, root_mi, outcome='incomplete',
            created='2026-12-21T12:13:00Z')
        q_succ_mi = self.publish_receipt(
            root_mi, 'host-qualification', succ_mi)
        q_inc_mi = self.publish_receipt(
            root_mi, 'host-qualification', inc_mi)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_mi, 'host-qualification',
                **self.gate_args(q_succ_mi['sha256']))
        self.assert_gate_refused(cm, 'qualification_outcome_conflict')
        self.assertEqual(read_file(q_inc_mi['path']), inc_mi)
        # Corrupt other-kind record does not block this kind's gate.
        root_k, ev_k = self.new_campaign('qualification-kind-independent')
        host_k = self.build_receipt(
            'host-qualification', ev_k, root_k)
        q_host_k = self.publish_receipt(
            root_k, 'host-qualification', host_k)
        attr_k = self.build_receipt(
            'attribution-validation', ev_k, root_k)
        q_attr_k = self.publish_receipt(
            root_k, 'attribution-validation', attr_k)
        write_file(q_attr_k['path'], attr_k[:-5])
        self.assertTrue(evidence.validate_qualification_gate(
            root_k, 'host-qualification',
            **self.gate_args(q_host_k['sha256']))['ok'])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_k, 'attribution-validation',
                **self.gate_args(q_attr_k['sha256']))
        self.assert_gate_refused(cm, 'authority_record_filename_digest_mismatch')
        # Interrupted receipt publication leaves preserved partial bytes and
        # refuses the applicable gate.
        root_pub, ev_pub = self.new_campaign('qualification-partial-publish')
        receipt_pub = self.build_receipt(
            'host-qualification', ev_pub, root_pub)
        def partial_write(fd, chunk):
            os.write(fd, chunk[:5])
            raise OSError('qualification partial write failure')
        lock_pub = evidence.acquire_campaign_lock(root_pub, 'exclusive')
        try:
            with mock.patch.object(evidence, '_write_once',
                                   side_effect=partial_write):
                with self.assertRaises(evidence.PublicationError) as cm:
                    evidence.publish_qualification_receipt(
                        root_pub, 'host-qualification', receipt_pub,
                        lock=lock_pub)
            self.assertEqual(cm.exception.code, 'file_write_or_fsync_failed')
        finally:
            lock_pub.release()
        partial_path = os.path.join(
            root_pub, 'qualification',
            evidence.content_addressed_name(
                'host-qualification', receipt_pub))
        self.assertTrue(os.path.exists(partial_path))
        partial_bytes = read_file(partial_path)
        self.assertLess(len(partial_bytes), len(receipt_pub))
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_pub, 'host-qualification',
                **self.gate_args(
                    evidence.content_addressed_name(
                        'host-qualification', receipt_pub)
                    .replace('host-qualification-', '')
                    .replace('.txt', '')))
        self.assert_gate_refused(cm, 'authority_record_filename_digest_mismatch')
        self.assertEqual(read_file(partial_path), partial_bytes)
        # Unreadable qualification receipt refuses gate and preserves bytes.
        root_u, ev_u = self.new_campaign('qualification-unreadable')
        receipt_u = self.build_receipt(
            'host-qualification', ev_u, root_u)
        q_u = self.publish_receipt(root_u, 'host-qualification', receipt_u)
        real_read = evidence._read_regular_bytes

        def fail_receipt_read(path, **kw):
            if os.path.abspath(path) == os.path.abspath(q_u['path']):
                raise evidence.IndeterminateError(
                    'authority_record_unreadable', 'injected')
            return real_read(path, **kw)

        with mock.patch.object(evidence, '_read_regular_bytes',
                               side_effect=fail_receipt_read):
            with self.assertRaises(evidence.AuthorityCorruption) as cm:
                evidence.validate_qualification_gate(
                    root_u, 'host-qualification',
                    **self.gate_args(q_u['sha256']))
        self.assert_gate_refused(cm, 'authority_record_unreadable')
        self.assertEqual(read_file(q_u['path']), receipt_u)
        # Corrupt same-kind record / unidentifiable record refuses gate,
        # preserves bytes and never affects campaign progress/prefix.
        root_c, ev_c = self.new_campaign('qualification-corrupt')
        corrupt_receipt = self.build_receipt(
            'host-qualification', ev_c, root_c)
        q_c = self.publish_receipt(
            root_c, 'host-qualification', corrupt_receipt)
        write_file(q_c['path'], corrupt_receipt[:-5])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_c, 'host-qualification',
                **self.gate_args(q_c['sha256']))
        self.assert_gate_refused(cm, 'authority_record_filename_digest_mismatch')
        self.assertEqual(read_file(q_c['path']), corrupt_receipt[:-5])
        root_x, ev_x = self.new_campaign('qualification-unidentified')
        valid_x = self.build_receipt(
            'host-qualification', ev_x, root_x)
        q_x = self.publish_receipt(root_x, 'host-qualification', valid_x)
        unexpected = os.path.join(
            root_x, 'qualification', 'unexpected.txt')
        write_file(unexpected, b'unexpected')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_x, 'host-qualification',
                **self.gate_args(q_x['sha256']))
        self.assert_gate_refused(cm, 'qualification_record_unidentifiable')
        self.assertEqual(read_file(unexpected), b'unexpected')
        status = self.reconstruct(root_c)
        self.assertEqual(status['state'], 'ok')
        self.assertEqual(status['next_admissible_capture']['seq_id'], '01')
        status_x = self.reconstruct(root_x)
        self.assertEqual(status_x['state'], 'ok')
        self.assertEqual(status_x['next_admissible_capture']['seq_id'], '01')

    def test_binding_clarification_b_acyclic_authority_publication(self):
        root, ev = self.new_campaign('acyclic', publish=False)
        os.unlink(os.path.join(root, 'preregistration.txt'))
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            # Fresh preregistration publication requires candidate evidence,
            # not prior preregistration existence.
            evidence.publish_preregistration_record(
                root, ev['prereg'], lock=lock)
            evidence.publish_approval_record(root, ev['approval'], lock=lock)
            # Qualification publication requires established approval, not a
            # prior qualification record.
            receipt = self.build_receipt(
                'host-qualification', ev, root)
            evidence.publish_qualification_receipt(
                root, 'host-qualification', receipt, lock=lock)
        finally:
            lock.release()
        _r, info = self.make_invalid_attempt(ev, '01', root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        # Decision publication requires pre-existing authorization.
        self.publish_decision(root, decision)
        self.assertEqual(
            self.reconstruct(root)['cells']['01']['state'],
            'excluded_only_terminal')


    def test_correction_0002_perf_version_and_typed_guards(self):
        root, ev = self.new_campaign('perf-version')
        receipt_v1 = self.build_receipt(
            'host-qualification', ev, root,
            version='synthetic-perf-version-1')
        receipt_v2 = self.build_receipt(
            'host-qualification', ev, root,
            version='synthetic-perf-version-2')
        self.assertNotEqual(receipt_v1, receipt_v2)
        parsed_v1 = evidence.parse_qualification_receipt_bytes(
            'host-qualification', receipt_v1,
            approval_bytes=ev['approval'], expected_root=root)
        parsed_v2 = evidence.parse_qualification_receipt_bytes(
            'host-qualification', receipt_v2,
            approval_bytes=ev['approval'], expected_root=root)
        self.assertEqual(parsed_v1['perf_version'],
                         'synthetic-perf-version-1')
        self.assertEqual(parsed_v2['perf_version'],
                         'synthetic-perf-version-2')
        self.assertEqual(
            list(parsed_v1.keys()),
            ['schema', 'campaign_id', 'campaign_root', 'approval_sha256',
             'candidate_fingerprint_sha256', 'source_bundle_sha256',
             'exe_ord_sha256', 'exe_sym_sha256', 'host_identity',
             'perf_identity', 'perf_version', 'perf_event',
             'perf_frequency', 'command_b64', 'outcome', 'created_utc',
             'sha256'])
        q_v1 = self.publish_receipt(
            root, 'host-qualification', receipt_v1)
        q_v2 = self.publish_receipt(
            root, 'host-qualification', receipt_v2)
        self.assertEqual(
            os.path.basename(q_v1['path']),
            evidence.content_addressed_name(
                'host-qualification', receipt_v1))
        self.assertEqual(
            os.path.basename(q_v2['path']),
            evidence.content_addressed_name(
                'host-qualification', receipt_v2))
        gate_v1 = evidence.validate_qualification_gate(
            root, 'host-qualification',
            **self.gate_args(q_v1['sha256'], version='synthetic-perf-version-1'))
        self.assertTrue(gate_v1['ok'])
        self.assertEqual(gate_v1['applicable_sha256s'], [q_v1['sha256']])
        gate_v2 = evidence.validate_qualification_gate(
            root, 'host-qualification',
            **self.gate_args(q_v2['sha256'], version='synthetic-perf-version-2'))
        self.assertTrue(gate_v2['ok'])
        self.assertEqual(gate_v2['applicable_sha256s'], [q_v2['sha256']])
        # Same identity but wrong expected version refuses; version A cannot
        # satisfy version B gate.
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                **self.gate_args(q_v1['sha256'],
                                 version='synthetic-perf-version-2'))
        self.assert_gate_refused(cm, 'qualification_applicability_mismatch')
        # Mandatory expected_perf_version cannot be omitted/defaulted.
        omitted = self.gate_args(q_v1['sha256'])
        omitted.pop('expected_perf_version')
        with self.assertRaises(TypeError):
            evidence.validate_qualification_gate(
                root, 'host-qualification', **omitted)
        for override in ({'version': None}, {'version': ''},
                         {'version': []}, {'version': {}},
                         {'host': None}, {'perf': []}):
            with self.subTest(expectation=override):
                with self.assertRaises(evidence.AuthorityCorruption) as cm:
                    evidence.validate_qualification_gate(
                        root, 'host-qualification',
                        **self.gate_args(q_v1['sha256'], **override))
                self.assert_gate_refused(cm, 'qualification_expectation_invalid')
        # Empty/malformed/non-string persisted versions refuse in builder.
        for bad_version, expected in [
            ('', 'qualification_identity_empty'),
            ([], 'record_value_type'),
            ({}, 'record_value_type'),
            (1, 'record_value_type'),
            (False, 'record_value_type'),
        ]:
            with self.subTest(bad_version=bad_version):
                with self.assertRaises(evidence.ValidationError) as cm:
                    self.build_receipt(
                        'host-qualification', ev, root,
                        version=bad_version)
                self.assertEqual(cm.exception.code, expected)
        # Checksum-valid versionless record reaches schema validation and
        # refuses gate without mutation/preservation loss.
        root_sch, ev_sch = self.new_campaign('versionless-schema')
        base_receipt = self.build_receipt(
            'host-qualification', ev_sch, root_sch)
        fields = evidence.parse_checksummed_fields(base_receipt)
        versionless = evidence.serialize_checksummed_fields(
            [(k, v) for k, v in fields if k != 'perf_version'])
        vless_name = evidence.content_addressed_name(
            'host-qualification', versionless)
        vless_path = os.path.join(root_sch, 'qualification', vless_name)
        write_file(vless_path, versionless)
        with self.assertRaises(evidence.ValidationError) as cm:
            evidence.parse_qualification_receipt_bytes(
                'host-qualification', versionless,
                approval_bytes=ev_sch['approval'], expected_root=root_sch)
        self.assertEqual(cm.exception.code, 'record_field_order')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_sch, 'host-qualification',
                **self.gate_args(vless_name[len('host-qualification-'):-4]))
        self.assert_gate_refused(cm, 'authority_record_schema_invalid')
        self.assertEqual(read_file(vless_path), versionless)
        # Version-A failed/incomplete conflicts only with version A, not B.
        root_v, ev_v = self.new_campaign('perf-version-conflict')
        fail_v1 = self.build_receipt(
            'host-qualification', ev_v, root_v, outcome='failed',
            version='synthetic-perf-version-1')
        succ_v2 = self.build_receipt(
            'host-qualification', ev_v, root_v,
            version='synthetic-perf-version-2')
        q_fail_v1 = self.publish_receipt(
            root_v, 'host-qualification', fail_v1)
        q_succ_v2 = self.publish_receipt(
            root_v, 'host-qualification', succ_v2)
        self.assertTrue(evidence.validate_qualification_gate(
            root_v, 'host-qualification',
            **self.gate_args(q_succ_v2['sha256'],
                             version='synthetic-perf-version-2'))['ok'])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_v, 'host-qualification',
                **self.gate_args(q_fail_v1['sha256'],
                                 version='synthetic-perf-version-1'))
        self.assert_gate_refused(cm, 'qualification_failed')
        succ_v1 = self.build_receipt(
            'host-qualification', ev_v, root_v,
            version='synthetic-perf-version-1',
            created='2026-12-21T12:14:00Z')
        q_succ_v1 = self.publish_receipt(
            root_v, 'host-qualification', succ_v1)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root_v, 'host-qualification',
                **self.gate_args(q_succ_v1['sha256'],
                                 version='synthetic-perf-version-1'))
        self.assert_gate_refused(cm, 'qualification_outcome_conflict')
        self.assertTrue(evidence.validate_qualification_gate(
            root_v, 'host-qualification',
            **self.gate_args(q_succ_v2['sha256'],
                             version='synthetic-perf-version-2'))['ok'])
        # Both qualification kinds bind version and refuse mismatch.
        attribution = self.build_receipt(
            'attribution-validation', ev, root,
            version='synthetic-perf-version-2')
        q_attr = self.publish_receipt(
            root, 'attribution-validation', attribution)
        self.assertTrue(evidence.validate_qualification_gate(
            root, 'attribution-validation',
            **self.gate_args(q_attr['sha256'],
                             version='synthetic-perf-version-2'))['ok'])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'attribution-validation',
                **self.gate_args(q_attr['sha256'],
                                 version='synthetic-perf-version-1'))
        self.assert_gate_refused(cm, 'qualification_applicability_mismatch')
        # Malformed kind/outcome values cannot escape as raw TypeError.
        root_g, ev_g = self.new_campaign('qualification-typed-guards')
        valid_receipt = self.build_receipt(
            'host-qualification', ev_g, root_g)
        q_valid = self.publish_receipt(
            root_g, 'host-qualification', valid_receipt)
        for bad_kind in ([], {}, None, True, 1):
            with self.subTest(bad_kind=bad_kind):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.build_qualification_receipt_bytes(
                        bad_kind, approval_bytes=ev_g['approval'],
                        campaign_root=root_g, host_identity='host',
                        perf_identity='perf', perf_version='v',
                        perf_event='cycles', perf_frequency='99',
                        command_argv=['perf', 'record'], outcome='success',
                        created_utc='2026-12-21T12:10:00Z')
                self.assertEqual(cm.exception.code,
                                 'qualification_kind_invalid')
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.parse_qualification_receipt_bytes(
                        bad_kind, valid_receipt,
                        approval_bytes=ev_g['approval'],
                        expected_root=root_g)
                self.assertEqual(cm.exception.code,
                                 'qualification_kind_invalid')
                lock = evidence.acquire_campaign_lock(root_g, 'exclusive')
                try:
                    with self.assertRaises(evidence.ValidationError) as cm:
                        evidence.publish_qualification_receipt(
                            root_g, bad_kind, valid_receipt, lock=lock)
                    self.assertEqual(cm.exception.code,
                                     'qualification_kind_invalid')
                finally:
                    lock.release()
                with self.assertRaises(evidence.AuthorityCorruption) as cm:
                    evidence.validate_qualification_gate(
                        root_g, bad_kind,
                        **self.gate_args(q_valid['sha256']))
                self.assert_gate_refused(cm, 'qualification_kind_invalid')
                self.assertIsInstance(str(cm.exception), str)
        for bad_outcome in ([], {}, None, True, 1):
            with self.subTest(bad_outcome=bad_outcome):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.build_qualification_receipt_bytes(
                        'host-qualification',
                        approval_bytes=ev_g['approval'],
                        campaign_root=root_g, host_identity='host',
                        perf_identity='perf', perf_version='v',
                        perf_event='cycles', perf_frequency='99',
                        command_argv=['perf', 'record'],
                        outcome=bad_outcome,
                        created_utc='2026-12-21T12:10:00Z')
                self.assertEqual(cm.exception.code,
                                 'qualification_outcome_invalid')
        # No unauthorized qualification files/publications were created.
        self.assertEqual(
            sorted(os.listdir(os.path.join(root_g, 'qualification'))),
            [os.path.basename(q_valid['path'])])

    @unittest.skipIf(sys.get_int_max_str_digits() == 0,
                     'interpreter integer-string conversion limit disabled')
    def test_correction_0003_extreme_integer_diagnostic_safety(self):
        huge_negative = extreme_negative_integer()
        huge_positive = -huge_negative
        extreme_values = [
            ('extreme_pos_int', huge_positive),
            ('extreme_neg_int', huge_negative),
            ('list_extreme_pos_int', [huge_positive]),
            ('list_extreme_neg_int', [huge_negative]),
            ('dict_extreme_pos_int', {'value': huge_positive}),
            ('dict_extreme_neg_int', {'value': huge_negative}),
        ]

        def assert_safe_error(cm, exc_type, code):
            exc = cm.exception
            self.assertIsInstance(exc, exc_type)
            self.assertEqual(exc.code, code)
            rendered = str(exc)
            self.assertIsInstance(rendered, str)
            self.assertIn(code, rendered)

        root, ev = self.new_campaign('correction-0003-diagnostics')
        valid_receipt = self.build_receipt(
            'host-qualification', ev, root)
        q_valid = self.publish_receipt(
            root, 'host-qualification', valid_receipt)
        authority = evidence.load_campaign_authority(root)
        qual_dir = os.path.join(root, 'qualification')
        before_files = sorted(os.listdir(qual_dir))
        before_tree = self.tree_snapshot(root)
        before_assess = self.reconstruct(root)
        self.assertEqual(before_assess['state'], 'ok')
        self.assertEqual(
            before_assess['next_admissible_capture']['seq_id'], '01')
        self.assertEqual(before_assess['contiguous_prefix'], [])
        gate_kwargs = self.gate_args(q_valid['sha256'])

        # Ordinary positive controls and prior malformed-value coverage.
        for kind in ('host-qualification', 'attribution-validation'):
            self.assertEqual(
                evidence._validate_qualification_kind(kind), kind)
        for outcome in ('success', 'failed', 'incomplete'):
            self.assertEqual(
                evidence._validate_qualification_outcome(outcome), outcome)
        for label, value in [
            ('malformed_string', 'not-a-kind'),
            ('empty_list', []),
            ('empty_dict', {}),
            ('none', None),
            ('bool_true', True),
            ('bool_false', False),
            ('small_int', 1),
        ]:
            with self.subTest(case='kind_control_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence._validate_qualification_kind(value)
                self.assertEqual(cm.exception.code,
                                 'qualification_kind_invalid')
                self.assertIsInstance(str(cm.exception), str)
            with self.subTest(case='outcome_control_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence._validate_qualification_outcome(value)
                self.assertEqual(cm.exception.code,
                                 'qualification_outcome_invalid')
                self.assertIsInstance(str(cm.exception), str)

        for label, value in extreme_values:
            with self.subTest(case='kind_helper_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence._validate_qualification_kind(value)
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_kind_invalid')
                self.assertEqual(
                    cm.exception.message,
                    'type=' + type(value).__name__)
            with self.subTest(case='outcome_helper_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence._validate_qualification_outcome(value)
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_outcome_invalid')
                self.assertEqual(
                    cm.exception.message,
                    'type=' + type(value).__name__)
            with self.subTest(case='build_kind_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.build_qualification_receipt_bytes(
                        value, approval_bytes=ev['approval'],
                        campaign_root=root, host_identity='synthetic-host',
                        perf_identity='synthetic-perf',
                        perf_version='synthetic-perf-version-1',
                        perf_event='cycles', perf_frequency='99',
                        command_argv=['perf', 'record'], outcome='success',
                        created_utc='2026-12-21T12:10:00Z')
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_kind_invalid')
            with self.subTest(case='build_outcome_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.build_qualification_receipt_bytes(
                        'host-qualification',
                        approval_bytes=ev['approval'], campaign_root=root,
                        host_identity='synthetic-host',
                        perf_identity='synthetic-perf',
                        perf_version='synthetic-perf-version-1',
                        perf_event='cycles', perf_frequency='99',
                        command_argv=['perf', 'record'], outcome=value,
                        created_utc='2026-12-21T12:10:00Z')
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_outcome_invalid')
            with self.subTest(case='parse_kind_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence.parse_qualification_receipt_bytes(
                        value, valid_receipt,
                        approval_bytes=ev['approval'],
                        expected_root=root)
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_kind_invalid')
            with self.subTest(case='publish_kind_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    self.publish_receipt(root, value, valid_receipt)
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_kind_invalid')
            with self.subTest(case='validate_file_kind_' + label):
                with self.assertRaises(evidence.ValidationError) as cm:
                    evidence._validate_qualification_file(
                        q_valid['path'], value, authority)
                assert_safe_error(
                    cm, evidence.ValidationError,
                    'qualification_kind_invalid')
            with self.subTest(case='gate_kind_' + label):
                with self.assertRaises(evidence.AuthorityCorruption) as cm:
                    evidence.validate_qualification_gate(
                        root, value, **gate_kwargs)
                assert_safe_error(
                    cm, evidence.AuthorityCorruption,
                    'qualification_gate_refused')
                self.assert_gate_refused(
                    cm, 'qualification_kind_invalid')
                self.assertEqual(
                    cm.exception.details.get('kind'),
                    'type=' + type(value).__name__)
                self.assertEqual(
                    cm.exception.details.get('qualification_sha256'),
                    q_valid['sha256'])
                self.assertIsInstance(
                    str(cm.exception.details), str)
            with self.subTest(case='gate_digest_' + label):
                with self.assertRaises(evidence.AuthorityCorruption) as cm:
                    evidence.validate_qualification_gate(
                        root, 'host-qualification',
                        **self.gate_args(value))
                assert_safe_error(
                    cm, evidence.AuthorityCorruption,
                    'qualification_gate_refused')
                self.assert_gate_refused(cm, 'digest_format')
                self.assertEqual(
                    cm.exception.details.get('kind'),
                    'host-qualification')
                self.assertEqual(
                    cm.exception.details.get('qualification_sha256'),
                    'type=' + type(value).__name__)
                self.assertIsInstance(
                    str(cm.exception.details), str)

        # No false success, publication, removal, mutation or progress.
        self.assertEqual(sorted(os.listdir(qual_dir)), before_files)
        self.assertEqual(self.tree_snapshot(root), before_tree)
        self.assertTrue(evidence.validate_qualification_gate(
            root, 'host-qualification', **gate_kwargs)['ok'])
        after_assess = self.reconstruct(root)
        self.assertEqual(after_assess['state'], 'ok')
        self.assertEqual(
            after_assess['next_admissible_capture']['seq_id'], '01')
        self.assertEqual(after_assess['contiguous_prefix'], [])
        admitted = self.admit(root, seq='01', attempt='attempt-1')
        self.assertEqual(admitted['result'], 'ordinary_capture_admitted')
        self.assertTrue(admitted['admitted'])
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-01', 'attempt-1')))


class TestTask4ReplacementLifecycle(GroupBCase):
    def test_terminal_exclusion_and_exact_replacement_admission(self):
        # Terminal exclusion-only.
        root, ev = self.new_campaign('exclusion-only')
        _r, info = self.make_invalid_attempt(ev, '01', root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        self.publish_decision(root, decision)
        assess = self.reconstruct(root)
        self.assertEqual(assess['state'], 'ok')
        self.assertEqual(assess['cells']['01']['state'],
                         'excluded_only_terminal')
        self.assertTrue(assess['exclusion_only_terminal'])
        self.assertIsNone(assess['next_admissible_capture'])
        self.assertIsNone(assess['authorized_replacement_admission'])
        admitted = self.admit(root)
        self.assertEqual(admitted['result'],
                         'refused_exclusion_only_terminal')
        self.assertFalse(admitted['capture_allowed'])
        admitted2 = self.admit(root, seq='01', attempt='attempt-2')
        self.assertFalse(admitted2['admitted'])
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-01', 'attempt-2')))
        # Exact named replacement admission.
        root2, ev2 = self.new_campaign('replacement-admission')
        _r2, info2 = self.make_invalid_attempt(ev2, '01', root=root2)
        auth2 = self.build_auth(
            ev2, '01', 'attempt-1', info2['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root2)
        self.publish_auth(root2, auth2)
        dec2 = self.build_decision(ev2, auth2, root=root2)
        self.publish_decision(root2, dec2)
        assess2 = self.reconstruct(root2)
        self.assertEqual(assess2['state'], 'ok')
        self.assertEqual(assess2['cells']['01']['state'],
                         'pending_replacement')
        self.assertIsNone(assess2['next_admissible_capture'])
        auth_rep = assess2['authorized_replacement_admission']
        self.assertEqual(auth_rep['attempt_id'], 'attempt-2')
        self.assertEqual(auth_rep['decision_sha256'],
                         hashlib.sha256(dec2).hexdigest())
        blocked = self.admit(root2)
        self.assertEqual(blocked['result'],
                         'replacement_pending_ordinary_continuation_blocked')
        wrong = self.admit(root2, seq='01', attempt='attempt-3')
        self.assertEqual(wrong['result'],
                         'refused_replacement_attempt_mismatch')
        wrong2 = self.admit(root2, seq='02', attempt='attempt-1')
        self.assertEqual(wrong2['result'],
                         'refused_replacement_attempt_mismatch')
        no_q = self.admit(root2, seq='01', attempt='attempt-2',
                          quiescence=False)
        self.assertEqual(no_q['result'], 'quiescence_refused')
        exact = self.admit(root2, seq='01', attempt='attempt-2')
        self.assertEqual(exact['result'],
                         'authorized_replacement_admitted')
        self.assertTrue(exact['admitted'])
        self.assertTrue(exact['capture_allowed'])
        self.assertFalse(os.path.exists(
            os.path.join(root2, 'capture-01', 'attempt-2')))

    def test_reservation_consumption_and_replacement_chain(self):
        # Reservation survives identity failure and consumes authorization.
        root, ev = self.new_campaign('reservation-consumption')
        _r, info = self.make_invalid_attempt(ev, '01', root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        self.publish_decision(root, decision)
        dec_sha = hashlib.sha256(decision).hexdigest()
        err = self.reserve_identity_failure(
            ev, '01', 'attempt-2', replacement=dec_sha, root=root)
        self.assertFalse(err.launch_eligible)
        self.assertFalse(err.identity_published)
        self.assertTrue(os.path.isdir(
            os.path.join(root, 'capture-01', 'attempt-2')))
        interrupted = self.reconstruct(root)
        self.assertEqual(interrupted['state'], 'conflict')
        self.assertIn('interrupted_replacement_requires_new_decision',
                      [c['code'] for c in interrupted['conflicts']])
        refused = self.admit(root, seq='01', attempt='attempt-2')
        self.assertEqual(refused['result'], 'refused_conflict')
        # New authorization/decision is required for further replacement.
        lock = evidence.acquire_campaign_lock(root, 'exclusive')
        try:
            inv = evidence.record_partial_inventory(
                root, '01', 'attempt-2', lock=lock,
                observation_utc='2026-12-21T12:03:00Z',
                quiescence_observation=self.quiescence())
        finally:
            lock.release()
        obs = self.raw_obs(inv['sha256'], attempt='attempt-2')
        raw_map = {'capture-01/attempt-2': obs}
        new_auth = self.build_auth(
            ev, '01', 'attempt-2', inv['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-3',
            root=root, ref='replacement-of-interrupted')
        self.publish_auth(root, new_auth, raw_obs=obs)
        new_dec = self.build_decision(
            ev, new_auth, root=root, created='2026-12-21T12:05:00Z')
        self.publish_decision(root, new_dec, raw_obs=obs)
        after_new = self.reconstruct(
            root, raw_result_observations=raw_map)
        self.assertEqual(after_new['state'], 'ok')
        self.assertEqual(after_new['authorized_replacement_admission']
                         ['attempt_id'], 'attempt-3')
        admitted = self.admit(
            root, seq='01', attempt='attempt-3',
            raw_result_observations=raw_map)
        self.assertEqual(admitted['result'],
                         'authorized_replacement_admitted')
        # Consumed attempt ID cannot be reused by a new authorization.
        reuse_auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root,
            ref='reuse')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            self.publish_auth(root, reuse_auth)
        self.assertEqual(cm.exception.code,
                         'replacement_attempt_already_exists')
        # Successful replacement chain: attempt-1 -> attempt-2 -> attempt-3.
        root_c, ev_c = self.new_campaign('replacement-chain')
        _r1, info1 = self.make_invalid_attempt(ev_c, '01', root=root_c)
        auth1 = self.build_auth(
            ev_c, '01', 'attempt-1', info1['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_c,
            ref='chain-1')
        self.publish_auth(root_c, auth1)
        dec1 = self.build_decision(ev_c, auth1, root=root_c)
        self.publish_decision(root_c, dec1)
        sha1 = hashlib.sha256(dec1).hexdigest()
        _r2, info2 = self.make_invalid_attempt(
            ev_c, '01', 'attempt-2', replacement=sha1, root=root_c)
        chain1 = self.reconstruct(root_c)
        self.assertEqual(chain1['state'], 'ok')
        self.assertEqual(chain1['cells']['01']['state'],
                         'complete_invalid')
        self.assertEqual(chain1['contiguous_prefix'], [])
        self.assertEqual(chain1['first_unresolved_cell'], '01')
        auth2 = self.build_auth(
            ev_c, '01', 'attempt-2', info2['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-3', root=root_c,
            ref='chain-2')
        self.publish_auth(root_c, auth2)
        dec2 = self.build_decision(
            ev_c, auth2, root=root_c, created='2026-12-21T12:06:00Z')
        self.publish_decision(root_c, dec2)
        sha2 = hashlib.sha256(dec2).hexdigest()
        _r3, info3 = self.make_attempt(
            ev_c, '01', 'attempt-3', replacement=sha2, root=root_c)
        chain2 = self.reconstruct(root_c)
        self.assertEqual(chain2['state'], 'ok')
        self.assertEqual(chain2['cells']['01']['accepted_attempt'],
                         'attempt-3')
        self.assertEqual(chain2['cells']['01']['chain'],
                         ['attempt-1', 'attempt-2', 'attempt-3'])
        self.assertEqual(chain2['contiguous_prefix'], ['01'])
        # Duplicate valid attempts without decision history conflict.
        root_dup, ev_dup = self.new_campaign('duplicate-valid')
        self.make_attempt(ev_dup, '01', 'attempt-1', root=root_dup)
        self.make_attempt(ev_dup, '01', 'attempt-2', root=root_dup)
        dup = self.reconstruct(root_dup)
        self.assertEqual(dup['state'], 'conflict')
        self.assertIn('duplicate_valid_success',
                      [c['code'] for c in dup['conflicts']])
        self.assertEqual(dup['contiguous_prefix'], [])
        self.assertFalse(self.admit(root_dup)['admitted'])
        # Missing, reused and conflicting decisions refuse.
        root_bad, ev_bad = self.new_campaign('decision-conflicts')
        _rb, infob = self.make_invalid_attempt(ev_bad, '01', root=root_bad)
        auth_b = self.build_auth(
            ev_bad, '01', 'attempt-1', infob['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_bad)
        self.publish_auth(root_bad, auth_b)
        dec_b = self.build_decision(ev_bad, auth_b, root=root_bad)
        self.publish_decision(root_bad, dec_b)
        dec_b2 = self.build_decision(
            ev_bad, auth_b, root=root_bad, created='2026-12-21T12:07:00Z')
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            self.publish_decision(root_bad, dec_b2)
        self.assertEqual(cm.exception.code, 'decision_authorization_reused')
        auth_c = self.build_auth(
            ev_bad, '01', 'attempt-1', infob['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-3',
            root=root_bad, ref='conflicting')
        self.publish_auth(root_bad, auth_c)
        dec_c = self.build_decision(ev_bad, auth_c, root=root_bad)
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            self.publish_decision(root_bad, dec_c)
        self.assertEqual(cm.exception.code, 'conflicting_decisions')
        root_miss, ev_miss = self.new_campaign('missing-decision')
        self.make_attempt(
            ev_miss, '01', 'attempt-1', replacement=H('missing'),
            root=root_miss)
        miss = self.reconstruct(root_miss)
        self.assertEqual(miss['state'], 'conflict')
        self.assertIn('attempt_replacement_decision_missing',
                      [c['code'] for c in miss['conflicts']])

    def test_incomplete_replacement_identity_and_interruption(self):
        root, ev = self.new_campaign('incomplete-replacement')
        _r, info = self.make_invalid_attempt(ev, '01', root=root)
        auth = self.build_auth(
            ev, '01', 'attempt-1', info['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        self.publish_decision(root, decision)
        sha = hashlib.sha256(decision).hexdigest()
        # Replacement attempt has identity but no manifest (interrupted).
        self.make_incomplete_attempt(
            ev, '01', 'attempt-2',
            files={'stdout.log': b'partial\n'}, root=root)
        # Bind replacement decision through identity fields.
        identity_path = os.path.join(root, 'capture-01', 'attempt-2',
                                     'attempt-identity.txt')
        fields = self.identity_fields(
            ev, '01', 'attempt-2', replacement=sha, root=root)
        write_file(identity_path,
                   evidence.build_attempt_identity_bytes(**fields))
        inv = self.record_inventory(root, '01', 'attempt-2')
        obs = self.raw_obs(inv['sha256'], attempt='attempt-2')
        raw_map = {'capture-01/attempt-2': obs}
        assess = self.reconstruct(
            root, raw_result_observations=raw_map)
        self.assertEqual(assess['state'], 'conflict')
        self.assertEqual(assess['cells']['01']['state'],
                         'interrupted_replacement')
        self.assertIn('interrupted_replacement_requires_new_decision',
                      [c['code'] for c in assess['conflicts']])


class TestTask5Reconstruction(GroupBCase):
    def test_empty_prefix_gap_enumeration_and_readonly_determinism(self):
        root, ev = self.new_campaign('empty')
        shared = evidence.acquire_campaign_lock(root, 'shared')
        try:
            before = self.tree_snapshot(root)
            assess = evidence.reconstruct_campaign(root, shared)
            self.assertEqual(assess['state'], 'ok')
            self.assertEqual(assess['contiguous_prefix'], [])
            self.assertEqual(assess['first_unresolved_cell'], '01')
            self.assertEqual(assess['next_admissible_capture'],
                             {'seq_id': '01', 'attempt_id': 'attempt-1',
                              'kind': 'ordinary'})
            self.assertEqual(self.tree_snapshot(root), before)
        finally:
            shared.release()
        no_q = self.admit(root, quiescence=False)
        self.assertFalse(no_q['admitted'])
        self.assertEqual(no_q['result'], 'quiescence_refused')
        admitted = self.admit(root)
        self.assertEqual(admitted['result'], 'ordinary_capture_admitted')
        self.assertTrue(admitted['admitted'])
        self.assertEqual(admitted['seq_id'], '01')
        self.assertEqual(admitted['attempt_id'], 'attempt-1')
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-01')))
        # Read-only determinism independent of listdir order and mtime.
        res1, info1 = self.make_attempt(ev, '01', root=root)
        pred2 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', info1['identity_sha256'],
            info1['manifest_sha256'])
        self.make_attempt(ev, '02', predecessor=pred2, root=root)
        base_result = self.reconstruct(root)
        self.assertEqual(base_result['contiguous_prefix'], ['01', '02'])
        self.assertEqual(base_result['first_unresolved_cell'], '03')
        self.assertEqual(base_result['next_admissible_capture']['seq_id'],
                         '03')
        real_listdir = os.listdir

        def reverse_listdir(path):
            return list(reversed(real_listdir(path)))

        with mock.patch.object(evidence.os, 'listdir',
                               side_effect=reverse_listdir):
            reversed_result = self.reconstruct(root)
        self.assertEqual(base_result, reversed_result)
        for dirpath, _dn, filenames in os.walk(root):
            for name in filenames:
                os.utime(os.path.join(dirpath, name), (1, 1))
        self.assertEqual(self.reconstruct(root), base_result)
        # Mandatory 01/02/03/04 post-gap enumeration and refusal.
        root_g, ev_g = self.new_campaign('post-gap')
        _r1, _i1 = self.make_attempt(ev_g, '01', root=root_g)
        self.make_incomplete_attempt(
            ev_g, '02', 'attempt-1',
            files={'stdout.log': b'gap\n'}, root=root_g)
        inv_g = self.record_inventory(root_g, '02', 'attempt-1')
        obs_g = self.raw_obs(inv_g['sha256'], seq='02', attempt='attempt-1')
        gap_raw = {'capture-02/attempt-1': obs_g}
        _r3, _i3 = self.make_attempt(ev_g, '03', root=root_g)
        _r4, _i4 = self.make_attempt(ev_g, '04', root=root_g)
        gap = self.reconstruct(root_g, raw_result_observations=gap_raw)
        self.assertTrue(all(gap['cells'][k]['attempts']
                            for k in ('01', '02', '03', '04')))
        self.assertEqual(gap['contiguous_prefix'], ['01'])
        self.assertEqual(gap['first_unresolved_cell'], '02')
        self.assertIsNone(gap['next_admissible_capture'])
        self.assertTrue(gap['post_gap_conflict'])
        self.assertEqual(gap['state'], 'conflict')
        refused = self.admit(root_g, raw_result_observations=gap_raw)
        self.assertEqual(refused['result'], 'refused_conflict')
        self.assertEqual(refused['reason'], 'post_gap_conflict')
        self.assertFalse(refused['capture_allowed'])
        refused20 = self.admit(
            root_g, seq='02', attempt='attempt-2',
            raw_result_observations=gap_raw)
        self.assertFalse(refused20['admitted'])

    def test_predecessor_mismatch_and_later_invalidation(self):
        root, ev = self.new_campaign('miss')
        _r1, info1 = self.make_attempt(ev, '01', root=root)
        self.make_attempt(ev, '02', predecessor=H('wrong'), root=root)
        mismatch = self.reconstruct(root)
        self.assertEqual(mismatch['contiguous_prefix'], ['01'])
        self.assertEqual(mismatch['first_unresolved_cell'], '02')
        self.assertEqual(mismatch['predecessor_status'],
                         'predecessor_mismatch')
        self.assertIn('predecessor_mismatch',
                      [c['code'] for c in mismatch['conflicts']])
        # Supported later invalidation of an invalid precursor leaves the
        # immutable successor unchanged and reports predecessor_changed.
        root2, ev2 = self.new_campaign('later-invalidation')
        _r2a, info2a = self.make_invalid_attempt(ev2, '01', root=root2)
        pred2 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', info2a['identity_sha256'],
            info2a['manifest_sha256'])
        _r2b, info2b = self.make_attempt(
            ev2, '02', predecessor=pred2, root=root2)
        pred3 = evidence.compute_predecessor_binding(
            '02', 'attempt-1', info2b['identity_sha256'],
            info2b['manifest_sha256'])
        self.make_attempt(
            ev2, '03', predecessor=pred3, root=root2)
        successor_path = os.path.join(
            root2, 'capture-02', 'attempt-1', 'attempt-identity.txt')
        successor_before = read_file(successor_path)
        auth = self.build_auth(
            ev2, '01', 'attempt-1', info2a['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root2)
        self.publish_auth(root2, auth)
        decision = self.build_decision(ev2, auth, root=root2)
        self.publish_decision(root2, decision)
        sha = hashlib.sha256(decision).hexdigest()
        _r2c, info2c = self.make_attempt(
            ev2, '01', 'attempt-2', replacement=sha, root=root2)
        changed = self.reconstruct(root2)
        self.assertEqual(changed['predecessor_status'],
                         'predecessor_changed')
        self.assertIn('predecessor_changed',
                      [c['code'] for c in changed['conflicts']])
        self.assertTrue(changed['post_gap_conflict'])
        self.assertEqual(changed['contiguous_prefix'], ['01'])
        self.assertEqual(changed['first_unresolved_cell'], '02')
        self.assertIsNone(changed['next_admissible_capture'])
        self.assertEqual(read_file(successor_path), successor_before)
        self.assertIn('02', changed['cells'])

    def test_reconstruction_conflicts_indeterminate_and_unexpected(self):
        # Unexpected root object and unexpected namespace object.
        root, ev = self.new_campaign('unexpected')
        write_file(os.path.join(root, 'unexpected.txt'), b'x')
        a = self.reconstruct(root)
        self.assertEqual(a['state'], 'conflict')
        self.assertIn('unsupported_root_object',
                      [c['code'] for c in a['conflicts']])
        self.assertEqual(read_file(os.path.join(root, 'unexpected.txt')), b'x')
        root2, ev2 = self.new_campaign('unexpected-namespace')
        os.makedirs(os.path.join(root2, 'authorizations'))
        write_file(os.path.join(root2, 'authorizations', 'unexpected.txt'),
                   b'x')
        b = self.reconstruct(root2)
        self.assertEqual(b['state'], 'conflict')
        self.assertIn('authority_namespace_unexpected_file',
                      [c['code'] for c in b['conflicts']])
        # Missing authorization referenced by a decision and conflicting valid
        # decisions both refuse without removing evidence.
        root_ma, ev_ma = self.new_campaign('missing-auth-reference')
        _rma, ima = self.make_invalid_attempt(ev_ma, '01', root=root_ma)
        auth_ma = self.build_auth(
            ev_ma, '01', 'attempt-1', ima['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root_ma)
        self.publish_auth(root_ma, auth_ma)
        dec_ma = self.build_decision(ev_ma, auth_ma, root=root_ma)
        self.publish_decision(root_ma, dec_ma)
        auth_ma_path = os.path.join(
            root_ma, 'authorizations',
            evidence.content_addressed_name('authorization', auth_ma))
        os.unlink(auth_ma_path)
        missing_ref = self.reconstruct(root_ma)
        self.assertEqual(missing_ref['state'], 'conflict')
        self.assertIn('decision_authorization_missing',
                      [c['code'] for c in missing_ref['conflicts']])
        dec_ma_path = os.path.join(
            root_ma, 'decisions',
            evidence.content_addressed_name('decision', dec_ma))
        self.assertEqual(read_file(dec_ma_path), dec_ma)
        root_cd, ev_cd = self.new_campaign('conflicting-valid-decisions')
        _rcd, icd = self.make_invalid_attempt(ev_cd, '01', root=root_cd)
        a1 = self.build_auth(
            ev_cd, '01', 'attempt-1', icd['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_cd)
        self.publish_auth(root_cd, a1)
        d1 = self.build_decision(ev_cd, a1, root=root_cd)
        self.publish_decision(root_cd, d1)
        a2 = self.build_auth(
            ev_cd, '01', 'attempt-1', icd['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-3',
            root=root_cd, ref='second')
        self.publish_auth(root_cd, a2)
        d2 = self.build_decision(ev_cd, a2, root=root_cd)
        write_file(os.path.join(
            root_cd, 'decisions',
            evidence.content_addressed_name('decision', d2)), d2)
        both = self.reconstruct(root_cd)
        self.assertEqual(both['state'], 'conflict')
        self.assertIn('conflicting_decisions',
                      [c['code'] for c in both['conflicts']])
        # Symlink capture / unsupported attempt object.
        root3, ev3 = self.new_campaign('symlink')
        self.make_attempt(ev3, '01', root=root3)
        outside = os.path.join(self.base.test_dir, 'outside-attempt')
        os.makedirs(outside)
        os.symlink(outside, os.path.join(root3, 'capture-02'))
        c = self.reconstruct(root3)
        self.assertEqual(c['state'], 'conflict')
        self.assertIn('capture_namespace_unsupported',
                      [x['code'] for x in c['conflicts']])
        self.assertTrue(os.path.islink(os.path.join(root3, 'capture-02')))
        # Indeterminate filesystem observation.
        root4, ev4 = self.new_campaign('indeterminate')
        self.make_attempt(ev4, '01', root=root4)
        real_listdir = os.listdir

        def fail_capture(path):
            if os.path.basename(path).startswith('capture-'):
                raise PermissionError('denied')
            return real_listdir(path)

        with mock.patch.object(evidence.os, 'listdir',
                               side_effect=fail_capture):
            d = self.reconstruct(root4)
            admitted = self.admit(root4)
        self.assertEqual(d['state'], 'indeterminate')
        self.assertTrue(any(x['kind'] == 'indeterminate'
                            for x in d['conflicts']))
        self.assertFalse(admitted['admitted'])
        # Unreadable authority record is indeterminate, never absent.
        root5, ev5 = self.new_campaign('unreadable-authority')
        res5, info5 = self.make_invalid_attempt(ev5, '01', root=root5)
        auth5 = self.build_auth(
            ev5, '01', 'attempt-1', info5['manifest_sha256'], 'exclude_only',
            'measurement_invalid', root=root5)
        self.publish_auth(root5, auth5)
        auth_path = os.path.join(
            root5, 'authorizations',
            evidence.content_addressed_name('authorization', auth5))
        real_read = evidence._read_regular_bytes

        def fail_auth(path, **kw):
            if os.path.abspath(path) == os.path.abspath(auth_path):
                raise evidence.IndeterminateError(
                    'authority_record_unreadable', 'injected')
            return real_read(path, **kw)

        with mock.patch.object(evidence, '_read_regular_bytes',
                               side_effect=fail_auth):
            e = self.reconstruct(root5)
        self.assertEqual(e['state'], 'indeterminate')
        self.assertTrue(os.path.exists(auth_path))
        self.assertEqual(read_file(auth_path), auth5)


    def test_f2_shared_reliance_nonempty_prefix_replacement_durability(self):
        root, ev = self.new_campaign('replacement-prefix-durability')
        _r1, info1 = self.make_attempt(ev, '01', root=root)
        pred2 = evidence.compute_predecessor_binding(
            '01', 'attempt-1', info1['identity_sha256'],
            info1['manifest_sha256'])
        _r2, info2 = self.make_invalid_attempt(
            ev, '02', predecessor=pred2, root=root)
        auth = self.build_auth(
            ev, '02', 'attempt-1', info2['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root)
        self.publish_auth(root, auth)
        decision = self.build_decision(ev, auth, root=root)
        self.publish_decision(root, decision)
        assessment = self.reconstruct(root)
        self.assertEqual(assessment['state'], 'ok')
        self.assertEqual(assessment['contiguous_prefix'], ['01'])
        self.assertEqual(assessment['first_unresolved_cell'], '02')
        self.assertEqual(
            assessment['authorized_replacement_admission']['attempt_id'],
            'attempt-2')
        # Healthy path: shared reliance covers accepted prefix attempt and
        # pending decision/authorization plus pending prior attempt.
        attempted = []
        authority_rels = []
        real_attempt = evidence.reestablish_attempt_durability
        real_authority = evidence.reestablish_authority_durability

        def spy_attempt(attempt_dir, *a, **kw):
            attempted.append(os.path.relpath(attempt_dir, root))
            return real_attempt(attempt_dir, *a, **kw)

        def spy_authority(root_arg, rels, **kw):
            authority_rels.extend(rels)
            return real_authority(root_arg, rels, **kw)

        with mock.patch.object(evidence, 'reestablish_attempt_durability',
                               side_effect=spy_attempt), \
                mock.patch.object(evidence, 'reestablish_authority_durability',
                                  side_effect=spy_authority):
            admitted = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(admitted['result'],
                         'authorized_replacement_admitted')
        self.assertTrue(admitted['admitted'])
        self.assertEqual(attempted, [
            'capture-01/attempt-1', 'capture-02/attempt-1'])
        self.assertIn('decisions/decision-' +
                      hashlib.sha256(decision).hexdigest() + '.txt',
                      authority_rels)
        self.assertIn('authorizations/authorization-' +
                      hashlib.sha256(auth).hexdigest() + '.txt',
                      authority_rels)
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-02', 'attempt-2')))
        # Earlier accepted-prefix manifest readback failure blocks admission.
        prefix_manifest = os.path.join(
            root, 'capture-01', 'attempt-1', 'attempt.manifest')
        real_read_published = evidence._read_published_bytes

        def fail_manifest_readback(path, *a, **kw):
            if os.path.abspath(path) == os.path.abspath(prefix_manifest):
                raise OSError('prefix manifest readback failure')
            return real_read_published(path, *a, **kw)

        with mock.patch.object(evidence, '_read_published_bytes',
                               side_effect=fail_manifest_readback):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['exit_class'], 4)
        self.assertFalse(failed['admitted'])
        self.assertEqual(failed['cause_code'], 'durability_readback_failed')
        # Earlier accepted-prefix artifact readback failure blocks admission.
        prefix_artifact = os.path.join(
            root, 'capture-01', 'attempt-1', 'validation.txt')

        def fail_artifact_readback(path, *a, **kw):
            if os.path.abspath(path) == os.path.abspath(prefix_artifact):
                raise OSError('prefix artifact readback failure')
            return real_read_published(path, *a, **kw)

        with mock.patch.object(evidence, '_read_published_bytes',
                               side_effect=fail_artifact_readback):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['cause_code'], 'durability_readback_failed')
        # Earlier accepted-prefix directory sync failure blocks admission.
        capture01_dir = os.path.join(root, 'capture-01')
        real_fsync_dir = evidence._fsync_dir

        def fail_prefix_dir(path):
            if os.path.abspath(path) == os.path.abspath(capture01_dir):
                raise OSError('prefix directory sync failure')
            return real_fsync_dir(path)

        with mock.patch.object(evidence, '_fsync_dir',
                               side_effect=fail_prefix_dir):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertIn(failed['cause_code'],
                      ('authority_directory_sync_failed',
                       'attempt_directory_sync_failed'))
        # File fsync failure.
        with mock.patch.object(evidence, '_fsync_fd',
                               side_effect=OSError('fsync eio')):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['cause_code'], 'durability_fsync_failed')
        # Close failure on O_RDWR durability descriptor.
        real_open = os.open
        real_close = os.close
        rdwr = set()

        def tracking_open(path, flags, *a, **kw):
            fd = real_open(path, flags, *a, **kw)
            if flags & os.O_RDWR and \
                    os.path.basename(os.fspath(path)) != 'writer.lock':
                rdwr.add(fd)
            return fd

        def fail_close(fd):
            real_close(fd)
            if fd in rdwr:
                rdwr.discard(fd)
                raise OSError('close eio')

        with mock.patch.object(evidence.os, 'open',
                               side_effect=tracking_open), \
                mock.patch.object(evidence, '_close_fd',
                                  side_effect=fail_close):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['cause_code'], 'durability_close_failed')
        # Authority reliance boundary failure.
        with mock.patch.object(
                evidence, 'reestablish_authority_durability',
                side_effect=evidence.PublicationError(
                    'injected_authority_failure')):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['cause_code'], 'injected_authority_failure')
        # Attempt reliance boundary failure for earlier prefix attempt.
        def fail_prefix_attempt(attempt_dir, *a, **kw):
            if os.path.abspath(attempt_dir) == os.path.abspath(
                    os.path.join(root, 'capture-01', 'attempt-1')):
                raise evidence.PublicationError(
                    'injected_prefix_attempt_failure')
            return real_attempt(attempt_dir, *a, **kw)

        with mock.patch.object(evidence, 'reestablish_attempt_durability',
                               side_effect=fail_prefix_attempt):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['cause_code'],
                         'injected_prefix_attempt_failure')
        # Independent post-durability reconstruction revalidation failure.
        real_reconstruct = evidence._reconstruct_campaign_locked
        calls = {'n': 0}

        def fail_second_reconstruct(r, lock, **kw):
            calls['n'] += 1
            if calls['n'] == 2:
                raise evidence.PublicationError(
                    'replacement_revalidation_failed')
            return real_reconstruct(r, lock, **kw)

        with mock.patch.object(evidence, '_reconstruct_campaign_locked',
                               side_effect=fail_second_reconstruct):
            failed = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(failed['result'], 'durability_unconfirmed')
        self.assertEqual(failed['cause_code'],
                         'replacement_revalidation_failed')
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-02', 'attempt-2')))
        # Healthy admission still succeeds after all injected failures.
        healthy = self.admit(root, seq='02', attempt='attempt-2')
        self.assertEqual(healthy['result'],
                         'authorized_replacement_admitted')
        # Shared reliance also includes previously relied prefix decisions,
        # authorizations, inventories and chain evidence.
        root_p, ev_p = self.new_campaign('replacement-prefix-chain')
        self.make_incomplete_attempt(
            ev_p, '01', 'attempt-1',
            files={'stdout.log': b'prefix partial\n'}, root=root_p)
        inv_p = self.record_inventory(root_p, '01', 'attempt-1')
        obs_p = self.raw_obs(inv_p['sha256'])
        raw_p = {'capture-01/attempt-1': obs_p}
        auth_p1 = self.build_auth(
            ev_p, '01', 'attempt-1', inv_p['sha256'], 'replace',
            'attempt_incomplete', replacement='attempt-2', root=root_p,
            ref='prefix-chain-1')
        self.publish_auth(root_p, auth_p1, raw_obs=obs_p)
        dec_p1 = self.build_decision(ev_p, auth_p1, root=root_p)
        self.publish_decision(root_p, dec_p1, raw_obs=obs_p)
        _rp2, info_p2 = self.make_attempt(
            ev_p, '01', 'attempt-2',
            replacement=hashlib.sha256(dec_p1).hexdigest(), root=root_p)
        pred_p2 = evidence.compute_predecessor_binding(
            '01', 'attempt-2', info_p2['identity_sha256'],
            info_p2['manifest_sha256'])
        _rp3, info_p3 = self.make_invalid_attempt(
            ev_p, '02', predecessor=pred_p2, root=root_p)
        auth_p2 = self.build_auth(
            ev_p, '02', 'attempt-1', info_p3['manifest_sha256'], 'replace',
            'measurement_invalid', replacement='attempt-2', root=root_p,
            ref='prefix-chain-2')
        self.publish_auth(root_p, auth_p2)
        dec_p2 = self.build_decision(ev_p, auth_p2, root=root_p)
        self.publish_decision(root_p, dec_p2)
        chain_assess = self.reconstruct(
            root_p, raw_result_observations=raw_p)
        self.assertEqual(chain_assess['contiguous_prefix'], ['01'])
        self.assertEqual(chain_assess['first_unresolved_cell'], '02')
        self.assertEqual(
            chain_assess['authorized_replacement_admission']['attempt_id'],
            'attempt-2')
        instrumented_rels = []
        instrumented_attempts = []

        def record_authority(root_arg, rels, **kw):
            instrumented_rels.extend(rels)
            return real_authority(root_arg, rels, **kw)

        def record_attempt(attempt_dir, *a, **kw):
            instrumented_attempts.append(os.path.relpath(attempt_dir, root_p))
            return real_attempt(attempt_dir, *a, **kw)

        with mock.patch.object(evidence, 'reestablish_authority_durability',
                               side_effect=record_authority), \
                mock.patch.object(evidence, 'reestablish_attempt_durability',
                                  side_effect=record_attempt):
            chain_ok = self.admit(
                root_p, seq='02', attempt='attempt-2',
                raw_result_observations=raw_p)
        self.assertEqual(chain_ok['result'],
                         'authorized_replacement_admitted')
        expected_shas = {
            'decisions/decision-' + hashlib.sha256(dec_p1).hexdigest() + '.txt',
            'decisions/decision-' + hashlib.sha256(dec_p2).hexdigest() + '.txt',
            'authorizations/authorization-' +
            hashlib.sha256(auth_p1).hexdigest() + '.txt',
            'authorizations/authorization-' +
            hashlib.sha256(auth_p2).hexdigest() + '.txt',
            'inventories/partial-inventory-' + inv_p['sha256'] + '.txt',
        }
        self.assertTrue(expected_shas.issubset(set(instrumented_rels)))
        self.assertIn('capture-01/attempt-2', instrumented_attempts)
        self.assertIn('capture-02/attempt-1', instrumented_attempts)
        # Failure on a previously relied prefix decision/inventory blocks.
        prefix_inventory_path = inv_p['path']
        real_read_published = evidence._read_published_bytes

        def fail_prefix_inventory(path, *a, **kw):
            if os.path.abspath(path) == os.path.abspath(prefix_inventory_path):
                raise OSError('prefix inventory readback failure')
            return real_read_published(path, *a, **kw)

        with mock.patch.object(evidence, '_read_published_bytes',
                               side_effect=fail_prefix_inventory):
            failed_p = self.admit(
                root_p, seq='02', attempt='attempt-2',
                raw_result_observations=raw_p)
        self.assertEqual(failed_p['result'], 'durability_unconfirmed')
        self.assertEqual(failed_p['cause_code'], 'durability_readback_failed')


class TestTask5TerminalPrefix42(GroupBCase):
    def build_prefix42(self, root, ev):
        info = {}
        for seq_num in range(1, 43):
            seq = f'{seq_num:02d}'
            if seq_num == 1:
                predecessor = 'none'
            else:
                prev = info[f'{seq_num - 1:02d}']
                predecessor = evidence.compute_predecessor_binding(
                    prev['seq_id'], prev['attempt_id'],
                    prev['identity_sha256'], prev['manifest_sha256'])
            _res, rec = self.make_attempt(
                ev, seq, predecessor=predecessor, root=root)
            info[seq] = rec
        return info

    def test_terminal_prefix_durability_qualification_and_cell43(self):
        root, ev = self.new_campaign('terminal')
        self.build_prefix42(root, ev)
        shared = evidence.acquire_campaign_lock(root, 'shared')
        try:
            before = self.tree_snapshot(root)
            assess = evidence.reconstruct_campaign(root, shared)
            self.assertEqual(assess['state'], 'ok')
            self.assertEqual(assess['terminal']['status'],
                             'approved_prefix_complete_structural')
            self.assertTrue(assess['terminal']['readonly_structural_only'])
            self.assertFalse(assess['terminal']['durability_acknowledged'])
            self.assertIsNone(assess['first_unresolved_cell'])
            self.assertIsNone(assess['next_admissible_capture'])
            self.assertEqual(len(assess['contiguous_prefix']), 42)
            self.assertEqual(self.tree_snapshot(root), before)
        finally:
            shared.release()
        # Exclusive durability re-establishment success -> class 3.
        ok = self.admit(root, seq='43', attempt='attempt-1')
        self.assertEqual(ok['result'], 'approved_prefix_complete')
        self.assertEqual(ok['exit_class'], 3)
        self.assertTrue(ok['durability_established'])
        self.assertFalse(ok['capture_allowed'])
        self.assertFalse(ok['cell_43_capture_allowed'])
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-43')))
        # Durability failure boundaries -> class 4, evidence preserved.
        real_fsync = evidence._fsync_dir
        real_read_reg = evidence._read_regular_bytes
        real_open = os.open
        real_close = os.close
        cases = []
        def fail_fsync_fd(fd):
            raise OSError('durability fsync eio')
        cases.append(('file_fsync', mock.patch.object(
            evidence, '_fsync_fd', side_effect=fail_fsync_fd),
            'durability_fsync_failed'))
        candidate_dir = os.path.join(root, 'candidate')
        def fail_candidate_dir(path):
            if os.path.abspath(path) == os.path.abspath(candidate_dir):
                raise OSError('candidate dir sync eio')
            return real_fsync(path)
        cases.append(('directory_sync', mock.patch.object(
            evidence, '_fsync_dir', side_effect=fail_candidate_dir),
            'authority_directory_sync_failed'))
        rdwr_fds = set()
        def tracking_open(path, flags, *a, **kw):
            fd = real_open(path, flags, *a, **kw)
            if flags & os.O_RDWR and \
                    os.path.basename(os.fspath(path)) != 'writer.lock':
                rdwr_fds.add(fd)
            return fd
        def fail_close(fd):
            real_close(fd)
            if fd in rdwr_fds:
                rdwr_fds.discard(fd)
                raise OSError('durability close eio')
        # Close failure needs both patches active; handled separately below.
        def fail_readback(path):
            raise OSError('readback eio')
        cases.append(('readback', mock.patch.object(
            evidence, '_read_published_bytes', side_effect=fail_readback),
            'durability_readback_failed'))
        before_bytes = read_file(os.path.join(root, 'preregistration.txt'))
        with self.subTest(durability_failure='close'):
            with mock.patch.object(evidence.os, 'open',
                                   side_effect=tracking_open), \
                    mock.patch.object(evidence, '_close_fd',
                                      side_effect=fail_close):
                failed = self.admit(root)
            self.assertEqual(failed['result'],
                             'prefix_durability_unconfirmed')
            self.assertEqual(failed['exit_class'], 4)
            self.assertFalse(failed['durability_established'])
            self.assertEqual(failed['cause_code'], 'durability_close_failed')
            self.assertFalse(failed['capture_allowed'])
        armed = {'on': False}
        def arm_on_dir_sync(path):
            result = real_fsync(path)
            armed['on'] = True
            return result
        def fail_revalidation(path, **kw):
            if armed['on']:
                raise evidence.IndeterminateError(
                    'revalidation_failed', 'injected')
            return real_read_reg(path, **kw)
        with self.subTest(durability_failure='revalidation'):
            with mock.patch.object(evidence, '_fsync_dir',
                                   side_effect=arm_on_dir_sync), \
                    mock.patch.object(evidence, '_read_regular_bytes',
                                      side_effect=fail_revalidation):
                failed = self.admit(root)
            self.assertEqual(failed['result'],
                             'prefix_durability_unconfirmed')
            self.assertEqual(failed['exit_class'], 4)
            self.assertFalse(failed['durability_established'])
            self.assertEqual(failed['cause_code'],
                             'authority_revalidation_failed')
            self.assertFalse(failed['capture_allowed'])
        for name, patcher, code in cases:
            with self.subTest(durability_failure=name):
                with patcher:
                    failed = self.admit(root)
                self.assertEqual(failed['result'],
                                 'prefix_durability_unconfirmed')
                self.assertEqual(failed['exit_class'], 4)
                self.assertFalse(failed['durability_established'])
                self.assertEqual(failed['cause_code'], code)
                self.assertFalse(failed['capture_allowed'])
                self.assertEqual(
                    read_file(os.path.join(root,
                                           'preregistration.txt')),
                    before_bytes)
        ok_again = self.admit(root)
        self.assertEqual(ok_again['result'], 'approved_prefix_complete')
        # Qualification corruption is gate-local and never prefix-42 blocker.
        receipt = self.build_receipt(
            'host-qualification', ev, root, outcome='success')
        qrec = self.publish_receipt(
            root, 'host-qualification', receipt)
        gate = evidence.validate_qualification_gate(
            root, 'host-qualification',
            **self.gate_args(qrec['sha256']))
        self.assertTrue(gate['ok'])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                **self.gate_args(qrec['sha256'], host='other-host'))
        self.assertEqual(cm.exception.code, 'qualification_gate_refused')
        write_file(qrec['path'], receipt[:-5])
        with self.assertRaises(evidence.AuthorityCorruption) as cm:
            evidence.validate_qualification_gate(
                root, 'host-qualification',
                **self.gate_args(qrec['sha256']))
        self.assertEqual(cm.exception.code, 'qualification_gate_refused')
        self.assertEqual(read_file(qrec['path']), receipt[:-5])
        still_terminal = self.reconstruct(root)
        self.assertEqual(still_terminal['terminal']['status'],
                         'approved_prefix_complete_structural')
        still_ok = self.admit(root)
        self.assertEqual(still_ok['result'], 'approved_prefix_complete')
        # Existing unauthorized cell-43 evidence is refused.
        self.make_attempt(ev, '43', root=root)
        unauthorized = self.reconstruct(root)
        self.assertEqual(unauthorized['state'], 'conflict')
        self.assertIsNone(unauthorized['terminal'])
        self.assertIn('unauthorized_evidence_beyond_approved_prefix',
                      [c['code'] for c in unauthorized['conflicts']])
        refused = self.admit(root, seq='43', attempt='attempt-1')
        self.assertEqual(refused['result'], 'refused_conflict')
        self.assertFalse(refused['admitted'])
        self.assertFalse(os.path.exists(
            os.path.join(root, 'capture-43', 'attempt-2')))


class TestFixtureLifecycle(unittest.TestCase):
    def test_base_cleanup_runs_for_success_failure_and_retains_when_requested(self):
        if SYNTHETIC_BASE is None:
            self.skipTest('requires correction synthetic root for bounded cleanup verification')
        created = {}

        class SuccessProbe(unittest.TestCase):
            def runTest(probe):
                b = Base(probe, retain=False, temp_root=SYNTHETIC_BASE)
                b.setUp()
                created['success'] = b.test_dir
                self.assertTrue(os.path.isdir(b.test_dir))
                self.assertEqual(
                    os.path.commonpath([b.test_dir, SYNTHETIC_BASE]),
                    os.path.abspath(SYNTHETIC_BASE))
                b.tearDown()

        class FailureProbe(unittest.TestCase):
            def runTest(probe):
                b = Base(probe, retain=False, temp_root=SYNTHETIC_BASE)
                b.setUp()
                created['failure'] = b.test_dir
                self.assertTrue(os.path.isdir(b.test_dir))
                b.tearDown()
                raise RuntimeError('intentional fixture cleanup probe failure')

        class RetainedProbe(unittest.TestCase):
            def runTest(probe):
                b = Base(probe, temp_root=SYNTHETIC_BASE)
                b.setUp()
                created['retained'] = b.test_dir
                b.tearDown()

        result = unittest.TestResult()
        SuccessProbe('runTest').run(result)
        self.assertTrue(result.wasSuccessful(), result.errors)
        self.assertFalse(os.path.exists(created['success']))
        result = unittest.TestResult()
        FailureProbe('runTest').run(result)
        self.assertFalse(result.wasSuccessful())
        self.assertEqual(len(result.errors), 1)
        self.assertFalse(os.path.exists(created['failure']))
        result = unittest.TestResult()
        RetainedProbe('runTest').run(result)
        self.assertTrue(result.wasSuccessful(), result.errors)
        self.assertTrue(os.path.isdir(created['retained']))
        self.assertEqual(
            os.path.commonpath([created['retained'], SYNTHETIC_BASE]),
            os.path.abspath(SYNTHETIC_BASE))
        shutil.rmtree(created['retained'])
