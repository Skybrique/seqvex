#!/usr/bin/env python3
"""Focused regression tests for the extracted profile parser."""
import ast
import base64
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

PARSER = pathlib.Path(__file__).resolve().parents[1] / "profile_parser.py"


def make_markers(fits=1, pid=100, tid=100, profile='A', phases=(10, 20, 30),
                 begin=40, end=None, proc_start=5, bad_clock=False,
                 missing_end_idx=None, extra_begin=False, order_swap=False,
                 inverted=False, overlap=False, pid_mismatch=False,
                 phase_order_bad=False, windows=None):
    intervals = [(1_000_000 + i * 1_000_000, 1_000_000 + i * 1_000_000 + 500_000)
                 for i in range(fits)]
    if inverted:
        b, _ = intervals[0]
        intervals[0] = (b, b)
    if overlap and fits > 1:
        intervals[1] = (intervals[0][1] - 100, intervals[1][1])
    if end is None:
        end = intervals[-1][1] + 1000
    s, g, w = phases
    if phase_order_bad:
        w = s - 5
    lines = [
        f"gb_profile_phase name=setup_done rows=1536 profile={profile} mono_ns={s}",
        f"gb_profile_phase name=guards_done rows=1536 profile={profile} mono_ns={g}",
        f"gb_profile_phase name=warmups_done rows=1536 profile={profile} mono_ns={w}",
    ]
    for entry in (windows or []):
        name, b, e = entry[0], entry[1], entry[2]
        fit_tok = f" fit={entry[3]}" if len(entry) > 3 and entry[3] is not None else ""
        lines.append(
            f"gb_profile_window name={name} rows=1536 profile={profile} "
            f"begin_mono_ns={b} end_mono_ns={e}{fit_tok}"
        )
    lines.append(
        f"gb_profile_begin rows=1536 profile={profile} fits={fits} clock_ns=1 pid={pid} tid={tid} "
        f"process_start_mono_ns={proc_start} mono_ns={begin}"
    )
    idxs = list(range(fits))
    if order_swap and fits > 1:
        idxs = [1, 0] + list(range(2, fits))
    for i in idxs:
        tb, te = intervals[i]
        tb_s = 'bad' if (bad_clock and i == 0) else str(tb)
        fpid = pid + 1 if (pid_mismatch and i == 0) else pid
        lines.append(f"gb_profile_fit_begin rows=1536 profile={profile} fit={i} pid={fpid} tid={tid} clock_ns=2")
        if missing_end_idx == i:
            continue
        lines.append(
            f"gb_profile_fit_end rows=1536 profile={profile} fit={i} pid={fpid} tid={tid} clock_ns=3 "
            f"mono_begin_ns={tb_s} mono_end_ns={te}"
        )
    if extra_begin:
        lines.append(f"gb_profile_fit_begin rows=1536 profile={profile} fit={fits} pid={pid} tid={tid} clock_ns=4")
    lines.append(
        f"gb_profile_end rows=1536 profile={profile} fits={fits} clock_ns=9 pid={pid} tid={tid} mono_ns={end}"
    )
    return '\n'.join(lines) + '\n', intervals


def smp(ts, pid=100, tid=100, sym='x', srcline='', stack='build_tree|fit_impl|fit_f64|fit_a',
        period=None, event='cpu-clock'):
    parts = [f"sample time_ns={ts} pid={pid} tid={tid} cpu=0 event={event} ip=0x1 sym={sym} dso=exe srcline={srcline}"]
    if period is not None:
        parts.append(f"period={period}")
    if stack is not None:
        parts.append(f"stack={stack}")
    return ' '.join(parts)


def smp_frames(ts, frames, period=None, event='cpu-clock'):
    b64 = base64.b64encode(json.dumps(frames, separators=(',', ':')).encode()).decode()
    leaf = frames[0]
    parts = [f"sample time_ns={ts} pid=100 tid=100 cpu=0 event={event} ip={leaf.get('ip','')} "
             f"sym={leaf.get('sym','')} dso={leaf.get('dso','exe')} srcline={leaf.get('srcline','')} "
             f"frames_b64={b64}"]
    if period is not None:
        parts.append(f"period={period}")
    return ' '.join(parts)


def meta(bid='deadbeef', clockid='CLOCK_MONOTONIC', lost=0, freq=1_000_000,
         event='cpu-clock', extra=None, requested_event=None, recorded_event=None,
         requested_freq=None, recorded_freq=None):
    req_ev = event if requested_event is None else requested_event
    rec_ev = event if recorded_event is None else recorded_event
    req_freq = freq if requested_freq is None else requested_freq
    rec_freq = freq if recorded_freq is None else recorded_freq
    d = {
        'clockid': clockid, 'build_id': bid, 'lost_events': str(lost),
        'requested_event': req_ev, 'recorded_event': rec_ev,
        'requested_freq_hz': str(req_freq), 'recorded_freq_hz': str(rec_freq),
    }
    if extra:
        d.update({k: str(v) for k, v in extra.items()})
    return '\n'.join(f"{k}={v}" for k, v in d.items()) + '\n'


def drop_meta_line(text, key):
    return '\n'.join(line for line in text.splitlines() if not line.startswith(key + '=')) + '\n'


def parse_report(stdout):
    rep = {}
    for line in stdout.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            rep[k] = v
    return rep


class ProfileParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = pathlib.Path(tempfile.mkdtemp(prefix='profile-parser-tests-'))
        cls._build_shared_fixtures()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def run_parser(self, args, cwd=None):
        return subprocess.run(
            [sys.executable, '-B', str(PARSER), *args],
            capture_output=True, text=True, cwd=cwd)

    def write_case(self, name, markers, samples, meta_text):
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'markers.txt').write_text(markers)
        (d / 'samples.txt').write_text(samples)
        (d / 'meta.txt').write_text(meta_text)
        return d

    def run_report(self, name, markers, samples, meta_text, mode='report', bid='deadbeef'):
        d = self.write_case(name, markers, samples, meta_text)
        p = self.run_parser(
            [mode, str(d / 'markers.txt'), str(d / 'samples.txt'),
             str(d / 'meta.txt'), bid])
        return p.returncode, parse_report(p.stdout), p.stdout, p.stderr

    def run_markers(self, name, markers):
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'markers.txt').write_text(markers)
        p = self.run_parser(['markers', str(d / 'markers.txt')])
        return p.returncode, p.stdout

    def run_loss(self, name, text):
        p = self.root / 'loss-fixtures' / (name + '.txt')
        p.write_text(text)
        r = self.run_parser(['loss-evidence', str(p)])
        return r.returncode, parse_report(r.stdout), r.stdout

    @classmethod
    def _build_shared_fixtures(cls):
        raw_dir = cls.root / 'raw-good'
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_header = (
            "# ========\n"
            "# header version : 1\n"
            "# event : name = cpu-clock, , id = { 1 }, type = 1, { sample_period, sample_freq } = 1000000, sample_type = IP|TID|TIME|PERIOD, sample_id_all = 1, exclude_kernel = 1, exclude_hv = 1, clockid = 1\n"
            "# build-id: abcdef0123456789abcdef0123456789abcdef01\n"
            "# clockid: monotonic (1)\n"
            "# period-unit: ns\n"
            "# max-sample-rate-hz: 1000000\n"
            "# ========\n"
        )
        raw_loss = (
            "Aggregated stats:\n"
            "raw_lost_records=0\n"
            "complete_raw_decode=true\n"
        )
        raw_script = (
            "0.001200000: 100 100 gradient_boosting 000 cpu-clock 0x1001 split_gain "
            "/path/seqvex src/models/trees/gradient_boosting/scoring.rs:240 1000\n"
            "        0x1002 split_gain /path/seqvex src/models/trees/gradient_boosting/scoring.rs:240 [inline]\n"
            "        0x1003 build_tree /path/seqvex src/models/trees/gradient_boosting/build.rs:410\n"
            "        0x1004 fit_impl /path/seqvex src/models/trees/gradient_boosting/fit.rs:445\n"
            "        0x1005 fit_f64 /path/seqvex src/models/trees/gradient_boosting/fit.rs:400\n"
            "0.001300000: 100 100 gradient_boosting 000 cpu-clock 0x2001 [unknown] [unknown] ? 1000\n"
            "        0x2002 split_gain /path/seqvex src/models/trees/gradient_boosting/scoring.rs:240 [inline]\n"
            "        0x2003 build_tree /path/seqvex src/models/trees/gradient_boosting/build.rs:410\n"
            "        0x2004 fit_f64 /path/seqvex src/models/trees/gradient_boosting/fit.rs:400\n"
            "0.001400000: 100 100 gradient_boosting 000 cpu-clock 0x3001 stable_partition "
            "/path/seqvex src/models/trees/gradient_boosting/build.rs:460 1000\n"
            "        0x3002 fit_f64 /path/seqvex src/models/trees/gradient_boosting/fit.rs:400\n"
        )
        (raw_dir / 'header.txt').write_text(raw_header)
        (raw_dir / 'script.txt').write_text(raw_script)
        (raw_dir / 'raw-loss.txt').write_text(raw_loss)

        bin_dir = cls.root / 'binary-fixtures'
        bin_dir.mkdir(parents=True, exist_ok=True)

        def write_binary(name, records, feature_bytes=0, declared_data_size=None,
                         feature_offset_override=None, extra_trailing=b''):
            data = b''.join(struct.pack('<II', t, s) + (b'\0' * (s - 8))
                            for _, s, t in records)
            data_offset = 40
            data_size = len(data) if declared_data_size is None else declared_data_size
            feature_offset = (data_offset + len(data) if feature_offset_override is None
                              else feature_offset_override)
            header = b'GBPERFD1' + struct.pack('<QQQQ', data_offset, data_size,
                                                feature_offset, feature_bytes)
            blob = (header + (b'\0' * (data_offset - len(header))) + data
                    + (b'\0' * feature_bytes) + extra_trailing)
            (bin_dir / (name + '.bin')).write_bytes(blob)
            return data_offset, data

        recs = []
        off = 40
        for i in range(8337):
            sz = 8 + (8 if i % 5 == 0 else 0)
            recs.append((off, sz, (i % 9) + 1))
            off += sz
        write_binary('clean-8337', recs, feature_bytes=10488)
        lines = []
        for i in range(len(recs)):
            if i < 400 and i % 2 == 0:
                o, s, t = recs[i + 1]
                lines.append(f"record offset=0x{o:x} size={s} type={t}")
                o, s, t = recs[i]
                lines.append(f"record offset=0x{o:x} size={s} type={t}")
            elif i >= 400:
                o, s, t = recs[i]
                lines.append(f"record offset=0x{o:x} size={s} type={t}")
        (bin_dir / 'clean-8337.decoder').write_text('\n'.join(lines) + '\n')
        lines_bad = [ln for ln in lines if 'offset=0x28 ' not in ln]
        (bin_dir / 'missing.decoder').write_text('\n'.join(lines_bad) + '\n')
        overrun_data = struct.pack('<II', 1, 24) + b'\0' * 8
        overrun_blob = b'GBPERFD1' + struct.pack('<QQQQ', 40, 16, 56, 0) + overrun_data
        (bin_dir / 'overrun.bin').write_bytes(overrun_blob)
        residual_data = struct.pack('<II', 1, 8) + b'\0' * 4
        residual_blob = b'GBPERFD1' + struct.pack('<QQQQ', 40, 12, 52, 0) + residual_data
        (bin_dir / 'residual.bin').write_bytes(residual_blob)
        write_binary('trailing', [(40, 8, 1)], feature_bytes=8, extra_trailing=b'X')

        loss_dir = cls.root / 'loss-fixtures'
        loss_dir.mkdir(parents=True, exist_ok=True)
        (loss_dir / 'zero-explicit.txt').write_text('\n'.join([
            'ring ring=r0', 'fd fd=fd0 ring=r0 event=task-clock:u cpu=0 pid=100 tid=100',
            'ring ring=r1', 'fd fd=fd1 ring=r1 event=task-clock:u cpu=1 pid=100 tid=100',
            'terminal fd=fd0 ring=r0 status=success value=0',
            'terminal fd=fd1 ring=r1 status=success value=0',
        ]) + '\n')
        (loss_dir / 'shared-ring-trailing.txt').write_text('\n'.join([
            'ring ring=r0', 'fd fd=fd0 ring=r0', 'fd fd=fd1 ring=r0',
            'notification ring=r0 lost=4',
            'terminal fd=fd0 ring=r0 status=success value=2',
            'terminal fd=fd1 ring=r0 status=success value=5',
        ]) + '\n')
        (loss_dir / 'missing-omitted-zero.txt').write_text('\n'.join([
            'fd fd=fd0 ring=r0', 'terminal fd=fd0 ring=r0 status=omitted_zero value=0',
        ]) + '\n')
        (loss_dir / 'missing-skipped.txt').write_text('\n'.join([
            'fd fd=fd0 ring=r0', 'terminal fd=fd0 ring=r0 status=skipped',
        ]) + '\n')
        (loss_dir / 'missing-failed.txt').write_text('\n'.join([
            'fd fd=fd0 ring=r0', 'terminal fd=fd0 ring=r0 status=failed',
        ]) + '\n')
        (loss_dir / 'missing-terminal.txt').write_text('fd fd=fd0 ring=r0\n')
        (loss_dir / 'ring-conflict.txt').write_text('\n'.join([
            'fd fd=fd0 ring=r0', 'notification ring=r0 lost=5',
            'terminal fd=fd0 ring=r0 status=success value=4',
        ]) + '\n')
        (loss_dir / 'shared-conflict.txt').write_text('\n'.join([
            'fd fd=fd0 ring=r0', 'fd fd=fd1 ring=r0', 'notification ring=r0 lost=8',
            'terminal fd=fd0 ring=r0 status=success value=2',
            'terminal fd=fd1 ring=r0 status=success value=5',
        ]) + '\n')
        (loss_dir / 'notified-ring-without-fd.txt').write_text('\n'.join([
            'ring ring=r1', 'fd fd=fd0 ring=r0',
            'notification ring=r1 lost=5',
            'terminal fd=fd0 ring=r0 status=success value=0',
        ]) + '\n')

        comb_dir = cls.root / 'combined-normalize'
        comb_dir.mkdir(parents=True, exist_ok=True)
        (comb_dir / 'raw-loss-shared.txt').write_text(
            "Aggregated stats:\n"
            "10 590611580733241 0x1a00b28 [0x30]: PERF_RECORD_LOST: id:44: lost:4\n"
            "0 0 0x40c1ab8 [0x28]: PERF_RECORD_LOST_SAMPLES: id:18446744073709551615: lost samples :7\n"
            "complete_raw_decode=true\n")
        (comb_dir / 'raw-loss-zero.txt').write_text(raw_loss)

    def test_cli_usage_and_finalization(self):
        p = self.run_parser([])
        self.assertEqual(p.returncode, 2)
        self.assertIn('usage: profile_parser.py', p.stderr)
        p = self.run_parser(['bogus'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('unknown mode', p.stderr)
        p = self.run_parser(['binary-decode', 'only-one'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('usage: profile_parser.py binary-decode', p.stderr)
        p = self.run_parser(['loss-evidence'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('usage: profile_parser.py loss-evidence', p.stderr)
        p = self.run_parser(['normalize', 'a', 'b'])
        self.assertEqual(p.returncode, 2)
        self.assertIn('usage: profile_parser.py normalize', p.stderr)
        p = self.run_parser(['markers', '/dev/null'])
        self.assertEqual(p.returncode, 4)
        self.assertIn('markers_status=fail', p.stdout)
        p = self.run_parser(['markers', str(self.root / 'missing-markers')])
        self.assertEqual(p.returncode, 4)
        self.assertIn('markers_status=fail', p.stdout)
        self.assertIn('reason=unreadable', p.stdout)
        p = self.run_parser(['report', str(self.root / 'missing-a'),
                             str(self.root / 'missing-b'), str(self.root / 'missing-c'), 'deadbeef'])
        self.assertEqual(p.returncode, 4)
        self.assertEqual(parse_report(p.stdout).get('structural_status'), 'fail')
        self.assertIn('reason=unreadable_input', p.stdout)
        p = self.run_parser(['normalize', str(self.root / 'missing-header'),
                             str(self.root / 'missing-script'), str(self.root / 'out-m'),
                             str(self.root / 'out-s'), 'cpu-clock', '1000000'])
        self.assertEqual(p.returncode, 4)
        self.assertIn('normalize failed:', p.stderr)
        p = self.run_parser(['loss-evidence', str(self.root / 'missing-loss')])
        self.assertEqual(p.returncode, 4)
        self.assertIn('loss_status=fail', p.stdout)
        self.assertIn('unreadable_loss_fixture', p.stdout)

    def test_import_is_stdlib_only_and_side_effect_free(self):
        tree = ast.parse(PARSER.read_text(encoding='utf-8'))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module.split('.')[0])
        self.assertEqual(imported, {'base64', 'hashlib', 'json', 're', 'struct', 'sys'})
        self.assertNotIn('pilot', imported)
        self.assertNotIn('evidence', imported)
        cwd = self.root / 'import-cwd'
        cwd.mkdir(exist_ok=True)
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        code = (
            'import sys; sys.path.insert(0, %r); import profile_parser; '
            'assert "pilot" not in sys.modules; assert "evidence" not in sys.modules; '
            'print("import_ok")' % str(PARSER.parent)
        )
        p = subprocess.run([sys.executable, '-B', '-c', code], cwd=cwd,
                           capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), 'import_ok')
        self.assertEqual(list(cwd.iterdir()), [])

    def test_structural_markers_and_metadata(self):
        good_markers, _ = make_markers(fits=1)
        good_sample = smp(1_200_000, sym='stable_sort_gather')
        good_meta = meta()
        rc, rep, out, err = self.run_report('valid', good_markers, good_sample, good_meta)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep.get('structural_status'), 'pass')
        self.assertEqual(rep.get('schema'), 'gb-scaling-pilot-profile-report-v1')
        rc, mout = self.run_markers('valid', good_markers)
        self.assertEqual(rc, 0)
        self.assertIn('markers_status=pass', mout)
        bad_cases = [
            ('missing_pair', make_markers(fits=2, missing_end_idx=0)[0]),
            ('extra_fit', make_markers(fits=1, extra_begin=True)[0]),
            ('out_of_order', make_markers(fits=2, order_swap=True)[0]),
            ('inverted', make_markers(fits=1, inverted=True)[0]),
            ('overlap', make_markers(fits=2, overlap=True)[0]),
            ('fit_outside_profile', make_markers(fits=1, end=1_400_000)[0]),
            ('phase_order', make_markers(fits=1, phase_order_bad=True)[0]),
            ('pid_mismatch', make_markers(fits=1, pid_mismatch=True)[0]),
            ('bad_clock', make_markers(fits=1, bad_clock=True)[0]),
            ('process_start_late', make_markers(fits=1, proc_start=15)[0]),
            ('window_bounds_high', make_markers(fits=1, windows=[('setup', 5, 50)])[0]),
            ('window_bounds_early', make_markers(fits=1, windows=[('setup', 0, 10)])[0]),
            ('window_inverted', make_markers(fits=1, windows=[('guard', 20, 10)])[0]),
            ('window_unknown', make_markers(fits=1, windows=[('bogus', 10, 10)])[0]),
            ('window_duplicate', make_markers(fits=1, windows=[('setup', 5, 10), ('setup', 5, 10)])[0]),
            ('window_drop_before_fit', make_markers(fits=1, windows=[('drop', 1_200_000, 1_300_000, 0)])[0]),
            ('window_v2_overlap', make_markers(fits=1, windows=[('v2_negative', 1_200_000, 1_300_000)])[0]),
        ]
        for name, marks in bad_cases:
            with self.subTest(case=name):
                rc, rep, out, err = self.run_report('bad-' + name, marks, good_sample, good_meta)
                self.assertEqual(rc, 4)
                self.assertEqual(rep.get('structural_status'), 'fail')
                rc, mout = self.run_markers('bad-' + name, marks)
                self.assertEqual(rc, 4)
                self.assertIn('markers_status=fail', mout)
        rc, rep, out, err = self.run_report('bad-clockid', good_markers, good_sample,
                                            meta(clockid='CLOCK_REALTIME'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'clockid_mismatch')
        rc, rep, out, err = self.run_report('bad-buildid', good_markers, good_sample,
                                            meta(bid='cafebabe'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'build_id_mismatch')
        rc, rep, out, err = self.run_report('bad-sample-line', good_markers, 'garbage line\n',
                                            good_meta)
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('structural_status'), 'fail')
        rc, rep, out, err = self.run_report('meta-missing-lost', good_markers, good_sample,
                                            drop_meta_line(good_meta, 'lost_events'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'missing_lost_events')
        rc, rep, out, err = self.run_report('meta-bad-lost', good_markers, good_sample,
                                            good_meta.replace('lost_events=0', 'lost_events=abc'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'malformed_lost_events')
        rc, rep, out, err = self.run_report('meta-event-mismatch', good_markers, good_sample,
                                            meta(requested_event='cpu-clock', recorded_event='cycles'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'event_mismatch')
        rc, rep, out, err = self.run_report('meta-freq-mismatch', good_markers, good_sample,
                                            meta(requested_freq=4000, recorded_freq=1000))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'frequency_mismatch')
        rc, rep, out, err = self.run_report('meta-bad-freq', good_markers, good_sample,
                                            good_meta.replace('recorded_freq_hz=1000000',
                                                              'recorded_freq_hz=bad'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'malformed_frequency_settings')
        rc, rep, out, err = self.run_report('meta-missing-event', good_markers, good_sample,
                                            drop_meta_line(good_meta, 'recorded_event'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'missing_recorded_event')
        rc, rep, out, err = self.run_report('meta-missing-req-freq', good_markers, good_sample,
                                            drop_meta_line(good_meta, 'requested_freq_hz'))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'missing_requested_freq_hz')
        rc, rep, out, err = self.run_report('meta-max-rate', good_markers, good_sample,
                                            meta(extra={'max_sample_rate_hz': 1000}))
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'frequency_exceeds_host_max')
        rc, rep, out, err = self.run_report(
            'meta-sample-event', good_markers,
            smp(1_200_000, sym='stable_sort_gather', event='cycles'), good_meta)
        self.assertEqual(rc, 4)
        self.assertEqual(rep.get('reason'), 'sample_event_mismatch')
        self.assertIsNone(rep.get('requested_freq_hz'))
        self.assertNotIn('requested_event', rep)
        rc, rep, out, err = self.run_report('observed-fields', good_markers, good_sample, good_meta)
        self.assertEqual(rc, 0)
        self.assertIn('observed_samples_total', rep)
        self.assertIn('observed_in_fit_hz', rep)
        self.assertIn('native_period_mean', rep)
        self.assertNotIn('observed_period_mean_ns', rep)
        self.assertEqual(rep.get('requested_freq_hz'), '1000000')
        self.assertEqual(rep.get('recorded_freq_hz'), '1000000')

    def test_membership_windows_and_edge_band(self):
        m, _ = make_markers(fits=1)
        samples = '\n'.join([
            smp(999_999, sym='stable_sort_gather'),
            smp(1_000_000, sym='stable_sort_gather'),
            smp(1_200_000, sym='stable_sort_gather'),
            smp(1_499_999, sym='stable_sort_gather'),
            smp(1_500_000, sym='stable_sort_gather'),
            smp(1_501_000, sym='stable_sort_gather'),
            smp(1_200_000, pid=999, sym='other'),
            smp(1_200_000, tid=101, sym='other'),
        ]) + '\n'
        rc, rep, out, err = self.run_report('membership', m, samples, meta(extra={
            'min_total_samples': 1, 'min_search_samples': 1,
            'max_unresolved_fraction': 1.0,
        }))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['T'], '3')
        self.assertEqual(rep['S'], '3')
        self.assertEqual(rep['X_other_thread'], '1')
        self.assertEqual(rep['X_other_pid'], '1')
        self.assertEqual(rep['edge_band_samples'], '4')
        self.assertEqual(rep['edge_band_in_fit_samples'], '2')
        self.assertEqual(rep['edge_band_out_of_fit_samples'], '2')
        self.assertEqual(rep['excluded_other'], '3')
        m_w, _ = make_markers(fits=1, windows=[
            ('setup', 5, 10), ('guard', 10, 20), ('warmup', 20, 30),
            ('drop', 1_500_000, 1_500_500, 0),
        ])
        boundary_samples = '\n'.join([
            smp(5, sym='stable_sort_gather'),
            smp(9, sym='stable_sort_gather'),
            smp(10, sym='stable_sort_gather'),
            smp(19, sym='stable_sort_gather'),
            smp(20, sym='stable_sort_gather'),
            smp(29, sym='stable_sort_gather'),
            smp(30, sym='stable_sort_gather'),
            smp(999_999, sym='stable_sort_gather'),
            smp(1_000_000, sym='stable_sort_gather'),
            smp(1_200_000, sym='stable_sort_gather'),
            smp(1_499_999, sym='stable_sort_gather'),
            smp(1_500_000, sym='stable_sort_gather'),
            smp(1_200_000, tid=101, sym='stable_sort_gather'),
            smp(1_200_000, pid=999, sym='stable_sort_gather'),
        ]) + '\n'
        rc, rep, out, err = self.run_report('window-boundaries', m_w, boundary_samples,
                                            meta(extra={
                                                'min_total_samples': 1,
                                                'min_search_samples': 1,
                                                'max_unresolved_fraction': 1.0,
                                            }))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['excluded_setup'], '2')
        self.assertEqual(rep['excluded_guard'], '2')
        self.assertEqual(rep['excluded_warmup'], '2')
        self.assertEqual(rep['excluded_drop'], '1')
        self.assertEqual(rep['excluded_other'], '2')
        self.assertEqual(rep['T'], '3')
        self.assertEqual(rep['S'], '3')
        self.assertEqual(rep['X_other_thread'], '1')
        self.assertEqual(rep['X_other_pid'], '1')
        self.assertEqual(rep['edge_band_samples'], '4')
        self.assertEqual(rep['edge_band_in_fit_samples'], '2')
        self.assertEqual(rep['edge_band_out_of_fit_samples'], '2')

    def test_classification_and_d22_make_leaf(self):
        m, _ = make_markers(fits=1)
        classes = '\n'.join([
            smp(1_001_000, sym='stable_sort_gather'),
            smp(1_002_000, sym='split_gain'),
            smp(1_003_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:400'),
            smp(1_004_000, sym='stable_partition'),
            smp(1_005_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:460'),
            smp(1_006_000, sym='x', srcline='src/models/trees/support.rs:30'),
            smp(1_007_000, sym='finalize_leaf'),
            smp(1_008_000, sym='x', srcline='src/models/trees/gradient_boosting/scoring.rs:260'),
            smp(1_009_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:530'),
            smp(1_010_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:300'),
            smp(1_011_000, sym='x', srcline='src/models/trees/gradient_boosting/fit.rs:430'),
            smp(1_012_000, sym='x', srcline='src/models/trees/gradient_boosting/admission.rs:10'),
            smp(1_013_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:400',
                stack='build_tree|fit_impl'),
            smp(1_014_000, sym='weird', srcline='src/models/trees/gradient_boosting/build.rs:441'),
            smp(1_015_000, sym='', srcline='', stack='build_tree|fit_f64'),
            smp_frames(1_016_000, [
                {'ip': '0x1', 'sym': 'make_leaf', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:575', 'inline': False},
                {'ip': '0x2', 'sym': 'build_tree', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:574', 'inline': False},
                {'ip': '0x3', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
            smp_frames(1_017_000, [
                {'ip': '0x1', 'sym': 'make_leaf', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:575', 'inline': False},
                {'ip': '0x2', 'sym': 'build_tree', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:460', 'inline': False},
                {'ip': '0x3', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
            smp_frames(1_018_000, [
                {'ip': '0x1', 'sym': 'make_leaf', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:575', 'inline': False},
                {'ip': '0x2', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
        ]) + '\n'
        rc, rep, out, err = self.run_report('classification', m, classes, meta(extra={
            'min_total_samples': 1, 'min_search_samples': 1,
            'max_unresolved_fraction': 1.0,
        }))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['S'], '3')
        self.assertEqual(rep['O_part'], '3')
        self.assertEqual(rep['O_leaf'], '2')
        self.assertEqual(rep['O_flat'], '2')
        self.assertEqual(rep['O_other'], '3')
        self.assertEqual(rep['U'], '5')
        self.assertEqual(rep['U_no_fit_frame'], '1')
        self.assertEqual(rep['U_ambiguous_location'], '3')
        self.assertEqual(rep['U_unwind'], '1')
        self.assertEqual(int(rep['T']), int(rep['S']) + int(rep['O']) + int(rep['U']))
        d22_samples = '\n'.join([
            smp_frames(1_001_000, [
                {'ip': '0x1', 'sym': 'checked_leaf_delta', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:330', 'inline': False},
                {'ip': '0x2', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
            smp_frames(1_002_000, [
                {'ip': '0x1', 'sym': 'leaf_delta', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:495', 'inline': False},
                {'ip': '0x2', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
            smp_frames(1_003_000, [
                {'ip': '0x1', 'sym': 'make_leaf', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:575', 'inline': False},
                {'ip': '0x2', 'sym': 'build_tree', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:580', 'inline': False},
                {'ip': '0x3', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
            smp_frames(1_004_000, [
                {'ip': '0x1', 'sym': 'make_leaf', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/build.rs:575', 'inline': False},
                {'ip': '0x2', 'sym': 'fit_f64', 'dso': 'exe', 'srcline': 'src/models/trees/gradient_boosting/fit.rs:400', 'inline': False},
            ]),
        ]) + '\n'
        rc, rep, out, err = self.run_report('d22-make-leaf', m, d22_samples, meta(extra={
            'min_total_samples': 1, 'min_search_samples': 1,
            'max_unresolved_fraction': 1.0,
        }))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['S'], '0')
        self.assertEqual(rep['O_leaf'], '2')
        self.assertEqual(rep['O_flat'], '1')
        self.assertEqual(rep['U'], '1')
        self.assertEqual(rep['U_ambiguous_location'], '1')

    def test_metric_units_and_d23_reporting(self):
        m, _ = make_markers(fits=1)
        metric_samples = '\n'.join([
            smp(1_001_000, sym='stable_sort_gather', period=10, event='cycles'),
            smp(1_002_000, sym='split_gain', period=20, event='cycles'),
            smp(1_003_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:460', period=30, event='cycles'),
            smp(1_004_000, sym='', srcline='', stack='build_tree', period=40, event='cycles'),
        ]) + '\n'
        minimal = {'min_total_samples': 1, 'min_search_samples': 1,
                   'max_unresolved_fraction': 1.0}
        rc, rep, out, err = self.run_report('metric-period', m, metric_samples,
                                            meta(event='cycles', extra=minimal))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['T'], '4')
        self.assertEqual(rep['S'], '2')
        self.assertEqual(rep['O_part'], '1')
        self.assertEqual(rep['U'], '1')
        self.assertEqual(rep['S_over_T'], '0.500000')
        self.assertEqual(rep['bounds'], '[0.500000,0.750000]')
        self.assertEqual(rep['period_weighted_metric'], 'available')
        self.assertEqual(rep['period_weighted_S_over_T'], '0.300000')
        self.assertEqual(rep['period_units'], 'cycles')
        self.assertEqual(rep['native_period_unit'], 'cycles')
        self.assertEqual(rep['period_weighted_metric_units'], 'dimensionless')
        self.assertIn('native_period_mean', rep)
        self.assertNotIn('observed_period_mean_ns', rep)
        self.assertEqual(rep['schema'], 'gb-scaling-pilot-profile-report-v1')
        self.assertEqual(rep['fits'], '1')
        self.assertEqual(rep['marker_pid'], '100')
        self.assertEqual(rep['fit_tid'], '100')
        self.assertEqual(rep['samples_total'], '4')
        metric_missing = metric_samples.replace(' period=40', '')
        rc, rep2, out, err = self.run_report('metric-no-period', m, metric_missing,
                                             meta(event='cycles', extra=minimal))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep2['period_weighted_metric'], 'unavailable')
        self.assertNotIn('period_weighted_S_over_T', rep2)
        rc, rep_no_units, out, err = self.run_report(
            'metric-taskclock-unverified', m,
            metric_samples.replace('event=cycles', 'event=task-clock:u'),
            meta(event='task-clock:u', extra=minimal))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep_no_units.get('native_period_unit'), 'unknown')
        self.assertEqual(rep_no_units.get('period_weighted_metric'), 'unavailable')
        rc, rep_ns, out, err = self.run_report(
            'metric-taskclock-verified', m,
            metric_samples.replace('event=cycles', 'event=task-clock:u'),
            meta(event='task-clock:u', extra={**minimal, 'period_units': 'ns'}))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep_ns.get('native_period_unit'), 'ns')
        self.assertEqual(rep_ns.get('period_weighted_metric'), 'available')
        rc, rep_rep, out, err = self.run_report(
            'reporting-distinctions', m, metric_samples,
            meta(event='cycles', freq=4000, extra=minimal))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep_rep.get('nominal_edge_window_half_width_ns'), '250000')
        self.assertEqual(rep_rep.get('nominal_edge_window_width_ns'), '500000')
        self.assertEqual(rep_rep.get('nominal_edge_window_resized_by_density'), 'false')
        self.assertIsNotNone(rep_rep.get('observed_timestamp_density_in_fit_hz'))
        self.assertIsNotNone(rep_rep.get('native_period_mean'))
        self.assertEqual(rep_rep.get('period_weighted_metric_units'), 'dimensionless')
        rec_ns = int(rep_rep['observed_recording_duration_ns'])
        span_ns = int(rep_rep['observed_timestamp_span_ns'])
        total_obs = int(rep_rep['observed_samples_total'])
        rec_hz = float(rep_rep['observed_timestamp_density_total_hz'])
        self.assertEqual(rec_ns, 1_500_960)
        self.assertEqual(span_ns, 3_000)
        self.assertEqual(total_obs, 4)
        self.assertLess(abs(rec_hz - (total_obs / (rec_ns / 1e9))), 1e-4)
        self.assertGreater(abs(rec_hz - (total_obs / (span_ns / 1e9))), 1.0)

    def test_quality_outcomes_and_report_classification(self):
        m, _ = make_markers(fits=1)
        metric_samples = '\n'.join([
            smp(1_001_000, sym='stable_sort_gather', period=10, event='cycles'),
            smp(1_002_000, sym='split_gain', period=20, event='cycles'),
            smp(1_003_000, sym='x', srcline='src/models/trees/gradient_boosting/build.rs:460', period=30, event='cycles'),
            smp(1_004_000, sym='', srcline='', stack='build_tree', period=40, event='cycles'),
        ]) + '\n'
        minimal = {'min_total_samples': 1, 'min_search_samples': 1,
                   'max_unresolved_fraction': 1.0}
        rc, rep, out, err = self.run_report(
            'lost', m, metric_samples,
            meta(lost=5, event='cycles', extra=minimal))
        self.assertIn('lost_events', rep['inconclusive_reasons'])
        self.assertEqual(rep['attribution_status'], 'inconclusive')
        (self.root / 'outcome-lost-inconclusive.txt').write_text(out)
        good_markers, _ = make_markers(fits=1)
        good_sample = smp(1_200_000, sym='stable_sort_gather')
        good_meta = meta()
        rc, rep, out, err = self.run_report('defaults', m, good_sample, good_meta)
        self.assertIn('insufficient_total_samples', rep['inconclusive_reasons'])
        self.assertIn('insufficient_search_samples', rep['inconclusive_reasons'])
        unresolved = '\n'.join([
            smp(1_001_000, sym='stable_sort_gather'),
            smp(1_002_000, sym='split_gain'),
            smp(1_003_000, sym='', srcline='', stack='build_tree'),
            smp(1_004_000, sym='', srcline='', stack='build_tree'),
        ]) + '\n'
        rc, rep, out, err = self.run_report(
            'unresolved', m, unresolved,
            meta(extra={'min_total_samples': 1, 'min_search_samples': 1}))
        self.assertIn('unresolved_fraction_exceeded', rep['inconclusive_reasons'])
        rc, rep, out, err = self.run_report(
            'threshold', m, unresolved,
            meta(extra={**minimal, 'materiality_threshold': 0.75}))
        self.assertIn('materiality_threshold_in_bounds', rep['inconclusive_reasons'])
        rc, rep, out, err = self.run_report(
            'other-thread', m, good_sample + '\n' + smp(1_200_000, tid=101) + '\n',
            meta(extra=minimal))
        self.assertIn('other_thread_samples', rep['inconclusive_reasons'])
        rc, rep, out, err = self.run_report(
            'other-pid', m, good_sample + '\n' + smp(1_200_000, pid=999) + '\n',
            meta(extra=minimal))
        self.assertIn('other_pid_samples', rep['inconclusive_reasons'])
        rc, rep, out, err = self.run_report(
            'event-mismatch', m, good_sample,
            meta(extra={**minimal, 'approved_event': 'cycles', 'approved_freq_hz': 4000}))
        self.assertIn('event_or_frequency_not_approved', rep['inconclusive_reasons'])
        m_w, _ = make_markers(fits=1, windows=[
            ('setup', 5, 10), ('guard', 10, 20), ('warmup', 20, 30),
            ('drop', 1_500_000, 1_500_500, 0),
        ])
        rc, rep, out, err = self.run_report(
            'zero-excluded', m_w, good_sample, meta(extra=minimal))
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['excluded_guard'], '0')
        self.assertEqual(rep['excluded_warmup'], '0')
        self.assertEqual(rep['excluded_setup'], '0')
        self.assertEqual(rep['excluded_drop'], '0')
        m_edge, _ = make_markers(fits=1)
        edge_ts = [1_000_500, 1_200_000] + [1_201_000 + i * 1000 for i in range(8)]
        edge_lines = [
            smp(ts, sym='stable_sort_gather' if i < 2 else 'x',
                srcline='src/models/trees/gradient_boosting/build.rs:460')
            for i, ts in enumerate(edge_ts)]
        rc, rep, out, err = self.run_report(
            'edge-flip', m_edge, '\n'.join(edge_lines) + '\n',
            meta(extra={**minimal, 'materiality_threshold': 0.15}))
        self.assertEqual(rep['edge_materiality_flip'], 'true')
        self.assertIn('edge_band_materiality_flip', rep['inconclusive_reasons'])
        rc, rep_dec, out_dec, err = self.run_report(
            'outcome-decision', good_markers, good_sample, meta(extra=minimal))
        self.assertEqual(rc, 0, out_dec + err)
        self.assertEqual(rep_dec['attribution_status'], 'decision-grade')
        (self.root / 'outcome-decision.txt').write_text(out_dec)
        rc, rep_inc, out_inc, err = self.run_report(
            'outcome-inconclusive', good_markers, good_sample, good_meta)
        self.assertEqual(rc, 0, out_inc + err)
        self.assertEqual(rep_inc['attribution_status'], 'inconclusive')
        (self.root / 'outcome-inconclusive.txt').write_text(out_inc)
        rc, rep_bad, out_bad, err = self.run_report(
            'outcome-invalid', make_markers(fits=1, missing_end_idx=0)[0],
            good_sample, good_meta)
        self.assertEqual(rc, 4)
        self.assertEqual(rep_bad['structural_status'], 'fail')
        (self.root / 'outcome-invalid.txt').write_text(out_bad)

    def test_v2_validation_report(self):
        good_meta = meta()
        m_val, _ = make_markers(fits=1, end=2_000_000, windows=[
            ('setup', 5, 10), ('guard', 10, 20), ('warmup', 20, 30),
            ('v2_negative', 1_500_100, 1_900_000),
        ])
        pos = smp(1_200_000, sym='gb_profile_v2_sentinel_positive', stack=None)
        neg = smp(1_600_000, sym='gb_profile_v2_sentinel_negative', stack=None)
        rc, rep, out, err = self.run_report(
            'v2-pass', m_val, pos + '\n' + neg + '\n', good_meta,
            mode='validate-report')
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep['v2_status'], 'pass')
        self.assertEqual(rep['v2_positive_observed'], '1')
        self.assertEqual(rep['v2_positive_in_fit'], '1')
        self.assertEqual(rep['v2_negative_observed'], '1')
        self.assertEqual(rep['v2_negative_out_of_fit'], '1')
        for name, val_samples in [
            ('v2-no-positive', neg),
            ('v2-no-negative', pos),
            ('v2-positive-outside', smp(1_600_000, sym='gb_profile_v2_sentinel_positive', stack=None) + '\n' + neg),
            ('v2-negative-inside', pos + '\n' + smp(1_200_000, sym='gb_profile_v2_sentinel_negative', stack=None)),
        ]:
            with self.subTest(case=name):
                rc, rep, out, err = self.run_report(
                    name, m_val, val_samples + '\n', good_meta, mode='validate-report')
                self.assertEqual(rc, 0, out + err)
                self.assertEqual(rep['v2_status'], 'fail')

    def test_raw_normalization_frames_and_loss(self):
        raw_dir = self.root / 'raw-good'
        good_markers, _ = make_markers(fits=1)
        nres = self.run_parser([
            'normalize', str(raw_dir / 'header.txt'), str(raw_dir / 'script.txt'),
            str(raw_dir / 'norm-meta.txt'), str(raw_dir / 'norm-samples.txt'),
            'cpu-clock', '1000000', str(raw_dir / 'raw-loss.txt')])
        self.assertEqual(nres.returncode, 0, nres.stderr)
        norm_meta = (raw_dir / 'norm-meta.txt').read_text()
        self.assertIn('requested_event=cpu-clock', norm_meta)
        self.assertIn('recorded_event=cpu-clock', norm_meta)
        self.assertIn('requested_freq_hz=1000000', norm_meta)
        self.assertIn('recorded_freq_hz=1000000', norm_meta)
        self.assertIn('lost_events=0', norm_meta)
        self.assertIn('period_units=ns', norm_meta)
        self.assertIn('build_id=abcdef0123456789abcdef0123456789abcdef01', norm_meta)
        norm_samples = (raw_dir / 'norm-samples.txt').read_text().splitlines()
        self.assertEqual(len(norm_samples), 3)
        frames_list = []
        for line in norm_samples:
            d = {}
            for tok in line.split():
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    d[k] = v
            frames_list.append(json.loads(base64.b64decode(d['frames_b64']).decode('utf-8')))
        self.assertEqual(
            [f['sym'] for f in frames_list[0]],
            ['split_gain', 'split_gain', 'build_tree', 'fit_impl', 'fit_f64'])
        self.assertEqual(sum(1 for f in frames_list[0] if f['inline']), 1)
        self.assertEqual(frames_list[1][0]['sym'], '')
        self.assertEqual(frames_list[1][0]['srcline'], '')
        self.assertIn('fit_f64', [f['sym'] for f in frames_list[1]])
        self.assertEqual([f['sym'] for f in frames_list[2]],
                         ['stable_partition', 'fit_f64'])
        rc, rep, out, err = self.run_report(
            'raw-e2e', good_markers, '\n'.join(norm_samples) + '\n', norm_meta,
            bid='abcdef0123456789abcdef0123456789abcdef01')
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(rep.get('structural_status'), 'pass')
        self.assertEqual(rep.get('T'), '3')
        self.assertEqual(rep.get('S'), '1')
        self.assertEqual(rep.get('O_part'), '1')
        self.assertEqual(rep.get('U'), '1')
        self.assertEqual(rep.get('U_unwind'), '1')
        self.assertEqual(rep.get('in_fit_frames_total'), '11')
        self.assertEqual(rep.get('in_fit_inline_frames'), '2')
        self.assertEqual(rep.get('in_fit_caller_frames'), '8')
        self.assertEqual(rep.get('in_fit_unresolved_frames'), '1')
        self.assertEqual(rep.get('requested_event'), 'cpu-clock')
        self.assertEqual(rep.get('recorded_event'), 'cpu-clock')
        self.assertEqual(rep.get('requested_freq_hz'), '1000000')
        self.assertEqual(rep.get('recorded_freq_hz'), '1000000')
        (self.root / 'outcome-raw-inconclusive.txt').write_text(out)
        raw_bad = self.root / 'raw-bad'
        raw_bad.mkdir(parents=True, exist_ok=True)
        (raw_bad / 'header.txt').write_text((raw_dir / 'header.txt').read_text())
        (raw_bad / 'script.txt').write_text((raw_dir / 'script.txt').read_text())
        (raw_bad / 'raw-loss.txt').write_text("raw_lost_records=0\n")
        nres = self.run_parser([
            'normalize', str(raw_bad / 'header.txt'), str(raw_bad / 'script.txt'),
            str(raw_bad / 'meta.txt'), str(raw_bad / 'samples.txt'),
            'cpu-clock', '1000000', str(raw_bad / 'raw-loss.txt')])
        self.assertEqual(nres.returncode, 0)
        rc, rep_bad, out_bad, err = self.run_report(
            'raw-bad-e2e', good_markers, (raw_bad / 'samples.txt').read_text(),
            (raw_bad / 'meta.txt').read_text(),
            bid='abcdef0123456789abcdef0123456789abcdef01')
        self.assertEqual(rc, 4)
        self.assertEqual(rep_bad.get('reason'), 'loss_evidence_incomplete_raw_decode')
        (self.root / 'outcome-raw-invalid.txt').write_text(out_bad)
        (raw_bad / 'raw-loss.txt').write_text(
            "Aggregated stats:\n"
            "10 590611580733241 0x1a00b28 [0x30]: PERF_RECORD_LOST: id:44: lost:6\n"
            "0 0 0x40c1ab8 [0x28]: PERF_RECORD_LOST_SAMPLES: id:18446744073709551615: lost samples :6\n"
            "complete_raw_decode=true\n")
        nres = self.run_parser([
            'normalize', str(raw_bad / 'header.txt'), str(raw_bad / 'script.txt'),
            str(raw_bad / 'meta.txt'), str(raw_bad / 'samples.txt'),
            'cpu-clock', '1000000', str(raw_bad / 'raw-loss.txt')])
        self.assertEqual(nres.returncode, 0, nres.stderr)
        meta_loss = (raw_bad / 'meta.txt').read_text()
        self.assertIn('lost_events=6', meta_loss)
        self.assertIn('ring_notification_lost_samples=6', meta_loss)
        self.assertIn('cumulative_lost_samples=6', meta_loss)
        self.assertIn('trailing_or_unnotified_lost_samples=0', meta_loss)
        (raw_bad / 'script.txt').write_text('garbage perf script line\n')
        nres = self.run_parser([
            'normalize', str(raw_bad / 'header.txt'), str(raw_bad / 'script.txt'),
            str(raw_bad / 'meta.txt'), str(raw_bad / 'samples.txt'),
            'cpu-clock', '1000000', str(raw_bad / 'raw-loss.txt')])
        self.assertNotEqual(nres.returncode, 0)

    def test_binary_decode_fixtures(self):
        bin_dir = self.root / 'binary-fixtures'
        res = self.run_parser(['binary-decode', str(bin_dir / 'clean-8337.bin'),
                               str(bin_dir / 'clean-8337.decoder')])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn('event_count=8337', res.stdout)
        self.assertIn('decoder_backward_offsets=200', res.stdout)
        self.assertIn('feature_bytes=10488', res.stdout)
        res = self.run_parser(['binary-decode', str(bin_dir / 'overrun.bin'),
                               str(bin_dir / 'clean-8337.decoder')])
        self.assertEqual(res.returncode, 4)
        self.assertIn('record_overrun', res.stdout)
        res = self.run_parser(['binary-decode', str(bin_dir / 'residual.bin'),
                               str(bin_dir / 'clean-8337.decoder')])
        self.assertEqual(res.returncode, 4)
        self.assertTrue('final_offset_not_declared_end' in res.stdout
                        or 'incomplete_record_header' in res.stdout)
        res = self.run_parser(['binary-decode', str(bin_dir / 'trailing.bin'),
                               str(bin_dir / 'clean-8337.decoder')])
        self.assertEqual(res.returncode, 4)
        self.assertIn('feature_metadata_accounting', res.stdout)
        res = self.run_parser(['binary-decode', str(bin_dir / 'clean-8337.bin'),
                               str(bin_dir / 'missing.decoder')])
        self.assertEqual(res.returncode, 4)
        self.assertIn('decoder_reconciliation', res.stdout)

    def test_loss_evidence_fixtures(self):
        rc, d, out = self.run_loss('zero-explicit', (self.root / 'loss-fixtures' / 'zero-explicit.txt').read_text())
        self.assertEqual(rc, 0, out)
        self.assertEqual(d.get('loss_outcome'), 'affirmative-zero')
        self.assertEqual(d.get('lost_events'), '0')
        rc, d, out = self.run_loss('shared-ring-trailing', (self.root / 'loss-fixtures' / 'shared-ring-trailing.txt').read_text())
        self.assertEqual(rc, 0, out)
        self.assertEqual(d.get('loss_outcome'), 'valid-but-inconclusive')
        self.assertEqual(d.get('lost_events'), '7')
        self.assertEqual(d.get('ring_notification_lost_samples'), '4')
        self.assertEqual(d.get('trailing_or_unnotified_lost_samples'), '3')
        self.assertIn('mapping:shared', out)
        self.assertEqual(d.get('fd_count'), '2')
        for name, expected in [
            ('missing-omitted-zero', 'missing_counter_coverage_omitted_zero'),
            ('missing-skipped', 'missing_counter_coverage'),
            ('missing-failed', 'missing_counter_coverage'),
            ('missing-terminal', 'missing_terminal_read'),
            ('ring-conflict', 'conflicting_ring_counts'),
            ('shared-conflict', 'conflicting_ring_counts'),
            ('notified-ring-without-fd', 'missing_ring_coverage_r1'),
        ]:
            with self.subTest(case=name):
                rc, d, out = self.run_loss(
                    name, (self.root / 'loss-fixtures' / (name + '.txt')).read_text())
                self.assertEqual(rc, 4)
                self.assertIn(expected, out)

    def test_combined_normalize_and_deterministic_outputs(self):
        raw_dir = self.root / 'raw-good'
        bin_dir = self.root / 'binary-fixtures'
        loss_dir = self.root / 'loss-fixtures'
        comb_dir = self.root / 'combined-normalize'
        good_markers, _ = make_markers(fits=1)
        nres = self.run_parser([
            'normalize', str(raw_dir / 'header.txt'), str(raw_dir / 'script.txt'),
            str(comb_dir / 'meta-1.txt'), str(comb_dir / 'samples-1.txt'),
            'cpu-clock', '1000000', str(comb_dir / 'raw-loss-shared.txt'),
            str(bin_dir / 'clean-8337.bin'), str(bin_dir / 'clean-8337.decoder'),
            str(loss_dir / 'shared-ring-trailing.txt')])
        self.assertEqual(nres.returncode, 0, nres.stderr)
        comb_meta = (comb_dir / 'meta-1.txt').read_text()
        self.assertIn('binary_status=pass', comb_meta)
        self.assertIn('event_count=8337', comb_meta)
        self.assertIn('feature_bytes=10488', comb_meta)
        self.assertIn('decoder_backward_offsets=200', comb_meta)
        self.assertIn('loss_fixture_status=pass', comb_meta)
        self.assertIn('lost_events=7', comb_meta)
        self.assertIn('ring_notification_lost_samples=4', comb_meta)
        self.assertIn('trailing_or_unnotified_lost_samples=3', comb_meta)
        nres2 = self.run_parser([
            'normalize', str(raw_dir / 'header.txt'), str(raw_dir / 'script.txt'),
            str(comb_dir / 'meta-2.txt'), str(comb_dir / 'samples-2.txt'),
            'cpu-clock', '1000000', str(comb_dir / 'raw-loss-shared.txt'),
            str(bin_dir / 'clean-8337.bin'), str(bin_dir / 'clean-8337.decoder'),
            str(loss_dir / 'shared-ring-trailing.txt')])
        self.assertEqual(nres2.returncode, 0, nres2.stderr)
        self.assertEqual((comb_dir / 'meta-1.txt').read_bytes(),
                         (comb_dir / 'meta-2.txt').read_bytes())
        self.assertEqual((comb_dir / 'samples-1.txt').read_bytes(),
                         (comb_dir / 'samples-2.txt').read_bytes())
        rc, rep_comb, out_comb, err_comb = self.run_report(
            'combined-e2e', good_markers,
            (comb_dir / 'samples-1.txt').read_text(), comb_meta,
            bid='abcdef0123456789abcdef0123456789abcdef01')
        self.assertEqual(rc, 0, out_comb + err_comb)
        self.assertEqual(rep_comb.get('structural_status'), 'pass')
        self.assertEqual(rep_comb.get('lost_events'), '7')
        self.assertEqual(rep_comb.get('trailing_or_unnotified_lost_samples'), '3')
        self.assertEqual(rep_comb.get('attribution_status'), 'inconclusive')
        self.assertIn('lost_events', rep_comb.get('inconclusive_reasons', ''))
        comb_bad_meta = comb_dir / 'bad-meta.txt'
        nres = self.run_parser([
            'normalize', str(raw_dir / 'header.txt'), str(raw_dir / 'script.txt'),
            str(comb_bad_meta), str(comb_dir / 'bad-samples.txt'),
            'cpu-clock', '1000000', str(comb_dir / 'raw-loss-shared.txt'),
            str(bin_dir / 'clean-8337.bin'), str(bin_dir / 'clean-8337.decoder'),
            str(loss_dir / 'notified-ring-without-fd.txt')])
        self.assertNotEqual(nres.returncode, 0)
        self.assertFalse(comb_bad_meta.exists())
        self.assertIn('loss evidence validation failed', nres.stderr)
        nres = self.run_parser([
            'normalize', str(raw_dir / 'header.txt'), str(raw_dir / 'script.txt'),
            str(comb_bad_meta), str(comb_dir / 'bad-samples.txt'),
            'cpu-clock', '1000000', str(comb_dir / 'raw-loss-zero.txt'),
            str(bin_dir / 'clean-8337.bin'), str(bin_dir / 'clean-8337.decoder'),
            str(loss_dir / 'zero-explicit.txt')])
        self.assertEqual(nres.returncode, 0, nres.stderr)
        self.assertIn('binary_status=pass', comb_bad_meta.read_text())
        self.assertIn('lost_events=0', comb_bad_meta.read_text())
        comb_bad_bin_meta = comb_dir / 'bad-binary-meta.txt'
        nres = self.run_parser([
            'normalize', str(raw_dir / 'header.txt'), str(raw_dir / 'script.txt'),
            str(comb_bad_bin_meta), str(comb_dir / 'bad-binary-samples.txt'),
            'cpu-clock', '1000000', str(comb_dir / 'raw-loss-zero.txt'),
            str(bin_dir / 'overrun.bin'), str(bin_dir / 'clean-8337.decoder'),
            str(loss_dir / 'zero-explicit.txt')])
        self.assertNotEqual(nres.returncode, 0)
        self.assertFalse(comb_bad_bin_meta.exists())
        self.assertIn('binary validation failed', nres.stderr)


if __name__ == '__main__':
    unittest.main()
