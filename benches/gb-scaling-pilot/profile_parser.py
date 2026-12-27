#!/usr/bin/env python3
import base64, hashlib, json, re, struct, sys

def parse_kv(line):
    d = {}
    for tok in line.split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            d.setdefault(k, v)
    return d

def norm_file(path):
    path = path.strip()
    if path.endswith('gradient_boosting/build.rs'):
        return 'build.rs'
    if path.endswith('gradient_boosting/fit.rs'):
        return 'fit.rs'
    if path.endswith('gradient_boosting/scoring.rs'):
        return 'scoring.rs'
    if path.endswith('gradient_boosting/admission.rs'):
        return 'admission.rs'
    if path.endswith('gradient_boosting/validate.rs'):
        return 'validate.rs'
    if path.endswith('support.rs'):
        return 'support.rs'
    return path

def parse_srcline(text):
    if not text:
        return (None, None)
    text = text.strip()
    if ':' not in text:
        return (None, None)
    file, rest = text.rsplit(':', 1)
    try:
        return (norm_file(file), int(rest))
    except ValueError:
        parts = text.rsplit(':', 2)
        if len(parts) == 3:
            try:
                return (norm_file(parts[0]), int(parts[1]))
            except ValueError:
                return (None, None)
        return (None, None)

UNRESOLVED_TOKENS = {'', '-', '?', '??', 'unknown', '[unknown]', '<unknown>', 'n/a'}

def clean_sym(value):
    v = (value or '').strip()
    if v.lower() in UNRESOLVED_TOKENS:
        return ''
    return v

def clean_srcline(value):
    v = (value or '').strip()
    if v.lower() in UNRESOLVED_TOKENS:
        return ''
    if v.startswith('[') and v.endswith(']'):
        return ''
    return v

def normalize_raw_header(text):
    fields = {}
    event_line = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            if line.startswith('#'):
                line = line.lstrip('#').strip()
            else:
                continue
        if not line or line.startswith('====') or line.startswith('#'):
            continue
        m = re.match(r'^([A-Za-z0-9 _-]+?)\s*[:=]\s*(.+)$', line)
        if not m:
            continue
        key = m.group(1).strip().lower().replace('-', '_').replace(' ', '_')
        val = m.group(2).strip()
        if key == 'event':
            event_line = val
        fields[key] = val
    out = {}
    clock = fields.get('clockid') or fields.get('clock_id')
    if clock:
        low = clock.lower()
        if 'monotonic' in low:
            out['clockid'] = 'CLOCK_MONOTONIC'
        elif 'realtime' in low:
            out['clockid'] = 'CLOCK_REALTIME'
        elif 'boottime' in low:
            out['clockid'] = 'CLOCK_BOOTTIME'
        else:
            out['clockid'] = clock
    bid = fields.get('build_id') or fields.get('buildid')
    if not bid:
        m = re.search(r'(?:build[_ -]?id)[^0-9a-fA-F]*([0-9a-fA-F]{8,})', text)
        if m:
            bid = m.group(1)
    if bid:
        out['build_id'] = bid
    rec_event = fields.get('recorded_event') or fields.get('sample_event')
    rec_freq = (fields.get('recorded_freq_hz') or fields.get('sample_freq_hz') or
                fields.get('frequency_hz') or fields.get('frequency') or fields.get('freq_hz'))
    if event_line is not None:
        m = re.search(r'(?:^|[,{]\s*)name\s*=\s*([^,\s]+)', event_line)
        if m:
            rec_event = m.group(1)
        else:
            rec_event = event_line.split()[0].rstrip(',')
        m = re.search(r'(?:sample_freq|freq)[^=]*=\s*([0-9]+)', event_line)
        if m:
            rec_freq = m.group(1)
    elif rec_event is None:
        rec_event = fields.get('event') or fields.get('sample_event')
    if rec_event:
        out['recorded_event'] = rec_event.rstrip(':')
    if rec_freq is not None:
        out['recorded_freq_hz'] = rec_freq
    max_rate = fields.get('max_sample_rate_hz') or fields.get('kernel_perf_event_max_sample_rate')
    if max_rate is not None:
        out['max_sample_rate_hz'] = max_rate
    pur = fields.get('period_unit') or fields.get('period_units') or fields.get('native_period_unit') or fields.get('event_unit')
    if pur in ('cycles', 'ns'):
        out['period_units'] = pur
    return out

def parse_raw_loss_evidence(text):
    ring_counts = []
    terminal_counts = []
    complete = False
    explicit_zero = False
    raw_lost_records = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('#'):
            line = line.lstrip('#').strip()
        if not line:
            continue
        low = line.lower()
        if 'complete_raw_decode' in line and '=' in line:
            k, v = line.split('=', 1)
            if k.strip() == 'complete_raw_decode':
                complete = v.strip().lower() == 'true'
        if 'raw_lost_records' in line and '=' in line:
            k, v = line.split('=', 1)
            if k.strip() == 'raw_lost_records':
                try:
                    raw_lost_records = int(v.strip())
                    explicit_zero = raw_lost_records == 0
                except ValueError:
                    raw_lost_records = None
        m = re.search(r'PERF_RECORD_LOST:\s*id:(-?\d+):\s*lost:(\d+)', line, re.I)
        if m:
            ring_counts.append(int(m.group(2)))
            continue
        m = re.search(r'PERF_RECORD_LOST_SAMPLES:\s*id:(-?\d+):\s*lost samples\s*:\s*(\d+)', line, re.I)
        if m:
            terminal_counts.append(int(m.group(2)))
    if 'Aggregated stats:' in text:
        complete = True
    out = {
        'complete': complete,
        'ring_notification_lost_samples': sum(ring_counts),
        'ring_notification_count': len(ring_counts),
        'terminal_counter_values': terminal_counts,
        'raw_lost_records': raw_lost_records,
    }
    if not complete:
        out['loss_error'] = 'incomplete_raw_decode'
    elif terminal_counts:
        ring = out['ring_notification_lost_samples']
        terminal = sum(terminal_counts)
        if ring > terminal:
            out['loss_error'] = 'conflicting_loss_evidence'
        else:
            out['lost_events'] = terminal
            out['cumulative_lost_samples'] = terminal
            out['trailing_or_unnotified_lost_samples'] = terminal - ring
    elif out['ring_notification_lost_samples'] > 0:
        out['loss_error'] = 'missing_terminal_counter_coverage'
    elif explicit_zero or raw_lost_records == 0:
        out['lost_events'] = 0
        out['cumulative_lost_samples'] = 0
        out['trailing_or_unnotified_lost_samples'] = 0
    else:
        out['loss_error'] = 'missing_cumulative_counter_coverage'
    return out

RAW_HEADER_RE = re.compile(
    r'^(?P<time>\d+(?:\.\d+)?):?\s+(?P<pid>\d+)\s+(?P<tid>\d+)\s+'
    r'(?P<comm>.+?)\s+(?P<cpu>\S+)\s+(?P<event>\S+)\s+(?P<ip>\S+)\s+'
    r'(?P<sym>\S+)\s+(?P<dso>\S+)\s+(?P<srcline>\S+)\s+(?P<period>\S+)\s*$'
)

def parse_raw_time_ns(token):
    t = token.rstrip(':')
    if '.' in t:
        sec, frac = t.split('.', 1)
        frac = (frac + '000000000')[:9]
        return int(sec) * 1_000_000_000 + int(frac)
    return int(t) * 1_000_000_000

def normalize_raw(header_path, script_path, meta_out, samples_out, req_event, req_freq,
                  raw_loss_path=None, binary_path=None, decoder_path=None, loss_evidence_path=None):
    header_text = open(header_path, encoding='utf-8', errors='replace').read()
    fields = normalize_raw_header(header_text)
    fields['requested_event'] = req_event
    fields['requested_freq_hz'] = str(req_freq)
    raw_loss_fields = None
    if raw_loss_path:
        try:
            raw_loss_text = open(raw_loss_path, encoding='utf-8', errors='replace').read()
            raw_loss_fields = parse_raw_loss_evidence(raw_loss_text)
            fields.update(raw_loss_fields)
        except OSError:
            fields['loss_error'] = 'missing_raw_loss_export'
    else:
        fields['loss_error'] = 'missing_raw_loss_export'
    lines = open(script_path, encoding='utf-8', errors='replace').read().splitlines()
    samples = []
    current = None
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if raw[:1].isspace():
            if current is None:
                sys.stderr.write(f"orphan callchain frame line {lineno}: {line}\n")
                return 1
            toks = line.split()
            inline = False
            if toks and toks[-1] in ('[inline]', '(inlined)', 'inline'):
                inline = True
                toks = toks[:-1]
            if len(toks) != 4:
                sys.stderr.write(f"malformed callchain frame line {lineno}: {line}\n")
                return 1
            ip, sym, dso, srcline = toks
            current['frames'].append({
                'ip': ip,
                'sym': clean_sym(sym),
                'dso': '' if dso.lower() in UNRESOLVED_TOKENS else dso,
                'srcline': clean_srcline(srcline),
                'inline': inline,
            })
            continue
        m = RAW_HEADER_RE.match(line)
        if not m:
            sys.stderr.write(f"unsupported perf script line {lineno}: {line}\n")
            return 1
        try:
            ts = parse_raw_time_ns(m.group('time'))
            pid = int(m.group('pid'))
            tid = int(m.group('tid'))
        except ValueError:
            sys.stderr.write(f"bad perf sample fields line {lineno}: {line}\n")
            return 1
        sym = clean_sym(m.group('sym'))
        srcline = clean_srcline(m.group('srcline'))
        period = m.group('period')
        if period.lower() in UNRESOLVED_TOKENS:
            period = ''
        else:
            try:
                float(period)
            except ValueError:
                period = ''
        dso = '' if m.group('dso').lower() in UNRESOLVED_TOKENS else m.group('dso')
        current = {
            'time_ns': ts,
            'pid': pid,
            'tid': tid,
            'comm': m.group('comm'),
            'cpu': m.group('cpu'),
            'event': m.group('event').rstrip(':'),
            'ip': m.group('ip'),
            'period': period,
            'frames': [{
                'ip': m.group('ip'),
                'sym': sym,
                'dso': dso,
                'srcline': srcline,
                'inline': False,
            }],
        }
        samples.append(current)
    if binary_path or decoder_path or loss_evidence_path:
        if not (binary_path and decoder_path and loss_evidence_path):
            sys.stderr.write("deterministic validation requires binary, decoder, and loss evidence together\n")
            return 1
        binfo, breason = binary_decode_check(binary_path, decoder_path)
        if breason:
            sys.stderr.write(f"binary validation failed: {breason}\n")
            return 1
        linfo, lreason = loss_evidence_check(loss_evidence_path)
        if lreason:
            sys.stderr.write(f"loss evidence validation failed: {lreason}\n")
            return 1
        if raw_loss_path is None or raw_loss_fields is None or 'loss_error' in raw_loss_fields:
            sys.stderr.write("raw loss export missing or incomplete for deterministic validation\n")
            return 1
        if (raw_loss_fields.get('lost_events') != linfo['lost_events'] or
                raw_loss_fields.get('ring_notification_lost_samples', 0) != linfo['ring_notification_lost_samples']):
            sys.stderr.write("raw loss export disagrees with per-FD/shared-ring evidence\n")
            return 1
        fields.pop('loss_error', None)
        fields.update({
            'lost_events': linfo['lost_events'],
            'ring_notification_lost_samples': linfo['ring_notification_lost_samples'],
            'ring_notification_count': linfo['ring_notification_count'],
            'cumulative_lost_samples': linfo['cumulative_lost_samples'],
            'trailing_or_unnotified_lost_samples': linfo['trailing_or_unnotified_lost_samples'],
            'loss_fixture_status': 'pass',
            'binary_status': 'pass',
            'binary_sha256': binfo['binary_sha256'],
            'event_count': binfo['event_count'],
            'event_section_bytes': binfo['event_section_bytes'],
            'feature_bytes': binfo['feature_bytes'],
            'decoder_backward_offsets': binfo['decoder_backward_offsets'],
        })
    with open(meta_out, 'w', encoding='utf-8') as out:
        for key in ('clockid', 'build_id', 'lost_events', 'loss_error',
                    'ring_notification_lost_samples', 'ring_notification_count',
                    'cumulative_lost_samples', 'trailing_or_unnotified_lost_samples',
                    'requested_event', 'recorded_event', 'requested_freq_hz',
                    'recorded_freq_hz', 'max_sample_rate_hz', 'period_units',
                    'binary_status', 'binary_sha256', 'event_count',
                    'event_section_bytes', 'feature_bytes', 'decoder_backward_offsets',
                    'loss_fixture_status'):
            if key in fields and fields[key] not in (None, ''):
                out.write(f"{key}={fields[key]}\n")
    with open(samples_out, 'w', encoding='utf-8') as out:
        for s in samples:
            frames = s['frames']
            leaf = frames[0]
            b64 = base64.b64encode(
                json.dumps(frames, separators=(',', ':')).encode('utf-8')
            ).decode('ascii')
            stack = '|'.join(fr['sym'] for fr in frames if fr['sym'])
            out.write(
                f"sample time_ns={s['time_ns']} pid={s['pid']} tid={s['tid']} "
                f"cpu={s['cpu']} event={s['event']} ip={leaf['ip']} sym={leaf['sym']} "
                f"dso={leaf['dso']} srcline={leaf['srcline']} period={s['period']} "
                f"stack={stack} frames_b64={b64}\n"
            )
    return 0

def marker_lines_parse(text):
    errors = []
    begins = []
    ends = []
    fit_b = {}
    fit_e = {}
    phases = {}
    windows = []
    order = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        kind = line.split()[0]
        if kind in (
            "gb_profile_begin", "gb_profile_end", "gb_profile_fit_begin",
            "gb_profile_fit_end", "gb_profile_phase", "gb_profile_window",
        ):
            d = parse_kv(line)
            d['_line'] = order
            d['_kind'] = kind
            if kind == "gb_profile_begin":
                begins.append(d)
            elif kind == "gb_profile_end":
                ends.append(d)
            elif kind == "gb_profile_fit_begin":
                try:
                    idx = int(d.get('fit', ''))
                    d['_fit'] = idx
                    fit_b.setdefault(idx, []).append(d)
                except ValueError:
                    errors.append("malformed_fit_begin_index")
            elif kind == "gb_profile_fit_end":
                try:
                    idx = int(d.get('fit', ''))
                    d['_fit'] = idx
                    fit_e.setdefault(idx, []).append(d)
                except ValueError:
                    errors.append("malformed_fit_end_index")
            elif kind == "gb_profile_phase":
                phases.setdefault(d.get('name', ''), []).append(d)
            else:
                windows.append(d)
        order += 1
    return begins, ends, fit_b, fit_e, phases, windows, errors

def int_field(d, key, errors, where):
    if key not in d:
        errors.append(f"{where}_missing_{key}")
        return None
    try:
        return int(d[key])
    except Exception:
        errors.append(f"{where}_invalid_{key}")
        return None

def validate_markers(text):
    begins, ends, fit_b, fit_e, phases, windows, errors = marker_lines_parse(text)
    if len(begins) != 1:
        errors.append("profile_begin_count")
    if len(ends) != 1:
        errors.append("profile_end_count")
    if not begins or not ends:
        return None, errors
    pb = begins[0]
    pe = ends[0]
    pid = int_field(pb, 'pid', errors, 'profile_begin')
    tid = int_field(pb, 'tid', errors, 'profile_begin')
    fits = int_field(pb, 'fits', errors, 'profile_begin')
    begin_mono = int_field(pb, 'mono_ns', errors, 'profile_begin')
    proc_start = int_field(pb, 'process_start_mono_ns', errors, 'profile_begin')
    end_mono = int_field(pe, 'mono_ns', errors, 'profile_end')
    end_pid = int_field(pe, 'pid', errors, 'profile_end')
    end_tid = int_field(pe, 'tid', errors, 'profile_end')
    if None in (pid, tid, fits, begin_mono, proc_start, end_mono, end_pid, end_tid):
        return None, errors
    if pid <= 0 or tid <= 0:
        errors.append("invalid_pid_tid")
    if end_pid != pid or end_tid != tid:
        errors.append("profile_end_pid_tid_mismatch")
    if fits <= 0:
        errors.append("fits_nonpositive")
        return None, errors
    if len(fit_b) != fits:
        errors.append("fit_begin_count")
    if len(fit_e) != fits:
        errors.append("fit_end_count")
    for idx in range(fits):
        if idx not in fit_b or len(fit_b[idx]) != 1:
            errors.append(f"fit_begin_pair_{idx}")
        if idx not in fit_e or len(fit_e[idx]) != 1:
            errors.append(f"fit_end_pair_{idx}")
    if any(i < 0 or i >= fits for i in fit_b) or any(i < 0 or i >= fits for i in fit_e):
        errors.append("fit_index_out_of_range")
    if any(idx not in fit_b or idx not in fit_e for idx in range(fits)):
        return None, errors
    seq_b = [fit_b[i][0] for i in range(fits)]
    seq_e = [fit_e[i][0] for i in range(fits)]
    if [d['_line'] for d in seq_b] != sorted(d['_line'] for d in seq_b):
        errors.append("fit_begin_out_of_order")
    if [d['_line'] for d in seq_e] != sorted(d['_line'] for d in seq_e):
        errors.append("fit_end_out_of_order")
    intervals = []
    for i in range(fits):
        b = seq_b[i]
        e = seq_e[i]
        if b['_line'] >= e['_line']:
            errors.append(f"fit_begin_after_end_{i}")
        try:
            if int(b.get('pid', '')) != pid or int(b.get('tid', '')) != tid:
                errors.append(f"fit_begin_pid_tid_mismatch_{i}")
            if int(e.get('pid', '')) != pid or int(e.get('tid', '')) != tid:
                errors.append(f"fit_end_pid_tid_mismatch_{i}")
        except ValueError:
            errors.append(f"fit_pid_tid_invalid_{i}")
        tb = int_field(e, 'mono_begin_ns', errors, f'fit_end_{i}')
        te = int_field(e, 'mono_end_ns', errors, f'fit_end_{i}')
        if tb is not None and te is not None:
            if tb >= te:
                errors.append(f"fit_interval_invalid_{i}")
            intervals.append((tb, te))
    if len(intervals) == fits:
        for i, (tb, te) in enumerate(intervals):
            if tb < begin_mono or te > end_mono:
                errors.append(f"fit_outside_profile_{i}")
            if tb < proc_start:
                errors.append(f"fit_before_process_start_{i}")
            if i > 0 and intervals[i - 1][1] > tb:
                errors.append(f"fit_intervals_overlap_{i}")
    phase_mono = {}
    for name in ("setup_done", "guards_done", "warmups_done"):
        if name not in phases or len(phases[name]) != 1:
            errors.append(f"phase_{name}_missing_or_duplicate")
        else:
            v = int_field(phases[name][0], 'mono_ns', errors, f'phase_{name}')
            if v is not None:
                phase_mono[name] = v
    if len(phase_mono) == 3:
        if proc_start > phase_mono["setup_done"]:
            errors.append("process_start_after_setup_done")
        if not (phase_mono["setup_done"] < phase_mono["guards_done"]):
            errors.append("phase_setup_guards_order")
        if not (phase_mono["guards_done"] < phase_mono["warmups_done"]):
            errors.append("phase_guards_warmups_order")
        if not (phase_mono["warmups_done"] <= begin_mono):
            errors.append("phase_warmups_begin_order")
    if begin_mono < 0 or proc_start < 0 or end_mono < 0:
        errors.append("invalid_clock_fields")
    if proc_start > begin_mono:
        errors.append("process_start_after_profile_begin")
    if end_mono < begin_mono:
        errors.append("profile_end_before_begin")
    for i, (tb, te) in enumerate(intervals):
        if tb < 0 or te < 0:
            errors.append(f"fit_negative_clock_{i}")
    win_list = []
    seen_single = {}
    valid_windows = {'setup', 'guard', 'warmup', 'drop', 'v2_negative'}
    for w in windows:
        name = w.get('name')
        if not name:
            errors.append("window_missing_name")
            continue
        if name not in valid_windows:
            errors.append(f"window_unknown_name_{name}")
            continue
        b = int_field(w, 'begin_mono_ns', errors, f'window_{name}')
        e = int_field(w, 'end_mono_ns', errors, f'window_{name}')
        if b is None or e is None:
            continue
        if b < 0 or e < 0 or b > e:
            errors.append(f"window_invalid_{name}")
        if b < proc_start or e > end_mono:
            errors.append(f"window_clock_bounds_{name}")
        fit_i = None
        if 'fit' in w:
            try:
                fit_i = int(w['fit'])
                if fit_i < 0 or fit_i >= fits:
                    errors.append(f"window_fit_index_{name}")
            except ValueError:
                errors.append(f"window_bad_fit_{name}")
        if name in ('setup', 'guard', 'warmup', 'v2_negative'):
            seen_single[name] = seen_single.get(name, 0) + 1
            if seen_single[name] > 1:
                errors.append(f"window_duplicate_{name}")
        if len(phase_mono) == 3 and len(intervals) == fits:
            if name == 'setup' and not (b >= proc_start and e <= phase_mono['setup_done']):
                errors.append("window_setup_bounds")
            if name == 'guard' and not (b >= phase_mono['setup_done'] and e <= phase_mono['guards_done']):
                errors.append("window_guard_bounds")
            if name == 'warmup' and not (b >= phase_mono['guards_done'] and e <= phase_mono['warmups_done']):
                errors.append("window_warmup_bounds")
            if name == 'drop':
                if fit_i is None:
                    errors.append("window_drop_missing_fit")
                else:
                    if b < intervals[fit_i][1]:
                        errors.append("window_drop_before_fit_end")
                    upper = intervals[fit_i + 1][0] if fit_i + 1 < fits else end_mono
                    if e > upper:
                        errors.append("window_drop_after_next_boundary")
            if name == 'v2_negative':
                for tb, te in intervals:
                    if not (e <= tb or b >= te):
                        errors.append("window_v2_negative_overlaps_fit")
                        break
        win_list.append({'name': name, 'begin': b, 'end': e, 'fit': fit_i})
    if errors:
        return None, errors
    return {
        'pid': pid,
        'tid': tid,
        'fits': fits,
        'begin_mono': begin_mono,
        'end_mono': end_mono,
        'process_start_mono_ns': proc_start,
        'intervals': intervals,
        'phase_mono': phase_mono,
        'windows': win_list,
    }, []

def helper_class(sym):
    s = sym or ""
    if "stable_sort_gather" in s or "split_gain" in s:
        return "S"
    if "stable_partition" in s:
        return "O_part"
    if ("finalize_leaf" in s or "checked_leaf_delta" in s or
            "leaf_delta" in s):
        return "O_leaf"
    if "make_split" in s or "make_tree" in s:
        return "O_flat"
    return None

def source_class(file, line):
    if file in ("admission.rs", "validate.rs"):
        return "O_other"
    if file == "support.rs" and line >= 23:
        return "O_part"
    if file == "build.rs":
        for a, b in [(379, 439)]:
            if a <= line <= b:
                return "S"
        for a, b in [(450, 487)]:
            if a <= line <= b:
                return "O_part"
        for a, b in [(323, 335), (489, 501), (624, 650)]:
            if a <= line <= b:
                return "O_leaf"
        for a, b in [(504, 607)]:
            if a <= line <= b:
                return "O_flat"
        for a, b in [(293, 320), (354, 374)]:
            if a <= line <= b:
                return "O_other"
        return None
    if file == "scoring.rs":
        if 229 <= line < 256:
            return "S"
        if line >= 256:
            return "O_leaf"
        return None
    if file == "fit.rs":
        for a, b in [(348, 420), (514, 575), (421, 437), (459, 477)]:
            if a <= line <= b:
                return "O_other"
        return None
    return None

def sample_frames(s):
    frames = s.get('frames')
    if frames:
        return frames
    return [{
        'ip': '',
        'sym': clean_sym(s.get('sym', '')),
        'dso': '',
        'srcline': clean_srcline(s.get('srcline', '')),
        'inline': False,
    }]

def classify_sample(s):
    frames = sample_frames(s)
    has_fit = any(
        ("fit_f64" in (fr.get('sym') or '') or "fit_f32" in (fr.get('sym') or ''))
        for fr in frames
    )
    if not has_fit:
        return "U", "no_fit_frame"
    leaf = frames[0] if frames else {'sym': '', 'srcline': ''}
    sym = leaf.get('sym', '') or ''
    if "make_leaf" in sym:
        caller_ok = False
        for fr in frames[1:]:
            file, line = parse_srcline(fr.get('srcline', '') or '')
            if file == 'build.rs' and line is not None and 571 <= line <= 588:
                caller_ok = True
                break
        if caller_ok:
            return "O_flat", None
        return "U", "ambiguous_location"
    hc = helper_class(sym)
    if hc:
        return hc, None
    file, line = parse_srcline(leaf.get('srcline', '') or '')
    if file is not None and line is not None:
        sc = source_class(file, line)
        if sc:
            return sc, None
        return "U", "ambiguous_location"
    if not sym:
        return "U", "unwind_failure"
    return "U", "ambiguous_location"

def parse_samples(text):
    samples = []
    errors = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        toks = line.split()
        if not toks or toks[0] != 'sample':
            errors.append(f"malformed_sample_line_{lineno}")
            continue
        d = parse_kv(line)
        try:
            ts = int(d['time_ns'])
            pid = int(d['pid'])
            tid = int(d['tid'])
        except Exception:
            errors.append(f"malformed_sample_fields_{lineno}")
            continue
        period = None
        if 'period' in d and d['period'] not in ('', '-'):
            try:
                period = float(d['period'])
            except ValueError:
                errors.append(f"malformed_sample_period_{lineno}")
                continue
        stack = []
        if 'stack' in d and d['stack']:
            stack = [f for f in d['stack'].replace(',', '|').split('|') if f]
        frames = []
        if 'frames_b64' in d and d['frames_b64']:
            try:
                raw_frames = json.loads(base64.b64decode(d['frames_b64']).decode('utf-8'))
                if not isinstance(raw_frames, list) or not raw_frames:
                    raise ValueError
                for fr in raw_frames:
                    if not isinstance(fr, dict):
                        raise ValueError
                    frames.append({
                        'ip': str(fr.get('ip', '')),
                        'sym': clean_sym(fr.get('sym', '')),
                        'dso': str(fr.get('dso', '')),
                        'srcline': clean_srcline(fr.get('srcline', '')),
                        'inline': bool(fr.get('inline', False)),
                    })
            except Exception:
                errors.append(f"malformed_sample_frames_{lineno}")
                continue
        else:
            frames.append({
                'ip': d.get('ip', ''),
                'sym': clean_sym(d.get('sym', '')),
                'dso': d.get('dso', ''),
                'srcline': clean_srcline(d.get('srcline', '')),
                'inline': False,
            })
            for sym in stack:
                frames.append({
                    'ip': '',
                    'sym': sym,
                    'dso': '',
                    'srcline': '',
                    'inline': False,
                })
        samples.append({
            'ts': ts,
            'pid': pid,
            'tid': tid,
            'event': d.get('event', ''),
            'sym': frames[0].get('sym', ''),
            'srcline': frames[0].get('srcline', ''),
            'period': period,
            'stack': stack,
            'frames': frames,
            'line': lineno,
        })
    return samples, errors

def parse_metadata(text):
    meta = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if '=' in line:
            k, v = line.split('=', 1)
            meta[k.strip()] = v.strip()
    return meta

def fmt(x):
    if x is None:
        return "na"
    return f"{x:.6f}"

def in_any_interval(ts, intervals):
    for tb, te in intervals:
        if tb <= ts < te:
            return True
    return False

def fit_index_in(ts, pid, tid, bpid, ftid, intervals):
    if pid != bpid or tid != ftid:
        return None
    for i, (tb, te) in enumerate(intervals):
        if tb <= ts < te:
            return i
    return None

def report_mode(args, validation=False):
    markers_path, samples_path, meta_path, expected_bid = args[0], args[1], args[2], args[3]
    try:
        markers_text = open(markers_path, encoding='utf-8').read()
        samples_text = open(samples_path, encoding='utf-8').read()
        meta_text = open(meta_path, encoding='utf-8').read()
    except OSError as e:
        print("schema=gb-scaling-pilot-profile-report-v1")
        print("structural_status=fail")
        print(f"reason=unreadable_input:{e}")
        return 4
    data, errors = validate_markers(markers_text)
    if errors or data is None:
        print("schema=gb-scaling-pilot-profile-report-v1")
        print("structural_status=fail")
        print("reason=" + (errors[0] if errors else "markers_invalid"))
        return 4
    meta = parse_metadata(meta_text)
    def metas_fail(reason):
        print("schema=gb-scaling-pilot-profile-report-v1")
        print("structural_status=fail")
        print(f"reason={reason}")
        return 4
    if 'clockid' not in meta:
        return metas_fail('missing_clockid')
    if meta.get('clockid') != 'CLOCK_MONOTONIC':
        return metas_fail('clockid_mismatch')
    if 'build_id' not in meta or not meta.get('build_id'):
        return metas_fail('missing_build_id')
    if (meta.get('build_id', '') or '').lower() != (expected_bid or '').lower():
        return metas_fail('build_id_mismatch')
    if meta.get('loss_error'):
        return metas_fail('loss_evidence_' + meta['loss_error'])
    if 'lost_events' not in meta:
        return metas_fail('missing_lost_events')
    try:
        lost_events = int(meta['lost_events'])
        if lost_events < 0:
            raise ValueError
    except ValueError:
        return metas_fail('malformed_lost_events')
    for key in ('requested_event', 'recorded_event', 'requested_freq_hz', 'recorded_freq_hz'):
        if key not in meta or meta.get(key, '') == '':
            return metas_fail(f'missing_{key}')
    try:
        req_freq = float(meta['requested_freq_hz'])
        rec_freq = float(meta['recorded_freq_hz'])
        if req_freq <= 0 or rec_freq <= 0:
            raise ValueError
    except ValueError:
        return metas_fail('malformed_frequency_settings')
    if meta.get('requested_event') != meta.get('recorded_event'):
        return metas_fail('event_mismatch')
    if abs(req_freq - rec_freq) > 1e-9:
        return metas_fail('frequency_mismatch')
    if meta.get('max_sample_rate_hz') not in (None, ''):
        try:
            max_rate = float(meta['max_sample_rate_hz'])
            if max_rate <= 0:
                raise ValueError
        except ValueError:
            return metas_fail('malformed_max_sample_rate')
        if rec_freq > max_rate + 1e-9:
            return metas_fail('frequency_exceeds_host_max')
    eff_freq = rec_freq
    event = meta.get('recorded_event')
    samples, serrors = parse_samples(samples_text)
    if serrors:
        print("schema=gb-scaling-pilot-profile-report-v1")
        print("structural_status=fail")
        print("reason=" + serrors[0])
        return 4
    for s in samples:
        sev = s.get('event', '')
        if sev and sev != event:
            return metas_fail('sample_event_mismatch')
    bpid = data['pid']
    ftid = data['tid']
    intervals = data['intervals']
    nominal_edge_ns = 1_000_000_000.0 / eff_freq
    counts = {'S': 0, 'O_part': 0, 'O_leaf': 0, 'O_flat': 0, 'O_other': 0, 'U': 0}
    u_reasons = {'unwind_failure': 0, 'no_fit_frame': 0, 'ambiguous_location': 0}
    other_thread = 0
    other_pid = 0
    total = 0
    in_fit_samples = []
    outside_measured = []
    edge_band = 0
    edge_in_fit = 0
    edge_out_fit = 0
    excluded = {'setup': 0, 'guard': 0, 'warmup': 0, 'drop': 0, 'v2_negative': 0, 'other': 0}
    boundaries = [b for tb, te in intervals for b in (tb, te)]
    for s in samples:
        total += 1
        ts = s['ts']
        pid = s['pid']
        tid = s['tid']
        if pid != bpid:
            other_pid += 1
            continue
        idx = fit_index_in(ts, pid, tid, bpid, ftid, intervals)
        if idx is None:
            if tid != ftid and in_any_interval(ts, intervals):
                other_thread += 1
            else:
                outside_measured.append(s)
            if tid == ftid and any(abs(ts - b) < nominal_edge_ns for b in boundaries):
                edge_band += 1
                edge_out_fit += 1
            continue
        if any(abs(ts - b) < nominal_edge_ns for b in boundaries):
            edge_band += 1
            edge_in_fit += 1
        cls, ureason = classify_sample(s)
        counts[cls] += 1
        if cls == 'U' and ureason:
            u_reasons[ureason] = u_reasons.get(ureason, 0) + 1
        in_fit_samples.append((cls, s))
    for s in outside_measured:
        ts = s['ts']
        matched = False
        for w in data['windows']:
            if w['begin'] <= ts < w['end']:
                name = w['name']
                if name in excluded:
                    excluded[name] += 1
                else:
                    excluded['other'] += 1
                matched = True
                break
        if not matched:
            excluded['other'] += 1
    T = sum(counts.values())
    S = counts['S']
    O = counts['O_part'] + counts['O_leaf'] + counts['O_flat'] + counts['O_other']
    U = counts['U']
    if event == 'cycles':
        pur = 'cycles'
    elif event in ('cpu-clock', 'task-clock', 'task-clock:u'):
        pur = 'ns' if meta.get('period_units') == 'ns' else 'unknown'
    elif meta.get('period_units') in ('cycles', 'ns'):
        pur = meta.get('period_units')
    else:
        pur = 'unknown'
    units_established = pur in ('cycles', 'ns')
    all_period = T > 0 and all(s['period'] is not None for _, s in in_fit_samples)
    pmetric = 'unavailable'
    pfrac = None
    if all_period and units_established:
        pden = sum(s['period'] for _, s in in_fit_samples)
        pnum = sum(s['period'] for cls, s in in_fit_samples if cls == 'S')
        if pden > 0:
            pmetric = 'available'
            pfrac = pnum / pden
    if T > 0:
        sfrac = S / T
        ofrac = O / T
        ufrac = U / T
        upper = (S + U) / T
    else:
        sfrac = ofrac = ufrac = upper = 0.0
    threshold = None
    if meta.get('materiality_threshold') not in (None, ''):
        try:
            threshold = float(meta['materiality_threshold'])
        except ValueError:
            print("schema=gb-scaling-pilot-profile-report-v1")
            print("structural_status=fail")
            print("reason=malformed_materiality_threshold")
            return 4
    thr_inside = False
    edge_flip = False
    if threshold is not None and T > 0:
        thr_inside = sfrac <= threshold <= upper
        edge_ids = {
            id(s) for cls, s in in_fit_samples
            if any(abs(s['ts'] - b) < nominal_edge_ns for b in boundaries)
        }
        if edge_ids:
            S2 = sum(1 for cls, s in in_fit_samples if cls == 'S' and id(s) not in edge_ids)
            U2 = U + len(edge_ids)
            l2 = S2 / T
            u2 = (S2 + U2) / T
            edge_flip = thr_inside != (l2 <= threshold <= u2)
    reasons = []
    try:
        min_total = int(meta.get('min_total_samples', '10000'))
        min_search = int(meta.get('min_search_samples', '100'))
        max_unresolved = float(meta.get('max_unresolved_fraction', '0.20'))
    except ValueError:
        print("schema=gb-scaling-pilot-profile-report-v1")
        print("structural_status=fail")
        print("reason=malformed_quality_thresholds")
        return 4
    if lost_events > 0:
        reasons.append('lost_events')
    if T < min_total:
        reasons.append('insufficient_total_samples')
    if S < min_search:
        reasons.append('insufficient_search_samples')
    if T > 0 and ufrac > max_unresolved:
        reasons.append('unresolved_fraction_exceeded')
    if threshold is not None and thr_inside:
        reasons.append('materiality_threshold_in_bounds')
    if edge_flip:
        reasons.append('edge_band_materiality_flip')
    if other_thread > 0:
        reasons.append('other_thread_samples')
    if other_pid > 0:
        reasons.append('other_pid_samples')
    if meta.get('approved_event') and meta.get('approved_event') != event:
        reasons.append('event_or_frequency_not_approved')
    if meta.get('approved_freq_hz'):
        try:
            if abs(float(meta['approved_freq_hz']) - eff_freq) > 1e-6:
                reasons.append('event_or_frequency_not_approved')
        except ValueError:
            reasons.append('event_or_frequency_not_approved')
    v2_status = 'not-applicable'
    pos_obs = pos_in = neg_obs = neg_out = 0
    if validation:
        for s in samples:
            sym = s.get('sym', '') or ''
            if 'gb_profile_v2_sentinel_positive' in sym:
                pos_obs += 1
                if fit_index_in(s['ts'], s['pid'], s['tid'], bpid, ftid, intervals) is not None:
                    pos_in += 1
            if 'gb_profile_v2_sentinel_negative' in sym:
                neg_obs += 1
                if not in_any_interval(s['ts'], intervals):
                    neg_out += 1
        v2_status = 'pass' if (
            pos_obs > 0 and pos_in == pos_obs and neg_obs > 0 and neg_out == neg_obs
        ) else 'fail'
    status = 'decision-grade' if not reasons else 'inconclusive'
    recording_ns = max(0, data['end_mono'] - data['begin_mono'])
    in_fit_ns = sum(te - tb for tb, te in intervals)
    all_ts = [s['ts'] for s in samples]
    total_ts_span_ns = (max(all_ts) - min(all_ts)) if len(all_ts) >= 2 else 0
    obs_recording_hz = (total / (recording_ns / 1e9)) if recording_ns > 0 else None
    obs_in_fit_hz = T / (in_fit_ns / 1e9) if in_fit_ns > 0 else None
    density_ratio = (obs_in_fit_hz / eff_freq) if (obs_in_fit_hz is not None and eff_freq > 0) else None
    density_shortfall = density_ratio is not None and density_ratio < 0.95
    obs_periods = [s['period'] for _, s in in_fit_samples if s['period'] is not None]
    obs_pmean = sum(obs_periods) / len(obs_periods) if obs_periods else None
    obs_pmin = min(obs_periods) if obs_periods else None
    obs_pmax = max(obs_periods) if obs_periods else None
    native_period_hz = None
    if pur == 'ns' and obs_pmean is not None and obs_pmean > 0:
        native_period_hz = 1e9 / obs_pmean
    frames_total = inline_total = caller_total = unresolved_frames_total = 0
    for cls, s in in_fit_samples:
        frs = sample_frames(s)
        frames_total += len(frs)
        inline_total += sum(1 for f in frs if f.get('inline'))
        caller_total += max(0, len(frs) - 1)
        unresolved_frames_total += sum(
            1 for f in frs
            if not (f.get('sym') or '') and not (f.get('srcline') or '')
        )
    print("schema=gb-scaling-pilot-profile-report-v1")
    print("structural_status=pass")
    print(f"attribution_status={status}")
    print("inconclusive_reasons=" + (",".join(reasons) if reasons else "none"))
    print(f"fits={data['fits']}")
    print(f"marker_pid={bpid}")
    print(f"fit_tid={ftid}")
    print(f"samples_total={total}")
    print(f"T={T}")
    print(f"S={S}")
    print(f"O={O}")
    print(f"O_part={counts['O_part']}")
    print(f"O_leaf={counts['O_leaf']}")
    print(f"O_flat={counts['O_flat']}")
    print(f"O_other={counts['O_other']}")
    print(f"U={U}")
    print(f"U_unwind={u_reasons.get('unwind_failure', 0)}")
    print(f"U_no_fit_frame={u_reasons.get('no_fit_frame', 0)}")
    print(f"U_ambiguous_location={u_reasons.get('ambiguous_location', 0)}")
    print(f"X_other_thread={other_thread}")
    print(f"X_other_pid={other_pid}")
    print(f"S_over_T={fmt(sfrac)}")
    print(f"O_over_T={fmt(ofrac)}")
    print(f"U_over_T={fmt(ufrac)}")
    print(f"bounds=[{fmt(sfrac)},{fmt(upper)}]")
    print(f"nominal_edge_window_half_width_ns={int(round(nominal_edge_ns))}")
    print(f"nominal_edge_window_width_ns={int(round(2 * nominal_edge_ns))}")
    print("nominal_edge_window_basis=recorded_freq_hz")
    print("nominal_edge_window_resized_by_density=false")
    print(f"edge_band_samples={edge_band}")
    print(f"edge_band_in_fit_samples={edge_in_fit}")
    print(f"edge_band_out_of_fit_samples={edge_out_fit}")
    for name in ('setup', 'guard', 'warmup', 'drop', 'v2_negative', 'other'):
        print(f"excluded_{name}={excluded.get(name, 0)}")
    print(f"lost_events={lost_events}")
    for key in ('ring_notification_lost_samples', 'ring_notification_count',
                'cumulative_lost_samples', 'trailing_or_unnotified_lost_samples'):
        if key in meta:
            print(f"{key}={meta[key]}")
    print(f"requested_event={meta.get('requested_event')}")
    print(f"recorded_event={event}")
    print(f"requested_freq_hz={int(req_freq) if req_freq == int(req_freq) else req_freq}")
    print(f"recorded_freq_hz={int(eff_freq) if eff_freq == int(eff_freq) else eff_freq}")
    print(f"event={event}")
    print(f"observed_samples_total={total}")
    print(f"observed_in_fit_samples={T}")
    print(f"observed_recording_duration_ns={recording_ns}")
    print(f"observed_in_fit_duration_ns={in_fit_ns}")
    print(f"observed_timestamp_span_ns={total_ts_span_ns}")
    print(f"observed_recording_hz={fmt(obs_recording_hz) if obs_recording_hz is not None else 'na'}")
    print(f"observed_in_fit_hz={fmt(obs_in_fit_hz) if obs_in_fit_hz is not None else 'na'}")
    print(f"observed_timestamp_density_total_hz={fmt(obs_recording_hz) if obs_recording_hz is not None else 'na'}")
    print(f"observed_timestamp_density_in_fit_hz={fmt(obs_in_fit_hz) if obs_in_fit_hz is not None else 'na'}")
    print(f"observed_timestamp_density_ratio={fmt(density_ratio) if density_ratio is not None else 'na'}")
    print(f"timestamp_density_shortfall={'true' if density_shortfall else 'false'}")
    print(f"native_period_unit={pur}")
    print(f"native_period_count={len(obs_periods)}")
    print(f"native_period_mean={fmt(obs_pmean) if obs_pmean is not None else 'na'}")
    print(f"native_period_min={fmt(obs_pmin) if obs_pmin is not None else 'na'}")
    print(f"native_period_max={fmt(obs_pmax) if obs_pmax is not None else 'na'}")
    print(f"native_period_effective_hz={fmt(native_period_hz) if native_period_hz is not None else 'na'}")
    print(f"in_fit_frames_total={frames_total}")
    print(f"in_fit_inline_frames={inline_total}")
    print(f"in_fit_caller_frames={caller_total}")
    print(f"in_fit_unresolved_frames={unresolved_frames_total}")
    print(f"period_units={pur}")
    print(f"period_weighted_metric={pmetric}")
    print("period_weighted_metric_units=dimensionless")
    if pfrac is not None:
        print(f"period_weighted_S_over_T={fmt(pfrac)}")
    print(f"materiality_threshold={fmt(threshold) if threshold is not None else 'none'}")
    print(f"edge_materiality_flip={'true' if edge_flip else 'false'}")
    print(f"v2_status={v2_status}")
    print(f"v2_positive_observed={pos_obs}")
    print(f"v2_positive_in_fit={pos_in}")
    print(f"v2_negative_observed={neg_obs}")
    print(f"v2_negative_out_of_fit={neg_out}")
    return 0

def binary_decode_check(binary_path, decoder_path):
    try:
        raw = open(binary_path, 'rb').read()
    except OSError as e:
        return None, f'unreadable_binary:{e}'
    if len(raw) < 40 or raw[:8] != b'GBPERFD1':
        return None, 'bad_header_magic'
    data_offset, data_size, feature_offset, feature_size = struct.unpack('<QQQQ', raw[8:40])
    data_end = data_offset + data_size
    feature_end = feature_offset + feature_size
    if data_offset < 40 or data_offset > len(raw) or data_end > len(raw):
        return None, 'event_section_bounds'
    if feature_offset != data_end or feature_end > len(raw) or feature_end != len(raw):
        return None, 'feature_metadata_accounting'
    records = []
    off = data_offset
    while off < data_end:
        if off + 8 > data_end:
            return None, 'incomplete_record_header'
        rtype, rsize = struct.unpack('<II', raw[off:off + 8])
        if rsize < 8 or rsize % 8 != 0:
            return None, 'invalid_record_size'
        rec_end = off + rsize
        if rec_end > data_end:
            return None, 'record_overrun'
        records.append((off, rsize, rtype))
        off = rec_end
        if len(records) > 10_000_000:
            return None, 'record_limit'
    if off != data_end:
        return None, 'final_offset_not_declared_end'
    try:
        dec_lines = open(decoder_path, encoding='utf-8').read().splitlines()
    except OSError as e:
        return None, f'unreadable_decoder:{e}'
    decoded = []
    order_offsets = []
    for lineno, line in enumerate(dec_lines, 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = re.match(r'^record\s+offset=(0x[0-9a-fA-F]+|\d+)\s+size=(\d+)\s+type=(\d+)$', line)
        if not m:
            return None, f'malformed_decoder_line_{lineno}'
        o = int(m.group(1), 0)
        decoded.append((o, int(m.group(2)), int(m.group(3))))
        order_offsets.append(o)
    if sorted(decoded) != sorted(records) or len(decoded) != len(records):
        return None, 'decoder_reconciliation'
    backward = sum(1 for a, b in zip(order_offsets, order_offsets[1:]) if b < a)
    return {
        'binary_sha256': hashlib.sha256(raw).hexdigest(),
        'event_count': len(records),
        'event_section_bytes': data_size,
        'feature_bytes': feature_size,
        'decoder_backward_offsets': backward,
    }, None

def validate_binary_decode(binary_path, decoder_path):
    info, reason = binary_decode_check(binary_path, decoder_path)
    if reason:
        print(f"binary_status=fail reason={reason}")
        return 4
    print("binary_status=pass")
    print(f"binary_sha256={info['binary_sha256']}")
    print(f"event_count={info['event_count']}")
    print(f"event_section_bytes={info['event_section_bytes']}")
    print(f"feature_bytes={info['feature_bytes']}")
    print(f"decoder_backward_offsets={info['decoder_backward_offsets']}")
    return 0

def loss_evidence_check(path):
    try:
        text = open(path, encoding='utf-8').read()
    except OSError as e:
        return None, f'unreadable_loss_fixture:{e}'
    fds = {}
    terminals = {}
    notifications = {}
    declared_rings = set()
    notification_count = 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        toks = line.split()
        kind = toks[0]
        d = parse_kv(' '.join(toks[1:]))
        if kind == 'ring':
            rid = d.get('ring')
            if not rid:
                return None, f'bad_ring_{lineno}'
            declared_rings.add(rid)
        elif kind == 'fd':
            fid = d.get('fd')
            rid = d.get('ring')
            if not fid or not rid:
                return None, f'bad_fd_{lineno}'
            if fid in fds:
                return None, f'duplicate_fd_{fid}'
            fds[fid] = rid
            declared_rings.add(rid)
        elif kind == 'notification':
            rid = d.get('ring')
            if not rid or 'lost' not in d:
                return None, f'bad_notification_{lineno}'
            try:
                val = int(d['lost'])
                if val < 0:
                    raise ValueError
            except ValueError:
                return None, f'malformed_notification_{lineno}'
            notifications[rid] = notifications.get(rid, 0) + val
            notification_count += 1
        elif kind == 'terminal':
            fid = d.get('fd')
            rid = d.get('ring')
            status = d.get('status')
            if not fid or not rid or not status:
                return None, f'bad_terminal_{lineno}'
            if fid in terminals:
                return None, f'duplicate_terminal_read_{fid}'
            if fid not in fds or fds[fid] != rid:
                return None, f'terminal_fd_ring_mismatch_{fid}'
            rec = {'ring': rid, 'status': status}
            if status == 'success':
                try:
                    val = int(d.get('value', ''))
                    if val < 0:
                        raise ValueError
                except ValueError:
                    return None, f'malformed_terminal_value_{fid}'
                rec['value'] = val
            elif status == 'omitted_zero':
                return None, f'missing_counter_coverage_omitted_zero_{fid}'
            else:
                return None, f'missing_counter_coverage_{fid}_{status}'
            terminals[fid] = rec
        else:
            return None, f'unknown_fixture_line_{lineno}'
    if not fds:
        return None, 'missing_fd_inventory'
    for fid, rid in fds.items():
        if fid not in terminals:
            return None, f'missing_terminal_read_{fid}'
    ring_fds = {}
    for fid, rid in fds.items():
        ring_fds.setdefault(rid, []).append(fid)
    for rid in notifications:
        if rid not in declared_rings:
            return None, f'unmapped_notification_ring_{rid}'
        if rid not in ring_fds:
            return None, f'missing_ring_coverage_{rid}'
    total_r = 0
    total_c = 0
    ring_reports = []
    for rid in sorted(ring_fds):
        members = ring_fds[rid]
        r = notifications.get(rid, 0)
        c = sum(terminals[fid]['value'] for fid in members)
        if r > c:
            return None, f'conflicting_ring_counts_{rid}'
        total_r += r
        total_c += c
        mapping = 'one-to-one' if len(members) == 1 else 'shared'
        ring_reports.append((rid, len(members), r, c, c - r, mapping))
    lost = total_c
    trailing = total_c - total_r
    outcome = 'affirmative-zero' if total_c == 0 else 'valid-but-inconclusive'
    return {
        'loss_outcome': outcome,
        'fd_count': len(fds),
        'ring_count': len(ring_fds),
        'ring_notification_lost_samples': total_r,
        'ring_notification_count': notification_count,
        'cumulative_lost_samples': total_c,
        'trailing_or_unnotified_lost_samples': trailing,
        'lost_events': lost,
        'ring_reports': ring_reports,
    }, None

def validate_loss_evidence(path):
    info, reason = loss_evidence_check(path)
    if reason:
        print(f"loss_status=fail reason={reason}")
        return 4
    print("loss_status=pass")
    print(f"loss_outcome={info['loss_outcome']}")
    print(f"fd_count={info['fd_count']}")
    print(f"ring_count={info['ring_count']}")
    print(f"ring_notification_lost_samples={info['ring_notification_lost_samples']}")
    print(f"cumulative_lost_samples={info['cumulative_lost_samples']}")
    print(f"trailing_or_unnotified_lost_samples={info['trailing_or_unnotified_lost_samples']}")
    print(f"lost_events={info['lost_events']}")
    for rid, nfd, r, c, tr, mapping in info['ring_reports']:
        print(f"ring_{rid}=fds:{nfd},R:{r},C:{c},trailing:{tr},mapping:{mapping}")
    return 0

def main():
    if len(sys.argv) < 2:
        print("usage: profile_parser.py markers|report|validate-report|normalize|binary-decode|loss-evidence ...", file=sys.stderr)
        return 2
    mode = sys.argv[1]
    if mode == 'binary-decode':
        if len(sys.argv) != 4:
            print("usage: profile_parser.py binary-decode <binary-fixture> <decoder-lines>", file=sys.stderr)
            return 2
        return validate_binary_decode(sys.argv[2], sys.argv[3])
    if mode == 'loss-evidence':
        if len(sys.argv) != 3:
            print("usage: profile_parser.py loss-evidence <loss-fixture>", file=sys.stderr)
            return 2
        return validate_loss_evidence(sys.argv[2])
    if mode == 'markers':
        try:
            text = open(sys.argv[2], encoding='utf-8').read()
        except OSError as e:
            print("markers_status=fail")
            print(f"reason=unreadable:{e}")
            return 4
        data, errors = validate_markers(text)
        if errors or data is None:
            print("markers_status=fail")
            print("reason=" + (errors[0] if errors else "invalid"))
            return 4
        print("markers_status=pass")
        return 0
    if mode == 'report':
        return report_mode(sys.argv[2:], validation=False)
    if mode == 'validate-report':
        return report_mode(sys.argv[2:], validation=True)
    if mode == 'normalize':
        if len(sys.argv) == 8:
            raw_loss = binary_path = decoder_path = loss_evidence = None
        elif len(sys.argv) == 9:
            raw_loss = sys.argv[8] or None
            binary_path = decoder_path = loss_evidence = None
        elif len(sys.argv) == 12:
            raw_loss = sys.argv[8] or None
            binary_path = sys.argv[9] or None
            decoder_path = sys.argv[10] or None
            loss_evidence = sys.argv[11] or None
        else:
            print("usage: profile_parser.py normalize header script meta_out samples_out event freq [raw_loss_export [binary decoder loss_evidence]]", file=sys.stderr)
            return 2
        try:
            return normalize_raw(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7],
                                 raw_loss, binary_path, decoder_path, loss_evidence)
        except OSError as e:
            print(f"normalize failed: {e}", file=sys.stderr)
            return 4
    print("unknown mode", file=sys.stderr)
    return 2

if __name__ == "__main__":
    sys.exit(main())
