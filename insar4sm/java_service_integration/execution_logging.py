"""Persistent, deliberately restricted diagnostic log for the Java integration."""
import contextlib
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import traceback
import uuid

LOG_DIR = Path('/data/logs/python')
MAX_BYTES = 10 * 1024 * 1024
BACKUPS = 3
PREFIX = 'INSAR4SM_EVENT '
OPERATIONS = frozenset(('authenticate', 'dem', 'era5', 'sar', 'process', 'run',
    'dry-acquisitions', *(f'{name}-batch-{action}' for name in ('nisar','dem','era5')
                           for action in ('acquire','coverage','local'))))
STATUSES = frozenset(('STARTED','RUNNING','COMPLETED','FAILED','NO_DATA',
    'CANCELLED','CREDENTIALS_REQUIRED','AUTHENTICATING','DOWNLOADING','PENDING'))
REASONS = frozenset(('VERIFIED','REJECTED','FORBIDDEN','RATE_LIMITED',
    'PROVIDER_UNAVAILABLE','CLIENT_ERROR','TLS_ERROR','TIMEOUT','CONNECTION_ERROR',
    'UNCONFIRMED','AUTHENTICATION_FAILED','OPERATION_FAILED','NOT_IMPLEMENTED'))
NUMERIC = re.compile(r'(?:[A-Za-z]*(?:Count|Bytes|Seconds|Percent|BytesPerSecond|HttpStatus)|httpStatus|progress|completedTracks|totalTracks|minimumDryAcquisitions|stack_count|chipCount|attempt|sizeBytes|downloadedBytes|totalBytes)$')
IDENTIFIER = re.compile(r'[A-Za-z_][A-Za-z0-9_]{0,79}\Z')
_UUID = re.compile(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\Z')
_AOI = re.compile(r'AOI-\d{1,8}-\d{1,8}\Z')
_context = {}
_lock = threading.RLock()
_active = False
_warned = False


def _append(level, kind, **fields):
    global _warned
    record = {'timestamp': dt.datetime.now(dt.timezone.utc).isoformat(),
              'level': level, **_context, 'event': kind, **fields}
    data = (json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    try:
        with _lock:
            LOG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
            with open(LOG_DIR / '.insar4sm.lock', 'ab') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                path = LOG_DIR / 'insar4sm.log'
                if path.exists() and path.stat().st_size + len(data) > MAX_BYTES:
                    (LOG_DIR / f'insar4sm.log.{BACKUPS}').unlink(missing_ok=True)
                    for i in range(BACKUPS-1, 0, -1):
                        old = LOG_DIR / f'insar4sm.log.{i}'
                        if old.exists(): old.replace(LOG_DIR / f'insar4sm.log.{i+1}')
                    path.replace(LOG_DIR / 'insar4sm.log.1')
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, 'ab') as stream:
                    stream.write(data)
    except OSError:
        if not _warned:
            _warned = True
            print('InSAR4SM persistent diagnostics unavailable.', file=sys.__stderr__)


def set_context(args):
    for key, value, pattern in (('aoiCode', getattr(args,'aoi',None), _AOI),
                                ('batchId', getattr(args,'batch_id',None), _UUID)):
        if isinstance(value,str) and pattern.fullmatch(value): _context[key] = value


def _event(line):
    try: payload = json.loads(line[len(PREFIX):])
    except (ValueError, TypeError): return
    if not isinstance(payload, dict): return
    status = payload.get('status')
    if status not in STATUSES: return
    out = {'status': status}
    stage = payload.get('stage')
    if stage in OPERATIONS: out['stage'] = stage
    for key, value in payload.items():
        if key in ('aoiCode','aoi') and isinstance(value,str) and _AOI.fullmatch(value): out['aoiCode'] = value
        elif key in ('batchId','executionId') and isinstance(value,str) and _UUID.fullmatch(value): out[key] = value
        elif key in ('provider',) and value in ('NASA','COPERNICUS','CDS','ASF'): out[key] = value
        elif key in ('reason','nasaReason','copernicusReason','errorCode') and isinstance(value,str) and value in REASONS: out[key] = value
        elif key in ('nasaAuthenticated','copernicusAuthenticated','fullyCovered','meetsMinimum','requiresHistoricalExtension') and type(value) is bool: out[key] = value
        elif key in ('phase','errorType') and isinstance(value,str) and IDENTIFIER.fullmatch(value): out[key] = value
        elif NUMERIC.fullmatch(key) and type(value) in (int,float) and math.isfinite(value): out[key] = value
    _append('ERROR' if status == 'FAILED' else 'WARNING' if status in ('NO_DATA','CREDENTIALS_REQUIRED') else 'INFO', 'PROGRESS', **out)


# Only fixed-format scientific messages are retained. Raw provider text may
# contain newly issued access tokens, signed URLs or other unknown secrets.
_SCIENCE = (
    (re.compile(r'\s*NISAR track (\d{1,6}): (\d+) acquisitions, (\d+) with all frames .*'), 'NISAR_TRACK', ('track','acquisitions','completeAcquisitions')),
    (re.compile(r'\s*skipped, fewer than (\d+) acquisitions\s*'), 'NISAR_SKIPPED', ('minimumAcquisitions',)),
    (re.compile(r'\s*(\d+(?:\.\d+)?)% of the AOI grid has data on every date\s*'), 'SAR_GRID_COVERAGE', ('coveragePercent',)),
    (re.compile(r'\s*(\d{4}-\d{2}-\d{2}) frame (\d+) read in (\d+) s\s*'), 'SAR_FRAME_READ', ('date','frame','elapsedSeconds')),
)


def _line(line, source):
    if line.startswith(PREFIX):
        _event(line)
        return
    for pattern, kind, keys in _SCIENCE:
        match = pattern.fullmatch(line)
        if match:
            _append('INFO', kind, **dict(zip(keys, match.groups())))
            return
    # No arbitrary stdout/stderr is persisted; retain only a count at exit.


class _Tee:
    def __init__(self, stream, source):
        self.stream, self.source, self.pending = stream, source, ''
        self.omitted = 0
        self.lock = threading.RLock()
    def write(self, text):
        with self.lock:
            result = self.stream.write(text)
            self.pending += text
            while '\n' in self.pending or '\r' in self.pending:
                line, self.pending = re.split(r'[\r\n]', self.pending, maxsplit=1)
                self._consume(line)
            if len(self.pending) > 1024*1024:
                self.pending = ''
                self.omitted += 1
            return result
    def _consume(self, line):
        if not line: return
        if not line.startswith(PREFIX) and not any(p.fullmatch(line) for p,_,_ in _SCIENCE): self.omitted += 1
        try: _line(line, self.source)
        except Exception: self.omitted += 1  # diagnostics must not interrupt scientific work
    def finish(self):
        with self.lock:
            self._consume(self.pending)
            self.pending = ''
            self.flush()
    def flush(self): return self.stream.flush()
    def __getattr__(self, key): return getattr(self.stream, key)


def log_exception(exc):
    if not _active: return
    frames = []
    for frame in traceback.extract_tb(exc.__traceback__):
        # Never retain source lines, locals, raw exception messages or paths.
        frames.append({'file': Path(frame.filename).name, 'line': frame.lineno,
                       'function': frame.name})
    fields = {'errorType': type(exc).__name__, 'traceback': frames}
    errno = getattr(exc,'errno',None)
    if type(errno) is int: fields['errno'] = errno
    response = getattr(exc,'response',None)
    status = getattr(response,'status_code',None)
    if type(status) is int and 100 <= status <= 599: fields['httpStatus'] = status
    _append('ERROR','EXCEPTION',**fields)


def run_logged(main, argv=None):
    global _active
    arguments = list(sys.argv[1:] if argv is None else argv)
    _context.clear()
    _context.update(invocationId=str(uuid.uuid4()), operation=arguments[0] if arguments and arguments[0] in OPERATIONS else 'unknown')
    execution_id = os.environ.get('INSAR4SM_EXECUTION_ID','')
    if _UUID.fullmatch(execution_id) or (execution_id.startswith('auth-') and _UUID.fullmatch(execution_id[5:])):
        _context['executionId'] = execution_id
    for flag,key,pattern in (('--aoi','aoiCode',_AOI),('--batch-id','batchId',_UUID)):
        if flag in arguments:
            i = arguments.index(flag)+1
            if i < len(arguments) and pattern.fullmatch(arguments[i]): _context[key] = arguments[i]
    stdout, stderr = _Tee(sys.stdout,'stdout'), _Tee(sys.stderr,'stderr')
    _active = True
    _append('INFO','INVOCATION_STARTED')
    code = 1
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = main(arguments)
                return code
            except SystemExit as exc:
                code = exc.code if type(exc.code) is int else 1
                raise
            except BaseException as exc:
                log_exception(exc)
                raise
    finally:
        stdout.finish(); stderr.finish()
        _append('INFO' if code == 0 else 'WARNING' if code in (2,3,130) else 'ERROR',
                'INVOCATION_FINISHED', exitCode=code, omittedStdoutLines=stdout.omitted,
                omittedStderrLines=stderr.omitted)
        _active = False
