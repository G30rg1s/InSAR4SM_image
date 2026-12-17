"""Per-process provider authentication; credentials arrive through stdin."""
import json
import logging
import os
import socket
import ssl
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock

CDS_API_URL = 'https://cds.climate.copernicus.eu/api'
MAX_REAUTHENTICATION_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 5
# Keep these reasons aligned with the Java scientific pipeline.
_NETWORK_RETRY_REASONS = frozenset({
    'CONNECTION_ERROR', 'TIMEOUT', 'RATE_LIMITED', 'PROVIDER_UNAVAILABLE',
})
_AUTHENTICATION_RETRY_REASONS = _NETWORK_RETRY_REASONS | {'UNCONFIRMED'}
_AUTHENTICATION_LOCK = RLock()


class AuthenticationError(RuntimeError):
    def __init__(self, message, provider='UNKNOWN', reason='UNCONFIRMED', status=None):
        super().__init__(message)
        self.provider = provider
        self.reason = reason
        self.http_status = status


class CredentialsRequiredError(AuthenticationError):
    pass


@dataclass(repr=False)
class Credentials:
    nasa_username: str = field(repr=False)
    nasa_password: str = field(repr=False)
    copernicus_api_token: str = field(repr=False)

    @classmethod
    def from_stream(cls, stream):
        try:
            data = json.loads(stream.readline())
            values = [data[k] for k in ('nasaUsername', 'nasaPassword', 'copernicusApiToken')]
        except (ValueError, TypeError, KeyError):
            raise CredentialsRequiredError('Invalid credential payload') from None
        if not all(isinstance(v, str) and v.strip() for v in values):
            raise CredentialsRequiredError('Credentials are required')
        return cls(*values)

    def has_nasa_credentials(self):
        return bool(self.nasa_username.strip() and self.nasa_password.strip())

    def has_copernicus_credentials(self):
        return bool(self.copernicus_api_token.strip())

    def is_complete(self):
        return self.has_nasa_credentials() and self.has_copernicus_credentials()

    def clear(self):
        self.nasa_username = self.nasa_password = self.copernicus_api_token = ''


@contextmanager
def temporary_environment(values):
    with _AUTHENTICATION_LOCK:
        previous = {key: os.environ.get(key) for key in values}
        try:
            for key, value in values.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


@contextmanager
def temporary_earthdata_environment(credentials):
    with temporary_environment({'EARTHDATA_USERNAME': credentials.nasa_username,
                                'EARTHDATA_PASSWORD': credentials.nasa_password,
                                'EARTHDATA_TOKEN': None}):
        yield


@contextmanager
def quiet_authentication():
    # Provider login errors may include response bodies. This CLI is single-job.
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(previous)


def exception_chain(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def http_status(exc):
    for cause in exception_chain(exc):
        response = getattr(cause, 'response', None)
        for value in (getattr(response, 'status_code', None),
                      getattr(cause, 'status_code', None), getattr(cause, 'status', None),
                      getattr(cause, 'http_status', None)):
            if isinstance(value, int) and 100 <= value <= 599:
                return value
    return None


def authentication_failure(exc, provider):
    if isinstance(exc, AuthenticationError):
        return exc
    status = http_status(exc)
    if status == 401:
        return CredentialsRequiredError('Provider rejected credentials', provider, 'REJECTED', status)
    if status == 403:
        reason = 'FORBIDDEN'
    elif status == 408:
        reason = 'TIMEOUT'
    elif status == 429:
        reason = 'RATE_LIMITED'
    elif status is not None and status >= 500:
        reason = 'PROVIDER_UNAVAILABLE'
    elif isinstance(exc, (ImportError, AttributeError, TypeError)):
        reason = 'CLIENT_ERROR'
    else:
        import requests
        causes = tuple(exception_chain(exc))
        if any(isinstance(cause, (requests.exceptions.SSLError, ssl.SSLError))
               for cause in causes):
            reason = 'TLS_ERROR'
        elif any(isinstance(cause, (requests.exceptions.Timeout, TimeoutError))
                 for cause in causes):
            reason = 'TIMEOUT'
        elif any(isinstance(cause, (requests.exceptions.ConnectionError, ConnectionError, socket.gaierror))
                 for cause in causes):
            reason = 'CONNECTION_ERROR'
        else:
            reason = 'UNCONFIRMED'
    return AuthenticationError('Provider authentication failed', provider, reason, status)


def verify_providers(credentials, require_asf=False):
    session = AuthenticationSession(credentials)
    result = {}
    try:
        for name, operation in (
            ('nasa', lambda: session.reauthenticate_nasa(require_asf=require_asf)),
            ('copernicus', session.reauthenticate_copernicus),
        ):
            try:
                operation()
                result[name + 'Authenticated'] = True
                result[name + 'Reason'] = 'VERIFIED'
            except Exception as exc:
                failure = exc if isinstance(exc, AuthenticationError) else authentication_failure(exc, name.upper())
                result[name + 'Authenticated'] = False
                result[name + 'Reason'] = failure.reason
                if failure.http_status is not None:
                    result[name + 'HttpStatus'] = failure.http_status
        result['asfAuthenticated'] = session.asf_session is not None
        return result
    finally:
        session.close()


@dataclass(repr=False)
class AuthenticationSession:
    credentials: Credentials = field(repr=False)
    nasa_auth: object = field(default=None, repr=False)
    asf_session: object = field(default=None, repr=False)
    cds_client: object = field(default=None, repr=False)
    nasa_authenticated: bool = False
    copernicus_authenticated: bool = False

    def authenticate_nasa(self):
        import earthaccess
        self.nasa_authenticated = False
        if not self.credentials.has_nasa_credentials():
            raise CredentialsRequiredError('NASA credentials required', 'NASA')
        try:
            with temporary_earthdata_environment(self.credentials), quiet_authentication():
                # earthaccess 0.17.0 uses a global Auth object. Reset the previous
                # session before a repeated login in this dedicated CLI process.
                if self.nasa_auth is not None:
                    self.nasa_auth.authenticated = False
                    self.nasa_auth.token = None
                self.nasa_auth = earthaccess.login(strategy='environment', persist=False)
            if not self.nasa_auth.authenticated:
                raise AuthenticationError('NASA authentication not confirmed', 'NASA', 'UNCONFIRMED')
            self.nasa_authenticated = True
            return self.nasa_auth
        except AuthenticationError:
            raise
        except Exception as exc:
            raise authentication_failure(exc, 'NASA') from None

    def authenticate_asf(self):
        import asf_search
        self.close_asf_session()
        session = None
        try:
            with quiet_authentication():
                session = asf_search.ASFSession()
                session.auth_with_creds(self.credentials.nasa_username, self.credentials.nasa_password)
            self.asf_session = session
            return session
        except Exception as exc:
            if session is not None:
                session.close()
            raise authentication_failure(exc, 'NASA') from None

    def authenticate_copernicus(self):
        import cdsapi
        from ecmwf.datastores import Client
        self.copernicus_authenticated = False
        self.cds_client = None
        if not self.credentials.has_copernicus_credentials():
            raise CredentialsRequiredError('Copernicus token required', 'COPERNICUS')
        try:
            with quiet_authentication():
                Client(url=CDS_API_URL, key=self.credentials.copernicus_api_token).check_authentication()
                self.cds_client = cdsapi.Client(url=CDS_API_URL,
                                                key=self.credentials.copernicus_api_token, quiet=True, debug=False,
                                                verify=True, timeout=60)
            self.copernicus_authenticated = True
            return self.cds_client
        except Exception as exc:
            raise authentication_failure(exc, 'COPERNICUS') from None

    def authenticate_all(self, require_asf=False):
        self.reauthenticate_nasa(require_asf=require_asf)
        self.reauthenticate_copernicus()
        return self

    def is_authenticated(self):
        return self.nasa_authenticated and self.copernicus_authenticated

    def get_cds_client(self):
        if not self.copernicus_authenticated or self.cds_client is None:
            raise AuthenticationError('CDS session unavailable', 'COPERNICUS')
        return self.cds_client

    def get_asf_session(self):
        if self.asf_session is None:
            raise AuthenticationError('ASF session unavailable', 'NASA')
        return self.asf_session

    def reauthenticate_nasa(self, require_asf=False):
        def operation():
            self.authenticate_nasa()
            if require_asf:
                self.authenticate_asf()
        self._retry(operation)
        return self.nasa_auth

    def reauthenticate_copernicus(self):
        self._retry(self.authenticate_copernicus)
        return self.cds_client

    @staticmethod
    def _retry(operation):
        for attempt in range(MAX_REAUTHENTICATION_ATTEMPTS):
            try:
                return operation()
            except CredentialsRequiredError:
                raise
            except AuthenticationError:
                if attempt + 1 == MAX_REAUTHENTICATION_ATTEMPTS:
                    raise
                time.sleep(RETRY_DELAY_SECONDS)

    @contextmanager
    def acquisition_environment(self, provider):
        if provider == 'COPERNICUS':
            self.get_cds_client()
            # Original ERA5 downloader constructs cdsapi.Client() itself.
            values = {'CDSAPI_URL': CDS_API_URL, 'CDSAPI_KEY': self.credentials.copernicus_api_token}
        elif provider == 'NASA':
            if not self.nasa_authenticated:
                raise AuthenticationError('NASA session unavailable', 'NASA')
            token = (self.nasa_auth.token or {}).get('access_token')
            if not isinstance(token, str) or not token:
                raise AuthenticationError('NASA token unavailable', 'NASA')
            # burst2safe 2.0.3 prefers this token and does not append .netrc.
            values = {'EARTHDATA_TOKEN': token, 'EARTHDATA_USERNAME': None, 'EARTHDATA_PASSWORD': None}
        else:
            raise ValueError('Unknown provider')
        with temporary_environment(values):
            yield

    def close_asf_session(self):
        if self.asf_session is not None:
            try:
                self.asf_session.close()
            finally:
                self.asf_session = None

    def close(self):
        try:
            self.close_asf_session()
        finally:
            if self.nasa_auth is not None:
                self.nasa_auth.authenticated = False
                self.nasa_auth.token = None
                self.nasa_auth.username = None
                self.nasa_auth.password = None
            self.nasa_auth = self.cds_client = None
            self.nasa_authenticated = self.copernicus_authenticated = False
            self.credentials.clear()


def authenticate(credentials, require_asf=False):
    if not isinstance(credentials, Credentials) or not credentials.is_complete():
        raise CredentialsRequiredError('NASA and Copernicus credentials required')
    session = AuthenticationSession(credentials)
    try:
        return session.authenticate_all(require_asf=require_asf)
    except BaseException:
        session.close()
        raise


def execute_authenticated_acquisition(credentials, provider, operation):
    """One shared budget of three provider attempts per Java acquisition call.

    Initial verification retains its existing separate retry policy. Here each
    attempt authenticates once, then performs the acquisition with that session.
    Java can retry a failed invocation with the same job-owned credentials.
    """
    session = AuthenticationSession(credentials)
    try:
        if provider == 'NASA':
            login = session.authenticate_nasa
        elif provider == 'COPERNICUS':
            login = session.authenticate_copernicus
        else:
            raise ValueError('Unknown provider')

        for attempt in range(MAX_REAUTHENTICATION_ATTEMPTS):
            try:
                # Do not call reauthenticate_* here: that would nest another
                # three-attempt loop inside this shared three-attempt budget.
                login()
            except CredentialsRequiredError:
                # A rejected fresh login or missing credentials needs user action.
                raise
            except AuthenticationError as exc:
                if exc.reason not in _AUTHENTICATION_RETRY_REASONS:
                    raise
                if attempt + 1 == MAX_REAUTHENTICATION_ATTEMPTS:
                    raise
                time.sleep(RETRY_DELAY_SECONDS)
                continue

            try:
                with session.acquisition_environment(provider):
                    return operation()
            except CredentialsRequiredError:
                raise
            except AuthenticationError as exc:
                if exc.reason not in _AUTHENTICATION_RETRY_REASONS:
                    raise
                failure = exc
            except Exception as exc:
                failure = authentication_failure(exc, provider)
                if isinstance(failure, CredentialsRequiredError):
                    # HTTP 401 after successful login can mean an expired access
                    # token. It is not proof that the original credentials are bad.
                    # Preserve HTTP status and allow reauthentication.
                    failure = AuthenticationError(
                        'Provider acquisition authorization not confirmed',
                        provider, 'UNCONFIRMED', failure.http_status)
                elif failure.reason not in _NETWORK_RETRY_REASONS:
                    # Do not turn file, geometry, scientific or other unrelated
                    # acquisition errors into authentication failures.
                    raise

            if attempt + 1 == MAX_REAUTHENTICATION_ATTEMPTS:
                # Keep the actual reason and HTTP status for the Java retry logic.
                raise failure from None
            time.sleep(RETRY_DELAY_SECONDS)
    finally:
        # Only the Python invocation's private copy is cleared. The management
        # service owns the credentials for the complete job.
        session.close()
