from urllib.parse import parse_qsl, urlsplit

import pytest

from videocaptioner.core.source_url import clean_public_url

_PRIVATE_QUERY_KEYS = [
    'SESSDATA',
    'bili_jct',
    'DedeUserID',
    'phpsessid',
    'jwt',
    'bearer',
    'pass',
    'pwd',
    'passphrase',
    'authkey',
    'accesskey',
    *(f'x.{token}' for token in ('sig', 'auth', 'signature', 'key', 'pass', 'pwd')),
    *(f'x{sep}{token}{sep}y' for sep, token in (('-', 'auth'), ('_', 'sig'), ('.', 'signature'))),
]


@pytest.mark.parametrize('key', _PRIVATE_QUERY_KEYS)
def test_private_query_keys_are_removed(key):
    cleaned = clean_public_url(f'https://user:pass@example.com/watch?v=1&{key}=private#fragment')
    assert cleaned == 'https://example.com/watch?v=1'


@pytest.mark.parametrize('url', [
    'user:pass@example.com/watch?v=1', 'file:///example/watch', 'https://user:pass@',
    'https://[bad', 'https:///watch', 'example.com/watch',
])
def test_invalid_public_web_urls_are_rejected(url):
    assert clean_public_url(url) == ''


@pytest.mark.parametrize('strip_tracking', [False, True])
def test_tracking_cleanup_is_opt_in(strip_tracking):
    cleaned = clean_public_url(
        'https://example.com/watch?v=1&t=10&si=track&utm_source=track&author=public&design=public',
        strip_tracking=strip_tracking,
    )
    expected = {'v': '1', 'author': 'public', 'design': 'public'}
    if not strip_tracking:
        expected.update(t='10', si='track', utm_source='track')
    assert dict(parse_qsl(urlsplit(cleaned).query)) == expected
