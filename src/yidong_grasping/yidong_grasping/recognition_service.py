"""Read optional local recognition reports."""
import json
from urllib.request import ProxyHandler, build_opener

DISPLAY = 'http://127.0.0.1:18766'
LOCAL_HTTP = build_opener(ProxyHandler({}))


def read_api(url, timeout=.5):
    with LOCAL_HTTP.open(url, timeout=timeout) as response:
        return json.load(response)
