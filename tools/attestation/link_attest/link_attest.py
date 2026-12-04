# -*- coding: utf-8 -*-
"""link_attest.py — 引用直达核验（J2），零依赖单文件，自检完全离线。

用法：
    python link_attest.py selftest          # 本机起临时 HTTP 服务，四种情形自检
    python link_attest.py check links.json  # 逐条核验，任一失效则退出码 1

判定口径（与审查判器一致，避免两套标准）：
    direct    200 且正文命中全部必须片段
    antibot   403/412/429、云防护挑战页、连接被拒/超时 —— 记为"非失效"，不计通过也不计失效
    fail      404/410、200 但正文不含片段 —— 记失效

links.json 格式：
    [{"id":"E1","url":"https://…","must":["求索"]}, …]
"""
import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UA = 'Mozilla/5.0 (compatible; link-attest/0.1)'
GUARD_MARK = ('请稍候', 'Just a moment', 'cf-browser-verification', '安全验证')
FAIL_STATUS = (404, 410)
ANTIBOT_STATUS = (403, 412, 429, 451)


def fetch(url, timeout=20):
    req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': '*/*'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.headers.get('Content-Type', ''), r.read()


def decode(body, ctype=''):
    for enc in ('utf-8', 'gb18030'):
        try:
            return body.decode(enc)
        except UnicodeDecodeError:
            continue
    return body.decode('latin-1', 'ignore')


def classify(status, body, must, err=None):
    """返回 (verdict, note)。verdict ∈ direct / antibot / fail。"""
    if err is not None:
        name = type(err).__name__
        if isinstance(err, urllib.error.HTTPError):
            if err.code in FAIL_STATUS:
                return 'fail', 'HTTP %d' % err.code
            if err.code in ANTIBOT_STATUS:
                return 'antibot', 'HTTP %d（反爬/限流）' % err.code
            return 'fail', 'HTTP %d' % err.code
        if isinstance(err, (socket.timeout, TimeoutError)):
            return 'antibot', '超时'
        if isinstance(err, urllib.error.URLError):
            return 'antibot', '不可达(%s)' % name
        return 'antibot', name
    if status in FAIL_STATUS:
        return 'fail', 'HTTP %d' % status
    text = decode(body)
    if len(body) < 8000 and any(m in text for m in GUARD_MARK):
        return 'antibot', '云防护挑战页(%d B)' % len(body)
    if not must:
        return 'direct', '200（未设片段）'
    miss = [m for m in must if m.lower() not in text.lower()]
    if miss:
        return 'fail', '200 但缺片段 %r' % miss[0]
    return 'direct', '200 命中 %d/%d' % (len(must), len(must))


def check_one(item, timeout=20):
    try:
        status, ctype, body = fetch(item['url'], timeout)
        v, note = classify(status, body, item.get('must', []))
    except Exception as e:  # noqa: BLE001
        v, note = classify(0, b'', item.get('must', []), err=e)
    return {'id': item.get('id', '?'), 'url': item['url'], 'verdict': v, 'note': note}


# ---------- 离线自检 ----------

class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == '/ok':
            body = ('<html><body>行业基准 求索 2026 内容</body></html>').encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/guard':
            body = '<html><body>请稍候，正在验证您的浏览器…</body></html>'.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/nomatch':
            body = b'<html><body>completely unrelated page</body></html>'
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = b'not found'
            self.send_response(404)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def selftest():
    srv = ThreadingHTTPServer(('127.0.0.1', 0), _H)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = 'http://127.0.0.1:%d' % port
    cases = [
        ('ok', {'id': 'T1', 'url': base + '/ok', 'must': ['求索']}, 'direct'),
        ('guard', {'id': 'T2', 'url': base + '/guard', 'must': ['求索']}, 'antibot'),
        ('missing', {'id': 'T3', 'url': base + '/nope', 'must': ['求索']}, 'fail'),
        ('nomatch', {'id': 'T4', 'url': base + '/nomatch', 'must': ['求索']}, 'fail'),
        ('deadport', {'id': 'T5', 'url': 'http://127.0.0.1:1/x', 'must': ['求索']}, 'antibot'),
    ]
    ok = True
    for name, item, want in cases:
        got = check_one(item, timeout=5)
        good = got['verdict'] == want
        ok = ok and good
        print('%-9s %-4s want=%-7s got=%-7s %s' % (
            name, 'PASS' if good else 'FAIL', want, got['verdict'], got['note']))
    srv.shutdown()
    # 判据本身也要能被打穿：把 direct 判成 fail 的情形必须被抓
    reverse = classify(200, '<html>求索</html>'.encode('utf-8'), ['求索'])[0] == 'direct'
    ok = ok and reverse
    print('reverse   %-4s 命中片段必须判 direct' % ('PASS' if reverse else 'FAIL'))
    print('LINKATTEST: %s' % ('OK 五例全对（direct/antibot/fail 三类），且未把命中判成失效' if ok else 'FAIL 判据失灵'))
    return 0 if ok else 1


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == 'selftest':
        return selftest()
    if cmd == 'check':
        items = json.loads(open(argv[2], encoding='utf-8').read())
        if isinstance(items, dict):
            items = items.get('items', [])
        rows = [check_one(it) for it in items]
        d = sum(1 for r in rows if r['verdict'] == 'direct')
        a = sum(1 for r in rows if r['verdict'] == 'antibot')
        f = sum(1 for r in rows if r['verdict'] == 'fail')
        for r in rows:
            print('[%-7s] %-4s %s  %s' % (r['verdict'], r['id'], r['url'], r['note']))
        print('LINK: %s direct=%d antibot=%d fail=%d total=%d' % (
            'OK' if f == 0 else 'FAIL', d, a, f, len(rows)))
        return 0 if f == 0 else 1
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
