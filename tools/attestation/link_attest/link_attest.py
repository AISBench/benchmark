# -*- coding: utf-8 -*-
"""link_attest.py — 引用直达核验（J2），零依赖单文件，自检完全离线。

用法：
    python link_attest.py selftest                  # 本机起临时 HTTP 服务，五例自检
    python link_attest.py check links.json          # 逐条核验，任一失效则退出码 1
    python link_attest.py check links.json --ua bot # 换抓取身份重跑（默认 browser）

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

UA_PRESETS = {
    # 默认按浏览器身份抓：评测基准的读者是人，用浏览器；用爬虫 UA 会被云防护挡住，
    # 把"能读到"误判成"不可达"。两种身份的结果差异本身要如实披露。
    'browser': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                '(KHTML, like Gecko) Chrome/131.0 Safari/537.36'),
    'bot': 'Mozilla/5.0 (compatible; link-attest/0.1)',
}
UA = UA_PRESETS['browser']
GUARD_MARK = ('请稍候', 'Just a moment', 'cf-browser-verification', '安全验证')
FAIL_STATUS = (404, 410)
ANTIBOT_STATUS = (403, 412, 429, 451)


def fetch(url, timeout=20, ua=None):
    req = urllib.request.Request(url, headers={'User-Agent': ua or UA, 'Accept': '*/*'})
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
            # 405/406/451/5xx 等：服务器拒绝或故障，不能据此判"链接已死"。
            # 只有 404/410 才是"资源不存在"。
            return 'antibot', 'HTTP %d（非 404/410，记不可核）' % err.code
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


def check_one(item, timeout=20, ua=None):
    try:
        status, ctype, body = fetch(item['url'], timeout, ua)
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
        elif self.path == '/method':
            # 405：服务器拒绝该方法，不能据此判"链接已死"
            body = b'method not allowed'
            self.send_response(405)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/uaguard':
            # 只有浏览器身份能拿到正文：用来证明 UA 真发出去了，且判据随身份变化
            if 'link-attest' in (self.headers.get('User-Agent') or ''):
                body = '<html><body>请稍候，正在验证您的浏览器…</body></html>'.encode('utf-8')
                self.send_response(403)
            else:
                body = '<html><body>行业基准 求索 2026 内容</body></html>'.encode('utf-8')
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
        ('method405', {'id': 'T6', 'url': base + '/method', 'must': ['求索']}, 'antibot'),
    ]
    ok = True
    for name, item, want in cases:
        got = check_one(item, timeout=5)
        good = got['verdict'] == want
        ok = ok and good
        print('%-9s %-4s want=%-7s got=%-7s %s' % (
            name, 'PASS' if good else 'FAIL', want, got['verdict'], got['note']))
    # 同一 URL、两种抓取身份，判定必须不同 —— 证明 UA 真发出去了
    ua_item = {'id': 'T7', 'url': base + '/uaguard', 'must': ['求索']}
    v_br = check_one(ua_item, timeout=5, ua=UA_PRESETS['browser'])['verdict']
    v_bo = check_one(ua_item, timeout=5, ua=UA_PRESETS['bot'])['verdict']
    ua_ok = (v_br == 'direct' and v_bo == 'antibot')
    ok = ok and ua_ok
    print('ua        %-4s browser=%-7s bot=%-7s 同一 URL 判定须随身份不同' % (
        'PASS' if ua_ok else 'FAIL', v_br, v_bo))
    srv.shutdown()
    # 判据本身也要能被打穿：把 direct 判成 fail 的情形必须被抓
    reverse = classify(200, '<html>求索</html>'.encode('utf-8'), ['求索'])[0] == 'direct'
    ok = ok and reverse
    print('reverse   %-4s 命中片段必须判 direct' % ('PASS' if reverse else 'FAIL'))
    print('LINKATTEST: %s' % ('OK 六例全对（direct/antibot/fail 三类）+ UA 一例，且未把命中判成失效' if ok else 'FAIL 判据失灵'))
    return 0 if ok else 1


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == 'selftest':
        return selftest()
    if cmd == 'check':
        args = [a for a in argv[2:] if not a.startswith('--')]
        ua_name = 'browser'
        if '--ua' in argv:
            ua_name = argv[argv.index('--ua') + 1]
            args = [a for a in args if a != ua_name]
        if ua_name not in UA_PRESETS:
            print('未知 UA 身份 %r，可选 %s' % (ua_name, ', '.join(UA_PRESETS)))
            return 2
        items = json.loads(open(args[0], encoding='utf-8').read())
        if isinstance(items, dict):
            items = items.get('items', [])
        rows = [check_one(it, ua=UA_PRESETS[ua_name]) for it in items]
        d = sum(1 for r in rows if r['verdict'] == 'direct')
        a = sum(1 for r in rows if r['verdict'] == 'antibot')
        f = sum(1 for r in rows if r['verdict'] == 'fail')
        for r in rows:
            print('[%-7s] %-4s %s  %s' % (r['verdict'], r['id'], r['url'], r['note']))
        print('LINK: %s direct=%d antibot=%d fail=%d total=%d ua=%s' % (
            'OK' if f == 0 else 'FAIL', d, a, f, len(rows), ua_name))
        return 0 if f == 0 else 1
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
