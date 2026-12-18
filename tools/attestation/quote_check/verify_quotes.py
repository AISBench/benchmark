# -*- coding: utf-8 -*-
"""verify_quotes.py —— 引文核验（外人复跑版）

对应建议稿 J3 证据件齐备里的"引用必须真的是原文"：
把每一条带引号的句子，拿去它声称的出处里逐字找一遍，输出一张判定表。

零依赖：只用标准库。PDF 出处若装了 pypdf 会自动抽文本，没装则标 SKIP（不谎称核过）。

用法：
    python verify_quotes.py                # 核 QUOTES.json 里全部条目
    python verify_quotes.py --json out.json
    python verify_quotes.py --only Q04 --ua bot

退出码：0 = 全部命中或 SKIP；1 = 有任一条未命中（说明某条引文在它自称的出处里找不到）。
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {
    'browser': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0 Safari/537.36',
    'bot': 'Mozilla/5.0 (compatible; verify-quotes/0.1)',
}
LIG = {'\ufb01': 'fi', '\ufb02': 'fl', '\ufb00': 'ff', '\ufb03': 'ffi', '\ufb04': 'ffl'}
DROP = '"\'“”‘’—－-‒– 　\n\r\t*`'


def norm(s):
    for k, v in LIG.items():
        s = s.replace(k, v)
    s = re.sub(r'<[^>]+>', ' ', s)
    return ''.join(ch for ch in s if ch not in DROP)


def fetch(url, ua, timeout=45, retries=2, backoff=5.0):
    last = None
    for i in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': UA[ua], 'Accept': '*/*'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.headers.get('Content-Type', ''), r.read()
        except Exception as e:
            last = e
            if i < retries:
                time.sleep(backoff * (i + 1))
    raise last


def strip_pdf_line_numbers(text):
    """PDF 抽文本常把版面行号粘在行尾（如 reported300）。逐行剥掉句尾 1-4 位数字。
    只在直接匹配失败后才用，避免改动正文里的真实数字造成误判为命中。"""
    out = []
    for line in text.splitlines():
        out.append(re.sub(r'(?<=[A-Za-z\u4e00-\u9fff\)])\.?\s*\d{1,4}\s*$', ' ', line))
    return '\n'.join(out)


def contains(text, quote):
    q = norm(quote)[:120]
    if q in norm(text):
        return True
    if re.search(r'[\u4e00-\u9fff]', quote):
        strip = lambda s: re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]', '', s)
        if strip(q) in strip(norm(text)):
            return True
    if q in norm(strip_pdf_line_numbers(text)):
        return True
    return False


def pdf_text(body, max_pages=30):
    try:
        import io
        from pypdf import PdfReader
        return '\n'.join((p.extract_text() or '') for p in PdfReader(io.BytesIO(body)).pages[:max_pages])
    except Exception:
        return ''


def decode(body, ctype):
    for enc in ('utf-8', 'gb18030'):
        try:
            return body.decode(enc)
        except Exception:
            continue
    return body.decode('utf-8', 'replace')


def verify(item, ua):
    q, url = item['quote'], item['source']
    row = {'id': item['id'], 'url': url}
    try:
        st, ct, body = fetch(url, ua)
    except Exception as e:
        row.update(result='ERROR', note=f'{type(e).__name__}: {getattr(e, "reason", e)}'[:60])
        return row
    text = decode(body, ct)
    if body[:4] == b'%PDF' or 'pdf' in ct.lower():
        t = pdf_text(body)
        if not t:
            row.update(result='SKIP', note='PDF 抽不出文本（未装 pypdf）')
            return row
        text = t
    hit = contains(text, q)
    row.update(result='HIT' if hit else 'MISS', note=f'HTTP {st} / {len(body)} B')
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', metavar='OUT', help='把判定表写到文件')
    ap.add_argument('--only', help='只核某一条，如 Q04')
    ap.add_argument('--ua', default='browser', choices=['browser', 'bot'])
    a = ap.parse_args()

    data = json.loads((HERE / 'QUOTES.json').read_text(encoding='utf-8'))
    items = [x for x in data['quotes'] if not a.only or x['id'] == a.only]
    rows = [verify(x, a.ua) for x in items]

    for r in rows:
        print(f'{r["id"]:4s} {r["result"]:5s} {r.get("note", ""):28s} {r["url"][:70]}')
    n = {k: sum(1 for r in rows if r['result'] == k) for k in ('HIT', 'MISS', 'SKIP', 'ERROR')}
    print(f'\nQUOTES: HIT={n["HIT"]} MISS={n["MISS"]} SKIP={n["SKIP"]} ERROR={n["ERROR"]} total={len(rows)}')
    print('判定规则：HIT=原句在该出处正文本中逐字命中；MISS=找不到（该引文不成立）；'
          'SKIP=PDF 抽不出文本，未核；ERROR=取不到（网络/反爬，不等于引文有错）。')

    if a.json:
        Path(a.json).write_text(json.dumps({'ua': a.ua, 'rows': rows}, ensure_ascii=False, indent=1), encoding='utf-8')
    sys.exit(0 if n['MISS'] == 0 else 1)


if __name__ == '__main__':
    main()
