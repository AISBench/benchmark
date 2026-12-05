# -*- coding: utf-8 -*-
"""verify_claims.py —— 数字主张核验（外人复跑版）

对应建议稿 J3/J6 里最难的一类：**没有加引号的数字**。
"某规则是 28 天""某文写了 196 条""某基准评了 24 个"——这些不是引文，读者连"该去哪儿找"都不知道。

CLAIMS.json 给每一条都写了：主张、源、源文本里的字面句、以及它在材料里以什么措辞出现。
这个工具做两件事：
  1. 取 source，在正文里逐字找 evidence（缺省时只标 unverifiable，不假装核过）；
  2. 给 --pack 目录时，再确认 pack_pattern 确实出现在材料里（防"改了措辞没回头核"）。

零依赖：标准库 only。PDF 出处若装了 pypdf 自动抽文本，没装则标 SKIP。

用法：
    python verify_claims.py                      # 只核源（evidence 是否在出处里）
    python verify_claims.py --pack ../           # 同时确认主张仍在材料里
    python verify_claims.py --json out.json --only N05

退出码：0 = 没有 NOTFOUND / PACKMISS；1 = 有。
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
    'browser': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    'bot': 'Mozilla/5.0 (compatible; verify-claims/0.1)',
}
LIG = {'\ufb01': 'fi', '\ufb02': 'fl', '\ufb00': 'ff', '\ufb03': 'ffi', '\ufb04': 'ffl'}
DROP = '"\'“”‘’—－-‒– \u3000\t\n\r*`'   # 空白必须一并去掉：PDF 断行常落在一句中间（"averaged\nover"）


def norm(s):
    for k, v in LIG.items():
        s = s.replace(k, v)
    s = re.sub(r'<[^>]+>', ' ', s)
    return ''.join(ch for ch in s if ch not in DROP)


def strip_pdf_line_numbers(text):
    """PDF 抽文本会把版面行号粘在行尾。逐行剥掉行尾 1-4 位数字；只在直接匹配失败后使用。"""
    return '\n'.join(re.sub(r'(?<=[A-Za-z\u4e00-\u9fff\)])\.?\s*\d{1,4}\s*$', ' ', ln)
                     for ln in text.splitlines())


def contains(text, snippet):
    s = norm(snippet)
    if s and s in norm(text):
        return True
    if s and re.search(r'[\u4e00-\u9fff]', snippet):
        strip = lambda x: re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]', '', x)
        if strip(s) in strip(norm(text)):
            return True
    if s and s in norm(strip_pdf_line_numbers(text)):
        return True
    return False


def fetch(url, ua, timeout=15, retries=1, backoff=3.0):
    """单条默认 15 秒、最多重试 1 次：被墙的站点会在 30 秒左右判 UNREACHABLE，
    而不是让人对着空白终端等十几分钟。慢网可用 --timeout 放宽。"""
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


def pdf_text(body, max_pages=40):
    try:
        import io
        from pypdf import PdfReader
        return '\n'.join((p.extract_text() or '') for p in PdfReader(io.BytesIO(body)).pages[:max_pages])
    except Exception:
        return ''


def decode(body):
    for enc in ('utf-8', 'gb18030'):
        try:
            return body.decode(enc)
        except Exception:
            continue
    return body.decode('utf-8', 'replace')


def pack_text(root):
    root = Path(root)
    parts = []
    for f in root.rglob('*.md'):
        if f.name.startswith('_'):
            continue
        parts.append(f.read_text(encoding='utf-8', errors='replace'))
    return '\n'.join(parts)


def check_claim(c, ua, blob=None, timeout=30.0):
    row = {'id': c['id'], 'status': c['status'], 'source': c.get('source', '')}
    # 1) 材料里的措辞还在不在
    if blob is not None:
        pat = c.get('pack_pattern')
        row['pack'] = ('PACKHIT' if pat and re.search(pat, blob) else 'PACKMISS') if pat else 'PACKNA'
    # 2) unverifiable 的不得带 evidence，必须写 why
    if c['status'] == 'unverifiable':
        row['result'] = 'UNVERIFIED'
        row['note'] = (c.get('why') or '（缺 why）')[:58]
        return row
    ev = (c.get('evidence') or '').strip()
    if not ev:
        row['result'] = 'NOTFOUND'
        row['note'] = 'status=verified 但没写 evidence（等于自称核过）'
        return row
    try:
        st, ct, body = fetch(row['source'], ua, timeout=timeout)
    except Exception as e:
        row['result'] = 'UNREACHABLE'
        row['note'] = f'{type(e).__name__}: {getattr(e, "reason", e)}'[:50]
        return row
    text = decode(body)
    if body[:4] == b'%PDF' or 'pdf' in ct.lower():
        t = pdf_text(body)
        if not t:
            row['result'] = 'SKIP'
            row['note'] = 'PDF 抽不出文本（未装 pypdf），未核'
            return row
        text = t
    row['result'] = 'SOURCED' if contains(text, ev) else 'NOTFOUND'
    row['note'] = f'HTTP {st} / {len(body)} B'
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', metavar='DIR', help='材料所在目录（含 .md）；给了就同时查 pack_pattern')
    ap.add_argument('--json', metavar='OUT')
    ap.add_argument('--only')
    ap.add_argument('--ua', default='browser', choices=['browser', 'bot'])
    ap.add_argument('--timeout', type=float, default=30.0, help='单条请求超时秒数（默认 15；慢网可放大）')
    a = ap.parse_args()

    data = json.loads((HERE / 'CLAIMS.json').read_text(encoding='utf-8'))
    items = [c for c in data['claims'] if not a.only or c['id'] == a.only]
    blob = pack_text(a.pack) if a.pack else None
    print(f'# 核对 {len(items)} 条；单条超时 {a.timeout:g}s、重试 1 次；逐条实时打印，'
          f'取不到的站点会显示 UNREACHABLE（不等于主张有错）', flush=True)
    rows = []
    for c in items:
        r = check_claim(c, a.ua, blob, timeout=a.timeout)
        rows.append(r)
        print(f'{r["id"]:4s} {r["result"]:11s} {r.get("pack", ""):8s} {r["note"][:52]}', flush=True)
    cnt = lambda k: sum(1 for r in rows if r['result'] == k)
    pm = sum(1 for r in rows if r.get('pack') == 'PACKMISS')
    print(f'\nCLAIMS: SOURCED={cnt("SOURCED")} UNVERIFIED={cnt("UNVERIFIED")} NOTFOUND={cnt("NOTFOUND")} '
          f'UNREACHABLE={cnt("UNREACHABLE")} SKIP={cnt("SKIP")} PACKMISS={pm} total={len(rows)}')
    print('判定规则：SOURCED=evidence 字面在 source 正文中命中；NOTFOUND=取到正文但无此说（主张不成立）；'
          'UNVERIFIED=明确声明核不到（看 why）；UNREACHABLE/SKIP=没核成，不等于主张有错；PACKMISS=材料里已无此措辞，台账过期。')

    if a.json:
        Path(a.json).write_text(json.dumps({'ua': a.ua, 'rows': rows}, ensure_ascii=False, indent=1), encoding='utf-8')
    bad = cnt('NOTFOUND') + pm
    sys.exit(0 if bad == 0 else 1)


if __name__ == '__main__':
    main()
