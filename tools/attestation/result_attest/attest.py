# -*- coding: utf-8 -*-
"""attest.py — 评测结果的提交侧自证（封存 + 回执 + 校验），零依赖单文件。

对应《评测提交与复核规范（建议稿）》的 J1（包完整性）与 J3（证据件齐备）。

用法：
    python attest.py seal   <结果目录> --out receipt.json   # 生成回执
    python attest.py verify <结果目录> <receipt.json>        # 校验，不一致退出码 1
    python attest.py selftest                                # 内置负控，ATST 自检

回执只存指纹（逐文件 sha256 + 清单根），不存原始权重、不存样本内容。
清单根 = sha256( 按相对路径排序后的 "相对路径:sha256\\n" 拼接 )，
因此改任意一个字节、增删任意一个文件，根都会变。
"""
import hashlib
import io
import json
import os
import sys
import tempfile
import time

TOOL = 'attest.py'
VERSION = '0.1'
SKIP = {'.git', '__pycache__', '.DS_Store'}


def walk(root):
    out = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for fn in files:
            if fn in SKIP:
                continue
            p = os.path.join(base, fn)
            rel = os.path.relpath(p, root).replace('\\', '/')
            out.append((rel, p))
    return sorted(out)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def root_of(files):
    lines = ''.join('%s:%s\n' % (rel, dig) for rel, dig in sorted(files.items()))
    return hashlib.sha256(lines.encode('utf-8')).hexdigest()


def seal(root, out_path, note=''):
    pairs = walk(root)
    files = {rel: sha256_file(p) for rel, p in pairs}
    rec = {
        'tool': TOOL, 'version': VERSION,
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'root': os.path.abspath(root),
        'file_count': len(files),
        'total_bytes': sum(os.path.getsize(p) for _, p in pairs),
        'manifest_root': root_of(files),
        'files': files,
        'note': note or '仅存指纹，不含样本内容与权重。',
    }
    with io.open(out_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, indent=1))
    return rec


def verify(root, receipt_path):
    rec = json.loads(io.open(receipt_path, encoding='utf-8').read())
    want = rec['files']
    got = {rel: sha256_file(p) for rel, p in walk(root)}
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    changed = sorted(k for k in set(want) & set(got) if want[k] != got[k])
    root_ok = root_of(got) == rec['manifest_root']
    declared_ok = (rec.get('file_count') == len(got)
                   and rec.get('total_bytes') == sum(os.path.getsize(p) for _, p in walk(root))
                   and isinstance(rec.get('root'), str) and bool(rec.get('root'))
                   and isinstance(rec.get('created_at'), str) and bool(rec.get('created_at')))
    return {'ok': not (missing or extra or changed) and root_ok and declared_ok,
            'declared_fields_match': declared_ok,
            'manifest_root_match': root_ok,
            'missing': missing, 'extra': extra, 'changed': changed,
            'declared': rec['manifest_root'], 'actual': root_of(got)}


def selftest():
    """内置负控：正常包必须 PASS；改一字节、删一文件必须双双 FAIL。"""
    results = []
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, 'results')
        os.makedirs(d)
        for i in range(3):
            io.open(os.path.join(d, 'case%d.json' % i), 'w', encoding='utf-8').write(
                json.dumps({'id': i, 'score': i * 10}, ensure_ascii=False))
        rp = os.path.join(td, 'receipt.json')
        seal(d, rp)
        v1 = verify(d, rp)
        results.append(('clean', v1['ok'], 'x'))

        # 攻击 1：改一个字节
        p0 = os.path.join(d, 'case0.json')
        data = io.open(p0, 'rb').read()
        io.open(p0, 'wb').write(data.replace(b'"score": 0', b'"score": 1'))
        v2 = verify(d, rp)
        results.append(('tamper', not v2['ok'], 'changed=%s' % (v2['changed'][:1])))

        # 复原后攻击 2：删一个文件
        io.open(p0, 'wb').write(data)
        os.remove(os.path.join(d, 'case2.json'))
        v3 = verify(d, rp)
        results.append(('delete', not v3['ok'], 'missing=%s' % (v3['missing'][:1])))

    ok = all(passed for _, passed, _ in results)
    for name, passed, extra in results:
        print('%-8s %s %s' % (name, 'PASS' if passed else 'FAIL', extra))
    print('ATTEST: %s' % ('OK 正常包通过、篡改与删除均被抓' if ok else 'FAIL 判据失灵'))
    return 0 if ok else 1


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == 'selftest':
        return selftest()
    if cmd == 'seal':
        root = argv[2]
        out = argv[argv.index('--out') + 1] if '--out' in argv else 'receipt.json'
        rec = seal(root, out)
        print('files=%d bytes=%d' % (rec['file_count'], rec['total_bytes']))
        print('manifest_root=%s' % rec['manifest_root'])
        print('RECEIPT written: %s' % out)
        return 0
    if cmd == 'verify':
        root, rp = argv[2], argv[3]
        v = verify(root, rp)
        if v['ok']:
            print('VERIFY: PASS 清单根一致 %s' % v['actual'][:16])
            return 0
        print('VERIFY: FAIL 根一致=%s 缺%d 多%d 改%d' % (
            v['manifest_root_match'], len(v['missing']), len(v['extra']), len(v['changed'])))
        for k in ('missing', 'extra', 'changed'):
            if v[k]:
                print('  %s: %s' % (k, ', '.join(v[k][:5])))
        return 1
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
