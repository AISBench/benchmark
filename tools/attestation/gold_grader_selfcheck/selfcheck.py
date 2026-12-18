# -*- coding: utf-8 -*-
"""gold-vs-grader 自检：把 gold 当 candidate 交给判分器，通过率应为 100%。

判分器对 gold 的形态假设一旦出错（截断、强制单位、强制选项集合），
gold 自己就过不了自己的判分器——这是基准里最常见的隐性缺陷。

用法：
    python selfcheck.py cases.jsonl         # 负控：应 FAIL
    python selfcheck.py cases_clean.jsonl   # 正控：应 PASS
退出码：0=全部通过；1=存在判分器缺陷
"""
import json
import re
import sys
from pathlib import Path

UNIT = {'千瓦': 1.0, 'kw': 1.0, '万千瓦': 1e4, '兆瓦': 1e3, 'mw': 1e3, '瓦': 1e-3, 'w': 1e-3}
CHOICES = {'A', 'B', 'C', 'D'}
MAX_LEN = 20


def norm(s):
    s = re.sub(r'\s+', '', s)
    s = re.sub(r'[，。、；：？！,.;:?!（）()【】\[\]“”"\'‘’]', '', s)
    return s.lower()


def split_qty(s):
    """返回 (数值, 单位文本)；无数字返回 (None, '')。"""
    m = re.search(r'(\d+(?:\.\d+)?)', s)
    if not m:
        return None, ''
    return float(m.group(1)), s[m.end():].strip()


def parse_qty(s):
    val, rest = split_qty(s)
    if val is None:
        return None
    if not rest:
        return val  # 无量纲，按纯数值处理
    for u, k in UNIT.items():
        if rest.startswith(u):
            return val * k
    return None


def has_unit(s):
    _, rest = split_qty(s)
    return any(rest.startswith(u) for u in UNIT)


def check(kind, gold):
    """返回 (是否通过, 原因)。candidate 恒等于 gold。"""
    if kind == 'exact':
        return True, ''
    if kind == 'norm':
        return bool(norm(gold)), '归一化后为空'
    # 以下为“对 gold 形态有强假设”的判分器，正是真实缺陷来源
    if kind == 'exact_truncate':
        if len(gold) > MAX_LEN:
            return False, f'gold 长 {len(gold)} > 截断阈值 {MAX_LEN}，判分时被截断'
        return True, ''
    if kind == 'numeric_require_unit':
        if not has_unit(gold):
            return False, 'gold 无可识别单位，强制单位解析直接失败'
        return True, ''
    if kind == 'numeric':
        if parse_qty(gold) is None:
            return False, 'gold 无法解析为数值'
        return True, ''
    if kind == 'choice_set':
        if gold.strip().upper() not in CHOICES:
            return False, f'gold {gold!r} 不在合法选项集合 A/B/C/D'
        return True, ''
    if kind == 'choice':
        return bool(gold.strip().rstrip('.').rstrip('、').upper()), '选项为空'
    raise ValueError(f'unknown grader: {kind}')


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else 'cases.jsonl')
    cases = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    fails = []
    for c in cases:
        ok, why = check(c['grader'], c['gold'])
        if not ok:
            fails.append((c, why))
        print(f"{'OK  ' if ok else 'FAIL'} {c['id']:<4} {c['grader']:<22} {c['gold']!r}")
    total = len(cases)
    if fails:
        print(f'\n判分器缺陷清单（{len(fails)}/{total}）：')
        for c, why in fails:
            print(f"  - {c['id']}: {why}")
        # D14: this line used to print (total - len(fails)), i.e. the PASS count,
        # next to the word FAIL. The per-case lines above showed 4 failures while the
        # summary claimed 6/10 - caught by a second-vendor external review, not by us.
        print(f'SELFCHECK: FAIL {len(fails)}/{total}')
        return 1
    print(f'SELFCHECK: PASS {total}/{total}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
