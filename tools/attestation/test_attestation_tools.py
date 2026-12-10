import subprocess, sys, pathlib
HERE = pathlib.Path(__file__).parent
def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True)
def test_result_attest_selftest():
    r = run("result_attest/attest.py", "selftest")
    assert r.returncode == 0, r.stdout + r.stderr
def test_link_attest_selftest():
    r = run("link_attest/link_attest.py", "selftest")
    assert r.returncode == 0, r.stdout + r.stderr
def test_gold_grader_selfcheck_clean():
    r = run("gold_grader_selfcheck/selfcheck.py", str(HERE / "gold_grader_selfcheck" / "cases_clean.jsonl"))
    assert r.returncode == 0, r.stdout + r.stderr

if __name__ == '__main__':
    # 直接 `python test_attestation_tools.py` 时也要真的跑一遍：
    # 没有这一段，pytest 风格的文件会被解释器执行成"零个测试、退出 0"，
    # 看起来通过，实际什么都没验。
    import traceback
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS  {name}')
        except Exception:
            failed += 1
            print(f'FAIL  {name}')
            traceback.print_exc()
    print(f'\nTESTS: {len(tests) - failed}/{len(tests)} passed')
    sys.exit(0 if failed == 0 else 1)