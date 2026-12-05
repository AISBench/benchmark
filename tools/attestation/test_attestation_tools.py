import subprocess, sys, pathlib
HERE = pathlib.Path(__file__).parent
def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True)
def test_result_attest_selftest():
    r = run("result_attest.py", "--selftest")
    assert r.returncode == 0, r.stdout + r.stderr
def test_link_attest_selftest():
    r = run("link_attest.py", "--selftest")
    assert r.returncode == 0, r.stdout + r.stderr
def test_gold_grader_selfcheck_clean():
    r = run("gold_grader_selfcheck.py", "--cases", str(HERE / "cases_clean.jsonl"))
    assert r.returncode == 0, r.stdout + r.stderr
