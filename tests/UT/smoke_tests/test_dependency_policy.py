"""Offline regressions for shared smoke/UT dependencies and installation policy."""
import importlib.util
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import yaml


ROOT = Path(__file__).resolve().parents[3]
CONSTRAINTS = 'requirements/smoke-constraints.txt'
WORKFLOW = yaml.safe_load((ROOT / '.github/workflows/run-ut-on-pr-py.yml').read_text(encoding='utf-8'))
# The unit tests and their isolated environment live in core_unit_tests; prefix
# cache tests moved to their own job and keep their own environment.
JOB = WORKFLOW['jobs']['core_unit_tests']
STEPS = {step['name']: step for step in JOB['steps']}


def declarations(path, include='-r'):
    """Follow local includes, distinguishing installation from constraint inputs."""
    found = {}
    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.startswith(('-r ', '-c ')):
            option, target = line.split(maxsplit=1)
            if option == include:
                found.update(declarations(path.parent / target, include))
        else:
            req = Requirement(line)
            found[canonicalize_name(req.name)] = req
    return found


class DependencyPolicyTest(unittest.TestCase):
    def test_minimal_dependencies_have_one_shared_source(self):
        shared = ROOT / 'requirements/smoke-shared.txt'
        expected = {'pyyaml', 'psutil', 'tqdm', 'xlwt', 'flask'}
        shared_deps = declarations(shared)
        self.assertEqual(set(shared_deps), expected)
        for req in shared_deps.values():
            self.assertTrue(req.specifier, 'shared dependencies need explicit version boundaries')
        for name in ('requirements/test.txt', 'smoke_tests/requirements.txt',
                     'tools/infer_serve_simulator/requirements.txt'):
            with self.subTest(name=name):
                path = ROOT / name
                self.assertTrue(expected <= set(declarations(path)))
                direct = [canonicalize_name(Requirement(line.strip()).name)
                          for line in path.read_text(encoding='utf-8').splitlines()
                          if line.strip() and not line.lstrip().startswith(('#', '-'))]
                self.assertTrue(expected.isdisjoint(direct), 'do not duplicate shared declarations')

    def test_constraints_reuse_bfcl_pins_without_changing_runtime(self):
        constraints = declarations(ROOT / CONSTRAINTS, '-c')
        bfcl = declarations(ROOT / 'requirements/datasets/bfcl_dependencies.txt')
        for name, req in bfcl.items():
            if req.specifier:
                self.assertEqual(str(constraints[name].specifier), str(req.specifier), name)
        self.assertEqual(str(constraints['openai'].specifier), '==1.109.1')
        self.assertEqual(str(constraints['numpy'].specifier), '==1.26.4')
        # Fixed-release PyPI metadata, not a network request in the unit suite:
        # https://pypi.org/pypi/openai/1.109.1/json: jiter>=0.4,<1
        self.assertIn('0.10.0', Requirement('jiter>=0.4,<1').specifier)
        self.assertIn('0.10.0', constraints['jiter'].specifier)
        # https://pypi.org/pypi/google-genai/1.56.0/json: auth>=2.45.0,<3
        self.assertIn('2.45.0', constraints['google-auth'].specifier)
        self.assertIn('2.45.0', Requirement('google-auth>=2.45.0,<3').specifier)
        runtime = declarations(ROOT / 'requirements/runtime.txt')
        self.assertFalse(runtime['openai'].specifier)
        self.assertNotIn('smoke-constraints', (ROOT / 'requirements/runtime.txt').read_text(encoding='utf-8'))

    def test_smoke_install_resolves_bfcl_metadata_under_every_stage_constraint(self):
        spec = importlib.util.spec_from_file_location('dependency_policy_prepare',
                                                      ROOT / 'smoke_tests/scripts/prepare_env.py')
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        with mock.patch.object(prepare.subprocess, 'check_call') as check_call:
            prepare.install(ROOT)
        commands = [call.args[0] for call in check_call.call_args_list]
        self.assertEqual(len(commands), 6)
        for command in commands:
            self.assertEqual(command[:4], [prepare.sys.executable, '-m', 'pip', 'install'])
            self.assertEqual(command[command.index('-c') + 1], CONSTRAINTS)
        bfcl = next(command for command in commands if 'requirements/datasets/bfcl_dependencies.txt' in command)
        # Normal dependency resolution installs metadata-only missing requirements,
        # including pathlib, numpy==1.26.4, mpmath==1.3.0, typer and email-validator.
        self.assertNotIn('--no-deps', bfcl)
        plugin = next(command for command in commands if 'plugins/prefix_cache' in command)
        self.assertEqual(plugin[4:-2], ['-e', 'plugins/prefix_cache', '--no-deps'])

    def test_ut_installs_and_tests_share_one_isolated_python_and_constraints(self):
        # runner context is unavailable in jobs.<job_id>.env, only at step execution.
        for value in JOB['env'].values():
            self.assertNotIn('runner.', value)
        self.assertIn(CONSTRAINTS, JOB['env']['PIP_CONSTRAINT'])
        create = STEPS['Create isolated UT environment']['run']
        self.assertIn('$RUNNER_TEMP/aisbench-ut-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}', create)
        self.assertIn('UT_PYTHON="$UT_VENV/bin/python"', create)
        self.assertIn('echo "UT_VENV=$UT_VENV" >> "$GITHUB_ENV"', create)
        self.assertIn('echo "UT_PYTHON=$UT_PYTHON" >> "$GITHUB_ENV"', create)
        self.assertIn('python3 -m venv "$UT_VENV"', create)
        self.assertIn('echo "$UT_VENV/bin" >> "$GITHUB_PATH"', create)
        self.assertIn('"$UT_PYTHON" smoke_tests/scripts/prepare_env.py --check-venv', create)
        self.assertLess(list(STEPS).index('Create isolated UT environment'),
                        list(STEPS).index('Prepare - Install benchmark'))
        installs = []
        for step in JOB['steps']:
            for line in step.get('run', '').splitlines():
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                self.assertNotIn('pip3 ', line)
                if '-m pip install' in line:
                    args = shlex.split(line)
                    installs.append(args)
                    self.assertEqual(args[:4], ['$UT_PYTHON', '-m', 'pip', 'install'])
                    self.assertEqual(args[args.index('-c') + 1], CONSTRAINTS)
                if 'tests/run_tests.py' in line or ' -c "exit(' in line:
                    self.assertTrue(line.strip().startswith(('"$UT_PYTHON"', 'if "$UT_PYTHON"')))
        self.assertEqual(len(installs), 6)
        bfcl = next(args for args in installs if 'requirements/datasets/bfcl_dependencies.txt' in args)
        self.assertNotIn('--no-deps', bfcl)
        run = STEPS['Run Test']['run']
        self.assertLess(run.index('-m pip check'), run.index('tests/run_tests.py'))
        cleanup = STEPS['Remove isolated UT environment']
        self.assertEqual(cleanup['if'], 'always()')
        self.assertNotIn('uninstall', cleanup['run'])
        self.assertIn('realpath', cleanup['run'])
        self.assertIn('"$venv_dir" != "$expected"', cleanup['run'])

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
    def test_ut_bootstrap_exports_runtime_paths_before_installation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / 'bin'
            bin_dir.mkdir()
            fake_python = root / 'venv-python'
            fake_python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" > "$CHECK_LOG"\n', encoding='utf-8')
            fake_python.chmod(0o755)
            bootstrap = bin_dir / 'python3'
            bootstrap.write_text('#!/bin/sh\n[ "$1" = "-m" ] && [ "$2" = "venv" ] || exit 99\n'
                                 'mkdir -p "$3/bin"\ncp "$FAKE_PYTHON" "$3/bin/python"\n', encoding='utf-8')
            bootstrap.chmod(0o755)
            exported = root / 'github-env'
            paths = root / 'github-path'
            check_log = root / 'check-log'
            result = subprocess.run(['bash', '-e', '-c', STEPS['Create isolated UT environment']['run']],
                                    capture_output=True, text=True, timeout=10,
                                    env=dict(os.environ, RUNNER_TEMP=str(root), GITHUB_RUN_ID='101',
                                             GITHUB_RUN_ATTEMPT='2', GITHUB_ENV=str(exported),
                                             GITHUB_PATH=str(paths), FAKE_PYTHON=str(fake_python),
                                             CHECK_LOG=str(check_log),
                                             PATH=str(bin_dir) + os.pathsep + os.environ['PATH']))
            self.assertEqual(result.returncode, 0, result.stderr)
            venv = root / 'aisbench-ut-101-2'
            self.assertEqual(exported.read_text().splitlines(),
                             ['UT_VENV=' + str(venv), 'UT_PYTHON=' + str(venv / 'bin/python')])
            self.assertEqual(paths.read_text().strip(), str(venv / 'bin'))
            self.assertEqual(check_log.read_text().strip(), 'smoke_tests/scripts/prepare_env.py --check-venv')

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
    def test_cleanup_is_safe_when_creation_was_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ, RUNNER_TEMP=directory, GITHUB_RUN_ID='101', GITHUB_RUN_ATTEMPT='2')
            environment.pop('UT_VENV', None)
            result = subprocess.run(['bash', '-e', '-c', STEPS['Remove isolated UT environment']['run']],
                                    capture_output=True, text=True, env=environment, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(Path(directory).is_dir())

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
    def test_failed_pip_check_prevents_ut_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python = root / 'fake-python'
            log = root / 'calls'
            python.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALL_LOG"\n'
                              'if [ "$*" = "-m pip check" ]; then exit 23; fi\n', encoding='utf-8')
            python.chmod(0o755)
            result = subprocess.run(['bash', '-e', '-c', STEPS['Run Test']['run']],
                                    env=dict(os.environ, UT_PYTHON=str(python), CALL_LOG=str(log)),
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 23, result.stderr)
            self.assertIn('-m pip check', log.read_text(encoding='utf-8'))
            self.assertNotIn('tests/run_tests.py', log.read_text(encoding='utf-8'))

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
    def test_cleanup_removes_only_attempt_scoped_venv(self):
        for valid in (False, True):
            with self.subTest(valid=valid), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                venv = root / ('aisbench-ut-101-2' if valid else 'global-python')
                venv.mkdir()
                sentinel = venv / 'sentinel'
                sentinel.touch()
                result = subprocess.run(['bash', '-e', '-c', STEPS['Remove isolated UT environment']['run']],
                                        env=dict(os.environ, RUNNER_TEMP=str(root), UT_VENV=str(venv),
                                                 GITHUB_RUN_ID='101', GITHUB_RUN_ATTEMPT='2'),
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode == 0, valid, result.stderr)
                self.assertEqual(sentinel.exists(), not valid)

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
    def test_cleanup_rejects_scoped_name_symlink_to_another_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            other = root / 'global-python'
            other.mkdir()
            sentinel = other / 'sentinel'
            sentinel.touch()
            venv = root / 'aisbench-ut-101-2'
            venv.symlink_to(other, target_is_directory=True)
            result = subprocess.run(['bash', '-e', '-c', STEPS['Remove isolated UT environment']['run']],
                                    env=dict(os.environ, RUNNER_TEMP=str(root), UT_VENV=str(venv),
                                             GITHUB_RUN_ID='101', GITHUB_RUN_ATTEMPT='2'),
                                    capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(sentinel.exists())


if __name__ == '__main__':
    unittest.main()
