"""Execute only local workflow result-check snippets, never a smoke install."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = yaml.safe_load((ROOT / '.github/workflows/run_smoke_test_pr_and_daily.yml').read_text(encoding='utf-8'))
STEPS = {step['name']: step for step in WORKFLOW['jobs']['run_smoke_test_cases']['steps']}
SOURCE = ROOT / 'smoke_tests/framework/smoke_timing.py'
spec = importlib.util.spec_from_file_location('workflow_timing_fixture', SOURCE)
timing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timing)


@unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
class SmokeWorkflowTest(unittest.TestCase):
    def test_final_check_requires_explicit_success_and_both_false_flags(self):
        values = ['steps.run_cases.outcome', 'steps.get_results.outcome',
                  'steps.run_cases.outputs.test_execution_failed', 'steps.get_results.outputs.test_case_failed']
        cases = [('success', 'success', 'false', 'false'),
                 ('cancelled', 'success', '', 'false'), ('success', 'skipped', 'false', ''),
                 ('success', 'success', '', ''), ('success', 'success', 'false', 'true')]
        for index, case in enumerate(cases):
            with self.subTest(case=case):
                script = STEPS['Final Check']['run']
                for name, value in zip(values, case):
                    script = script.replace('${{ ' + name + ' }}', value)
                result = subprocess.run(['bash', '-e', '-c', script], text=True, capture_output=True, timeout=5)
                self.assertEqual(result.returncode == 0, index == 0, result.stdout + result.stderr)

    def test_shell_errexit_does_not_lose_failed_execution_output(self):
        for command, expected in [('true', 'false'), ('false', 'true')]:
            with self.subTest(command=command), tempfile.TemporaryDirectory() as root:
                output = Path(root) / 'output'
                script = STEPS['Run Smoke Cases']['run'].replace(
                    'bash smoke_tests/scripts/run_steps.sh -t short', command)
                result = subprocess.run(['bash', '-e', '-c', script], text=True, capture_output=True,
                                        env=dict(os.environ, GITHUB_OUTPUT=str(output)), timeout=5)
                self.assertIn('test_execution_failed=' + expected, output.read_text())
                self.assertEqual(result.returncode == 0, command == 'true')

    def test_result_check_uses_this_run_and_requires_complete_timing(self):
        for status in ('missing', 'incomplete', 'success'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                target = root / 'smoke_tests/framework/smoke_timing.py'
                target.parent.mkdir(parents=True)
                shutil.copyfile(SOURCE, target)
                workspace = root / 'this-run'
                if status != 'missing':
                    records = timing.CaseTimings(workspace, 1)
                    records.record({'case_name': 'case'}, {'success': True, 'execution_time': 1})
                    if status == 'success':
                        records.finish(1)
                output = root / 'output'
                env = dict(os.environ, PROJECT_WORKSPACE_PATH=str(workspace), GITHUB_OUTPUT=str(output),
                           PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'])
                result = subprocess.run(['bash', '-e', '-c', STEPS['Get Result files']['run']],
                                        cwd=root, env=env, text=True, capture_output=True, timeout=10)
                expected = 'false' if status == 'success' else 'true'
                self.assertIn('test_case_failed=' + expected, output.read_text(), result.stderr)
                self.assertEqual(result.returncode == 0, status != 'missing', result.stderr)
                self.assertFalse((root / 'smoke_tests/RunWorkspace/empty_dir').exists())

    def test_unit_test_job_installs_declared_simulator_dependencies(self):
        workflow = yaml.safe_load((ROOT / '.github/workflows/run-ut-on-pr-py.yml').read_text(encoding='utf-8'))
        steps = workflow['jobs']['core_unit_tests']['steps']
        run_step = next(step for step in steps if step['name'] == 'Run Test')
        self.assertIn('-r requirements/test.txt', run_step['run'])
        self.assertIn('-r smoke-shared.txt', (ROOT / 'requirements/test.txt').read_text(encoding='utf-8'))
        self.assertIn('Flask', (ROOT / 'requirements/smoke-shared.txt').read_text(encoding='utf-8'))

    def test_shared_dependency_and_isolation_changes_trigger_ci(self):
        # The smoke workflow keeps explicit path filters.
        triggers = WORKFLOW.get('on', WORKFLOW.get(True))
        paths = triggers['pull_request']['paths']
        for name in (
            'requirements/**',
            'requirements.txt',
            'tools/infer_serve_simulator/**',
            'tools/herding_coreset_selector/**',
        ):
            self.assertIn(name, paths)

        # The UT workflow always triggers so required checks are reported for
        # every PR; the selection map decides which suites actually run.
        ut = yaml.safe_load((ROOT / '.github/workflows/run-ut-on-pr-py.yml').read_text(encoding='utf-8'))
        ut_triggers = ut.get('on', ut.get(True))
        self.assertNotIn('paths', ut_triggers['pull_request'])

        spec = importlib.util.spec_from_file_location('ci_test_plan', ROOT / '.github/scripts/ci_test_plan.py')
        planner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(planner)
        mapping = planner.load_mapping(ROOT / '.github/ci/test_selection_map.json')

        # Representative single-file changes for these dependency/isolation paths.
        changed_files = (
            'smoke_tests/requirements.txt',
            'smoke_tests/scripts/prepare_env.py',
            'smoke_tests/framework/run.py',
            'smoke_tests/framework/run_test_case.py',
            'smoke_tests/scripts/run_steps.sh',
            'smoke_tests/test-case/run_server_performance/diff_dataset_kinds/performance_gsm8k/'
            'ais_bench_configs/models/vllm_api/performance_gsm8k.py',
            'smoke_tests/test-case/run_server_performance/diff_dataset_kinds/performance_gsm8k/'
            'ais_bench_configs/datasets/gsm8k/performance_gsm8k.py',
            'tools/infer_serve_simulator/requirements.txt',
            'tools/infer_serve_simulator/api/openai_api.py',
            'tools/infer_serve_simulator/flask_service.py',
            'tools/infer_serve_simulator/launch_service.sh',
            'requirements/smoke-shared.txt',
            'requirements/test.txt',
            'requirements.txt',
        )
        for changed_file in changed_files:
            with self.subTest(changed_file=changed_file):
                self.assertTrue(planner.plan([changed_file], mapping)['run_core'])
        # The plugin suite shares ais_bench, requirements, the runner and this
        # workflow, so shared paths must also select prefix_cache tests.
        for shared in (
            'ais_bench/benchmark/registry.py',
            'requirements/test.txt',
            'tests/run_tests.py',
            '.github/workflows/run-ut-on-pr-py.yml',
        ):
            with self.subTest(shared=shared):
                self.assertTrue(planner.plan([shared], mapping)['run_prefix_cache'])
        # Docs-only changes skip the suites, while unmapped paths fall back to
        # the full unit-test suite on purpose.
        self.assertFalse(planner.plan(['docs/README.md'], mapping)['run_core'])
        self.assertTrue(planner.plan(['tools/unrelated.py'], mapping)['run_core'])

    def test_workflow_guards_keep_concurrency_and_baseline_precise(self):
        ut = yaml.safe_load((ROOT / '.github/workflows/run-ut-on-pr-py.yml').read_text(encoding='utf-8'))
        triggers = ut.get('on', ut.get(True))
        # workflow_dispatch is a full-run entry; no dead force_full input.
        self.assertIsNone(triggers['workflow_dispatch'])
        # Unrelated label events must not cancel the running UT run.
        group = ut['concurrency']['group']
        self.assertIn("github.event.action == 'labeled'", group)
        self.assertIn('github.run_id', group)
        plan = {step['name']: step for step in ut['jobs']['detect_changes']['steps']}['Compute test plan']['run']
        # Exact label match via expression instead of shell interpolation.
        self.assertIn("contains(github.event.pull_request.labels.*.name, 'force-full-ut')", plan)
        self.assertNotIn('grep -qw', plan)
        # Two-dot diffs use the merge commit's first parent.
        self.assertIn('HEAD^1', plan)
        self.assertIn('git rev-parse -q --verify HEAD^2', plan)
        for job_name in ('detect_changes', 'core_unit_tests'):
            checkout = next(step for step in ut['jobs'][job_name]['steps']
                            if step.get('uses', '').startswith('actions/checkout'))
            self.assertEqual(checkout['with']['fetch-depth'], 2)
        core_check = {step['name']: step for step in ut['jobs']['core_unit_tests']['steps']}['Check Result']['run']
        self.assertIn('HEAD^1', core_check)
        self.assertIn('--diff-range-notation=..', core_check)

    def test_prefix_job_keeps_isolation_parity(self):
        ut = yaml.safe_load((ROOT / '.github/workflows/run-ut-on-pr-py.yml').read_text(encoding='utf-8'))
        steps = {step['name']: step for step in ut['jobs']['prefix_cache_tests']['steps']}
        self.assertIn('prepare_env.py --check-venv', steps['Create isolated prefix environment']['run'])
        run = steps['Run Prefix Cache Test']['run']
        self.assertLess(run.index('-m pip check'), run.index('tests/run_tests.py'))
        self.assertIn('"$PC_PYTHON"', run)

    def test_scheduled_smoke_forces_full_workload_before_execution(self):
        step = STEPS['Force full workload for scheduled smoke']
        self.assertEqual(step['if'], "github.event_name == 'schedule'")
        self.assertLess(list(STEPS).index(step['name']), list(STEPS).index('Run Smoke Cases'))
        with tempfile.TemporaryDirectory() as root:
            environment_file = Path(root) / 'github-env'
            environment_file.write_text('AISBENCH_SMOKE_FAST=1\n', encoding='utf-8')
            result = subprocess.run(['bash', '-e', '-c', step['run']], text=True,
                                    capture_output=True, timeout=5,
                                    env=dict(os.environ, GITHUB_ENV=str(environment_file)))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(environment_file.read_text(encoding='utf-8').splitlines()[-1],
                             'AISBENCH_SMOKE_FAST=0')

    def test_diagnostics_are_attempt_scoped_and_uploaded_on_failure(self):
        job = WORKFLOW['jobs']['run_smoke_test_cases']
        workspace = job['env']['PROJECT_WORKSPACE_PATH']
        self.assertIn('github.run_id', workspace)
        self.assertIn('github.run_attempt', workspace)
        self.assertEqual(STEPS['Get Result files']['if'], 'always()')
        self.assertIn('case_timings.jsonl', STEPS['Upload Results']['with']['path'])
        self.assertEqual(STEPS['Upload Results']['if'], 'always()')
        self.assertIn("github.event_name == 'pull_request'", WORKFLOW['env']['AISBENCH_SMOKE_FAST'])


if __name__ == '__main__':
    unittest.main()
