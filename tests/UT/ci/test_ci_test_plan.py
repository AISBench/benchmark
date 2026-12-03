import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PLANNER_PATH = REPO_ROOT / ".github" / "scripts" / "ci_test_plan.py"
MAP_PATH = REPO_ROOT / ".github" / "ci" / "test_selection_map.json"

_SPEC = importlib.util.spec_from_file_location("ci_test_plan", PLANNER_PATH)
ci_test_plan = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_test_plan)


class TestTestPlanSelection(unittest.TestCase):
    """Tests for .github/scripts/ci_test_plan.py."""

    @classmethod
    def setUpClass(cls):
        cls.mapping = ci_test_plan.load_mapping(MAP_PATH)

    def _plan(self, changed_files):
        return ci_test_plan.plan(changed_files, self.mapping)

    def test_docs_only_skips_every_suite(self):
        result = self._plan(["docs/source_zh_cn/develop_guide/contributing.md", "README.md"])
        self.assertFalse(result["run_core"])
        self.assertFalse(result["run_prefix_cache"])
        self.assertFalse(result["run_ascend_skill"])
        self.assertFalse(result["run_devflow_skill"])
        self.assertEqual(result["mode"], "diff")
        self.assertEqual(result["unmapped"], [])

    def test_prefix_cache_only_runs_plugin_suite(self):
        result = self._plan(["plugins/prefix_cache/ais_bench_prefix_cache/manager.py"])
        self.assertTrue(result["run_prefix_cache"])
        self.assertFalse(result["run_core"])
        self.assertFalse(result["run_ascend_skill"])
        self.assertFalse(result["run_devflow_skill"])

    def test_agents_skill_runs_matching_skill_suite_only(self):
        result = self._plan([".agents/skills/aisbench-devflow/scripts/devflow.py"])
        self.assertTrue(result["run_devflow_skill"])
        self.assertFalse(result["run_ascend_skill"])
        self.assertFalse(result["run_core"])

    def test_ascend_skill_runs_ascend_suite_only(self):
        result = self._plan([".agents/skills/ascend-llm-deploy-eval/scripts/run.py"])
        self.assertTrue(result["run_ascend_skill"])
        self.assertFalse(result["run_devflow_skill"])
        self.assertFalse(result["run_core"])

    def test_core_code_runs_full_unit_tests_and_plugin_suite(self):
        # The plugin imports ais_bench core and shares the runner/deps, so core
        # changes must also exercise prefix_cache tests.
        result = self._plan(["ais_bench/benchmark/tasks/custom_tasks/harbor_task.py"])
        self.assertTrue(result["run_core"])
        self.assertTrue(result["run_prefix_cache"])
        self.assertEqual(sorted(result["matched_suites"]), ["core", "prefix_cache"])

    def test_shared_infrastructure_runs_plugin_suite(self):
        for changed in (
            "requirements/test.txt",
            "requirements/smoke-constraints.txt",
            "tests/run_tests.py",
            "tests/pytest.ini",
            ".github/workflows/run-ut-on-pr-py.yml",
        ):
            with self.subTest(changed=changed):
                self.assertTrue(self._plan([changed])["run_prefix_cache"])

    def test_test_infrastructure_change_runs_full_unit_tests(self):
        result = self._plan(["tests/run_tests.py", "tests/pytest.ini"])
        self.assertTrue(result["run_core"])

    def test_unknown_path_falls_back_to_full_unit_tests(self):
        result = self._plan(["some_new_module/main.py"])
        self.assertTrue(result["run_core"])
        self.assertEqual(result["unmapped"], ["some_new_module/main.py"])

    def test_renamed_file_keeps_source_suite(self):
        # --no-renames reports a move as old + new paths; the source suite must run.
        result = self._plan(
            ["plugins/prefix_cache/ais_bench_prefix_cache/manager.py", "docs/manager.py"]
        )
        self.assertTrue(result["run_prefix_cache"])
        self.assertFalse(result["run_core"])
        self.assertEqual(result["ignored"], ["docs/manager.py"])

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_git_diff_no_renames_reports_both_paths(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = Path(tmp_dir)

            def git(*args):
                return subprocess.run(
                    ["git", "-c", "user.name=ci", "-c", "user.email=ci@example.com", *args],
                    cwd=repo,
                    check=True,
                    capture_output=True,
                    text=True,
                )

            git("init", "-q")
            (repo / "plugins" / "prefix_cache").mkdir(parents=True)
            (repo / "docs").mkdir()
            (repo / "plugins" / "prefix_cache" / "manager.py").write_text("x = 1\n", encoding="utf-8")
            git("add", "-A")
            git("commit", "-q", "-m", "init")
            base = git("rev-parse", "HEAD").stdout.strip()
            git("mv", "plugins/prefix_cache/manager.py", "docs/manager.py")
            git("commit", "-q", "-m", "move")
            diff = git("diff", "--no-renames", "--name-only", base, "HEAD").stdout.split()

        self.assertEqual(sorted(diff), ["docs/manager.py", "plugins/prefix_cache/manager.py"])

    def test_empty_change_list_falls_back_to_full_unit_tests(self):
        result = self._plan([])
        self.assertTrue(result["run_core"])
        self.assertIn("no changed file", result["reason"])

    def test_mixed_docs_and_code_ignores_docs(self):
        result = self._plan(["docs/source_en/index.md", "ais_bench/benchmark/utils/utils.py"])
        self.assertTrue(result["run_core"])
        self.assertEqual(result["ignored"], ["docs/source_en/index.md"])

    def test_windows_separators_are_normalized(self):
        result = self._plan(["plugins\\prefix_cache\\tests\\test_manager.py"])
        self.assertTrue(result["run_prefix_cache"])
        self.assertFalse(result["run_core"])

    def test_utf8_bom_is_stripped(self):
        result = self._plan(["\ufeffplugins/prefix_cache/setup.py"])
        self.assertTrue(result["run_prefix_cache"])
        self.assertEqual(result["unmapped"], [])

    def test_full_mode_runs_every_suite(self):
        result = ci_test_plan.plan([], self.mapping, full=True)
        self.assertEqual(result["mode"], "full")
        for output in ci_test_plan.SUITE_OUTPUTS.values():
            self.assertTrue(result[output])

    def test_github_output_contains_every_key(self):
        result = self._plan(["ais_bench/benchmark/utils/utils.py"])
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "github_output"
            output_path.write_text("", encoding="utf-8")
            ci_test_plan.write_github_output(result, str(output_path))
            content = output_path.read_text(encoding="utf-8")

        expected_keys = set(ci_test_plan.SUITE_OUTPUTS.values()) | {"plan_mode", "reason"}
        written_keys = {line.split("=", 1)[0] for line in content.strip().splitlines()}
        self.assertEqual(written_keys, expected_keys)
        self.assertIn("run_core=true", content)

    def test_unknown_suite_in_map_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            map_path = Path(tmp_dir) / "map.json"
            map_path.write_text(
                json.dumps({"suites": {"core": ["ais_bench/**"], "typo_suite": ["x/**"]}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ci_test_plan.load_mapping(map_path)


if __name__ == "__main__":
    unittest.main()
