import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ais_bench.benchmark.registry import (
    LOAD_DATASET,
    MODELS,
    PARTITIONERS,
    RUNNERS,
    TASKS,
    TEXT_POSTPROCESSORS,
    Registry,
    _plugin_load_cache,
    _submodule_exists,
    build_from_cfg,
    get_locations,
    get_plugin_locations,
    load_class,
)
import ais_bench.benchmark.registry as _registry_mod


class TestRegistry(unittest.TestCase):
    """Tests for registry module."""

    def test_load_class_success(self):
        """Test load_class with valid class path."""
        result = load_class('unittest.TestCase')
        self.assertEqual(result, unittest.TestCase)

    def test_load_class_invalid_module(self):
        """Test load_class with invalid module."""
        with self.assertRaises(ValueError) as cm:
            load_class('nonexistent.module.Class')
        self.assertIn("无法加载类", str(cm.exception))

    def test_load_class_invalid_class(self):
        """Test load_class with invalid class name."""
        with self.assertRaises(ValueError):
            load_class('unittest.NonexistentClass')

    def test_get_locations_basic(self):
        """Test get_locations returns basic location."""
        locations = get_locations('test_module')

        self.assertEqual(locations, ['ais_bench.benchmark.test_module'])

    def test_submodule_exists_for_directory_file_and_dotted_path(self):
        """Physical plugin subpackages and modules are detected without import."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / 'models').mkdir()
            (root / 'metrics.py').touch()
            (root / 'openicl' / 'icl_inferencer').mkdir(parents=True)
            pkg = SimpleNamespace(__path__=[tmpdir])

            self.assertTrue(_submodule_exists(pkg, 'models'))
            self.assertTrue(_submodule_exists(pkg, 'metrics'))
            self.assertTrue(
                _submodule_exists(pkg, 'openicl.icl_inferencer'))
            self.assertFalse(_submodule_exists(pkg, 'datasets'))

    def test_submodule_exists_without_package_path(self):
        """Non-package entry-point objects cannot contain plugin submodules."""
        self.assertFalse(_submodule_exists(SimpleNamespace(), 'models'))
        self.assertFalse(
            _submodule_exists(SimpleNamespace(__path__=[]), 'models'))

    @patch('ais_bench.benchmark.registry.entry_points')
    def test_get_plugin_locations_uses_physical_packages_without_import(
            self, mock_entry_points):
        """Discovery filters missing modules and never executes submodule code.

        The module-level ``_plugin_load_cache`` is isolated with ``patch.dict``
        so a cached load result (especially ``_LOAD_FAILED`` for the broken
        plugin) does not survive into a later run in the same process: without
        isolation the second run skips ``entry_point.load()`` entirely, the
        broken plugin never warns again, and ``assertLogs`` fails.
        """
        with patch.dict(_plugin_load_cache, {}, clear=True):
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                valid_root = root / 'valid_plugin'
                missing_root = root / 'missing_plugin'
                (valid_root / 'models').mkdir(parents=True)
                missing_root.mkdir()

                valid_entry_point = MagicMock()
                valid_entry_point.value = 'valid_plugin:register'
                valid_entry_point.load.return_value = SimpleNamespace(
                    __name__='valid_plugin', __path__=[str(valid_root)])
                missing_entry_point = MagicMock()
                missing_entry_point.value = 'missing_plugin:register'
                missing_entry_point.load.return_value = SimpleNamespace(
                    __name__='missing_plugin', __path__=[str(missing_root)])
                broken_entry_point = MagicMock()
                broken_entry_point.name = 'broken_plugin'
                broken_entry_point.value = 'broken_plugin_pkg:register'
                broken_entry_point.load.side_effect = RuntimeError('broken plugin')
                mock_entry_points.return_value.select.return_value = [
                    valid_entry_point,
                    missing_entry_point,
                    broken_entry_point,
                ]

                # assertLogs must enter before __import__ is patched, otherwise its
                # own lazy import is captured by the mock.
                with self.assertLogs('ais_bench', level='WARNING') as log_ctx:  # noqa: SIM117
                    with patch('builtins.__import__') as mock_import:
                        locations = get_plugin_locations('models')

            self.assertEqual(locations, ['valid_plugin.models'])
            mock_entry_points.return_value.select.assert_called_once_with(
                group='ais_bench.benchmark_plugins')
            valid_entry_point.load.assert_called_once_with()
            missing_entry_point.load.assert_called_once_with()
            broken_entry_point.load.assert_called_once_with()
            mock_import.assert_not_called()
            broken_logs = [line for line in log_ctx.output if 'broken_plugin' in line]
            self.assertTrue(broken_logs)
            self.assertTrue(any('broken_plugin_pkg:register' in line for line in broken_logs))
            self.assertTrue(any('broken plugin' in line for line in broken_logs))
            self.assertTrue(any('unavailable' in line for line in broken_logs))

    @patch('ais_bench.benchmark.registry.entry_points')
    def test_get_plugin_locations_physical_packages_is_idempotent(
            self, mock_entry_points):
        """Two consecutive runs in the same process both warn for the broken
        plugin, because the load cache is not polluted by the first run."""
        def _setup_entry_points():
            valid_root = Path(tempfile.mkdtemp()) / 'valid_plugin'
            (valid_root / 'models').mkdir(parents=True)
            valid_entry_point = MagicMock()
            valid_entry_point.value = 'valid_plugin:register'
            valid_entry_point.load.return_value = SimpleNamespace(
                __name__='valid_plugin', __path__=[str(valid_root)])
            broken_entry_point = MagicMock()
            broken_entry_point.name = 'broken_plugin'
            broken_entry_point.value = 'broken_plugin_pkg:register'
            broken_entry_point.load.side_effect = RuntimeError('broken plugin')
            mock_entry_points.return_value.select.return_value = [
                valid_entry_point, broken_entry_point]
            return valid_entry_point, broken_entry_point

        for run in range(2):
            with self.subTest(run=run), \
                    patch.dict(_plugin_load_cache, {}, clear=True):
                valid_ep, broken_ep = _setup_entry_points()
                with self.assertLogs('ais_bench', level='WARNING') as log_ctx:
                    with patch('builtins.__import__'):
                        locations = get_plugin_locations('models')
                self.assertEqual(locations, ['valid_plugin.models'])
                # The broken plugin loads (and warns) on every run, not just
                # the first: the cache is cleared between runs.
                broken_ep.load.assert_called_once_with()
                self.assertTrue(any(
                    'broken_plugin' in line for line in log_ctx.output))

    @patch('ais_bench.benchmark.registry.entry_points')
    def test_get_plugin_locations_warns_once_across_registries(self, mock_entry_points):
        """A broken plugin warns only once even when probed by many registries."""
        broken_entry_point = MagicMock()
        broken_entry_point.name = 'broken_plugin'
        broken_entry_point.value = 'broken_plugin_pkg:register'
        broken_entry_point.load.side_effect = RuntimeError('broken plugin')
        mock_entry_points.return_value.select.return_value = [broken_entry_point]

        _plugin_load_cache.clear()
        try:
            with self.assertLogs('ais_bench', level='WARNING') as log_ctx:
                for module_dir in ('models', 'clients', 'datasets'):
                    self.assertEqual(
                        get_plugin_locations(module_dir), [])
        finally:
            _plugin_load_cache.clear()

        warning_lines = [
            line for line in log_ctx.output
            if 'WARNING' in line and 'broken_plugin' in line
        ]
        self.assertEqual(len(warning_lines), 1)
        # The entry point is loaded (and thus fails) only once despite three probes.
        broken_entry_point.load.assert_called_once_with()

    @patch('ais_bench.benchmark.registry.entry_points',
           side_effect=RuntimeError('metadata unavailable'))
    def test_get_plugin_locations_handles_discovery_failure(
            self, mock_entry_points):
        """A metadata discovery failure does not break registry creation."""
        _registry_mod._discovery_warned = False
        try:
            with self.assertLogs('ais_bench', level='WARNING') as log_ctx:
                self.assertEqual(get_plugin_locations('models'), [])
        finally:
            _registry_mod._discovery_warned = False
        mock_entry_points.assert_called_once_with()
        self.assertTrue(
            any('metadata unavailable' in line for line in log_ctx.output))

    @patch('ais_bench.benchmark.registry.entry_points',
           side_effect=RuntimeError('metadata unavailable'))
    def test_get_plugin_locations_discovery_failure_warns_once(
            self, mock_entry_points):
        """A persistent discovery failure warns only once across registries."""
        _registry_mod._discovery_warned = False
        try:
            with self.assertLogs('ais_bench', level='DEBUG') as log_ctx:
                for module_dir in ('models', 'clients', 'datasets'):
                    self.assertEqual(
                        get_plugin_locations(module_dir), [])
        finally:
            _registry_mod._discovery_warned = False

        warning_lines = [
            line for line in log_ctx.output
            if 'WARNING' in line and 'metadata unavailable' in line
        ]
        # Exactly one WARNING despite three probes; repeats degrade to DEBUG.
        self.assertEqual(len(warning_lines), 1)
        self.assertTrue(any(
            'DEBUG' in line and 'discovery failed again' in line
            for line in log_ctx.output))

    @patch('ais_bench.benchmark.registry.entry_points')
    def test_get_plugin_locations_logs_missing_submodule_at_debug(
            self, mock_entry_points):
        """A discovered plugin without the target submodule is logged at debug."""
        _plugin_load_cache.clear()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                plugin_root = root / 'plugin_without_models'
                plugin_root.mkdir()
                entry_point = MagicMock()
                entry_point.value = 'plugin_without_models:register'
                entry_point.load.return_value = SimpleNamespace(
                    __name__='plugin_without_models', __path__=[str(plugin_root)])
                mock_entry_points.return_value.select.return_value = [entry_point]

                with self.assertLogs('ais_bench', level='DEBUG') as log_ctx:
                    locations = get_plugin_locations('models')
        finally:
            _plugin_load_cache.clear()

        self.assertEqual(locations, [])
        self.assertTrue(any(
            'plugin_without_models' in line and 'models' in line
            for line in log_ctx.output))

    @patch('ais_bench.benchmark.registry.entry_points')
    def test_get_plugin_locations_submodule_check_failure_is_debug(
            self, mock_entry_points):
        """A raising ``_submodule_exists`` degrades to debug, not a discovery warning."""
        _plugin_load_cache.clear()
        try:
            entry_point = MagicMock()
            entry_point.value = 'evil_plugin:register'
            entry_point.load.return_value = SimpleNamespace(
                __name__='evil_plugin', __path__=['/nonexistent/path'])
            mock_entry_points.return_value.select.return_value = [entry_point]

            # ``_submodule_exists`` walks ``__path__`` entries; a vanished base dir
            # is normally fine, so force a raise to cover the guarded branch.
            with patch(
                'ais_bench.benchmark.registry._submodule_exists',
                side_effect=OSError('fs check failed'),
            ):
                with self.assertLogs('ais_bench', level='DEBUG') as log_ctx:
                    locations = get_plugin_locations('models')
        finally:
            _plugin_load_cache.clear()

        self.assertEqual(locations, [])
        # No WARNING surfaced for what is a per-entry failure, only DEBUG.
        self.assertFalse(any('WARNING' in line for line in log_ctx.output))
        self.assertTrue(any(
            'evil_plugin' in line and 'models' in line for line in log_ctx.output))

    def test_registry_register_module(self):
        """Test Registry register_module method."""
        registry = Registry('test_registry')

        @registry.register_module('test_name')
        class TestClass:
            pass

        self.assertIn('test_name', registry)

    def test_registry_register_module_force(self):
        """Test Registry register_module with force=True."""
        registry = Registry('test_registry')

        @registry.register_module('test_name')
        class TestClass1:
            pass

        # Should allow re-registration with force=True (default)
        @registry.register_module('test_name', force=True)
        class TestClass2:
            pass

        self.assertIn('test_name', registry)

    def test_build_from_cfg(self):
        """Test build_from_cfg function."""
        # Register a test module
        @PARTITIONERS.register_module('test_partitioner')
        class TestPartitioner:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        cfg = {'type': 'test_partitioner', 'param': 'value'}
        result = build_from_cfg(cfg)

        self.assertIsInstance(result, TestPartitioner)
        self.assertEqual(result.kwargs['param'], 'value')

    def test_registry_instances_exist(self):
        """Test that all registry instances are created."""
        self.assertIsInstance(PARTITIONERS, Registry)
        self.assertIsInstance(RUNNERS, Registry)
        self.assertIsInstance(TASKS, Registry)
        self.assertIsInstance(MODELS, Registry)
        self.assertIsInstance(LOAD_DATASET, Registry)
        self.assertIsInstance(TEXT_POSTPROCESSORS, Registry)


if __name__ == "__main__":
    unittest.main()

