import importlib
import os.path as osp
from importlib.metadata import entry_points
from typing import Callable, List, Optional, Type, Union

from mmengine.registry import METRICS as MMENGINE_METRICS
from mmengine.registry import Registry as OriginalRegistry

from ais_bench.benchmark.utils.logging.logger import AISLogger

logger = AISLogger()

# Sentinel marking an entry point whose ``load()`` already failed. ``get_plugin``
# ``_locations`` is invoked once per Registry (17x at module import, see the loop
# at the bottom of this file), so a single broken plugin would otherwise trigger
# 17 identical warnings. We cache the load result keyed by ``entry_point.value``
# and warn only on the first failure.
_LOAD_FAILED = object()
_plugin_load_cache: dict = {}
# True once we have warned about an ``entry_points()`` discovery failure. The
# discovery path is also hit once per Registry, so without this flag a broken
# importlib.metadata would emit 17 identical warnings at startup.
_discovery_warned = False


def load_class(class_path):
    """动态加载类路径并返回类对象"""
    try:
        parts = class_path.split('.')
        module_name = '.'.join(parts[:-1])
        class_name = parts[-1]

        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    except (ImportError, AttributeError) as e:
        raise ValueError(f"无法加载类 {class_path}: {e}") from e


def get_locations(module_dir):
    """返回核心模块位置;插件位置由 get_plugin_locations 延迟探测。

    插件模块通常要 ``from ais_bench.benchmark.registry import MODELS`` 来
    注册类,而 registry.py 本身会在 ``ais_bench.benchmark.utils.config``
    初始化期间被导入(见文件末尾延迟探测循环的说明),所以在 Registry 构造
    或插件探测阶段以任何形式执行插件代码都会形成循环导入。
    """
    return [f'ais_bench.benchmark.{module_dir}']


def _submodule_exists(pkg, module_dir):
    """判断 pkg 下是否存在 module_dir 子包或模块(纯文件系统检查,不导入)。"""
    rel = module_dir.replace('.', osp.sep)
    for base in getattr(pkg, '__path__', None) or []:
        if osp.isdir(osp.join(base, rel)) or osp.isfile(osp.join(base, rel + '.py')):
            return True
    return False


def get_plugin_locations(module_dir):
    """探测提供 module_dir 子包的插件,返回其位置列表。

    只做文件系统级存在性检查,不执行任何插件代码。位置字符串交给 mmengine
    Registry 在首次 ``get()`` 未命中时通过 ``import_from_location()`` 惰性
    导入(自带 ``_imported`` 守卫),那时循环导入的各方都已初始化完成。

    本函数会被每个 Registry 各调用一次(见文件末尾循环),插件 ``entry_point``
    的加载结果按 ``entry_point.value`` 缓存, ``entry_points()`` 发现失败用
    ``_discovery_warned`` 标志去重,单个坏插件或元数据损坏都只告警一次,不随
    注册器数量重复刷屏。
    """
    global _discovery_warned
    locations = []
    try:
        # 使用 .select() 方法替代已弃用的 .get() 方法
        for entry_point in entry_points().select(group='ais_bench.benchmark_plugins'):
            pkg = _load_plugin_entry_point(entry_point)
            if pkg is None:
                continue
            try:
                if _submodule_exists(pkg, module_dir):
                    locations.append(f'{pkg.__name__}.{module_dir}')
                else:
                    logger.debug(
                        "AISBench plugin '%s' has no submodule '%s', skipped.",
                        pkg.__name__, module_dir,
                    )
            except Exception:
                # ``_submodule_exists`` is a pure filesystem check; if it raises
                # (e.g. a __path__ entry that vanished), treat the submodule as
                # absent rather than escalating to a discovery failure.
                logger.debug(
                    "Submodule check for plugin '%s'/'%s' raised, skipped.",
                    getattr(pkg, '__name__', entry_point.name), module_dir,
                    exc_info=True,
                )
    except Exception as exc:
        # Discovery failure is also hit once per Registry; warn only the first
        # time and degrade the repeats to debug so a broken importlib.metadata
        # does not flood startup with 17 identical warnings.
        if not _discovery_warned:
            logger.warning(
                "Failed to discover AISBench plugin entry points: %s; "
                "plugin modules may be unavailable.",
                exc,
            )
            _discovery_warned = True
        else:
            logger.debug(
                "AISBench plugin entry point discovery failed again: %s", exc,
            )
    return locations


def _load_plugin_entry_point(entry_point):
    """加载一个插件 entry point,失败时告警一次并缓存结果。

    返回加载到的模块对象;加载失败返回 ``None``。按 ``entry_point.value`` 缓存,
    使单个坏插件在被多个 Registry 探测时只产生一条 warning(及其 debug 级
    traceback),不随注册器数量重复。
    """
    key = entry_point.value
    cached = _plugin_load_cache.get(key)
    if cached is _LOAD_FAILED:
        return None
    if cached is not None:
        return cached
    try:
        pkg = entry_point.load()
    except Exception as exc:
        logger.warning(
            "Failed to load AISBench plugin entry point '%s' (%s): %s; "
            "modules provided by this plugin will be unavailable.",
            entry_point.name, entry_point.value, exc,
        )
        logger.debug(
            "AISBench plugin entry point '%s' load failed", entry_point.name,
            exc_info=True,
        )
        _plugin_load_cache[key] = _LOAD_FAILED
        return None
    _plugin_load_cache[key] = pkg
    return pkg


class Registry(OriginalRegistry):

    # override the default force behavior
    def register_module(
            self,
            name: Optional[Union[str, List[str]]] = None,
            force: bool = True,
            module: Optional[Type] = None) -> Union[type, Callable]:
        return super().register_module(name, force, module)


PARTITIONERS = Registry('partitioner', locations=get_locations('partitioners'))
RUNNERS = Registry('runner', locations=get_locations('runners'))
TASKS = Registry('task', locations=get_locations('tasks') + get_locations('tasks.custom_tasks'))
MODELS = Registry('model', locations=get_locations('models'))
# TODO: LOAD_DATASET -> DATASETS
LOAD_DATASET = Registry('load_dataset', locations=get_locations('datasets'))
TEXT_POSTPROCESSORS = Registry(
    'text_postprocessors', locations=get_locations('utils.postprocess.text_postprocessors'))

EVALUATORS = Registry('evaluators', locations=get_locations('evaluators'))

ICL_INFERENCERS = Registry('icl_inferencers',
                           locations=get_locations('openicl.icl_inferencer'))
ICL_RETRIEVERS = Registry('icl_retrievers',
                          locations=get_locations('openicl.icl_retriever'))
ICL_DATASET_READERS = Registry(
    'icl_dataset_readers',
    locations=get_locations('openicl.icl_dataset_reader'))
ICL_PROMPT_TEMPLATES = Registry(
    'icl_prompt_templates',
    locations=get_locations('openicl.icl_prompt_template'))
ICL_EVALUATORS = Registry('icl_evaluators',
    locations=get_locations('openicl.icl_evaluator'))
METRICS = Registry('metric',
                   parent=MMENGINE_METRICS,
                   locations=get_locations('metrics'))
TOT_WRAPPER = Registry('tot_wrapper', locations=get_locations('datasets'))

CLIENTS = Registry('client', locations=get_locations('clients'))

PERF_METRIC_CALCULATORS = Registry('perf_metric_calculator', locations=get_locations('calculators'))


# 所有 Registry 构造完成后，再把插件模块路径追加到对应 Registry。
# 此处只登记路径，不导入插件代码，避免 registry.py 初始化期间发生循环导入；
# 插件代码由 MMEngine Registry 在首次查找对应组件时按需导入。
for _registry, _module_dir in (
    (PARTITIONERS, 'partitioners'),
    (RUNNERS, 'runners'),
    (TASKS, 'tasks'),
    (TASKS, 'tasks.custom_tasks'),
    (MODELS, 'models'),
    (LOAD_DATASET, 'datasets'),
    (TEXT_POSTPROCESSORS, 'utils.postprocess.text_postprocessors'),
    (EVALUATORS, 'evaluators'),
    (ICL_INFERENCERS, 'openicl.icl_inferencer'),
    (ICL_RETRIEVERS, 'openicl.icl_retriever'),
    (ICL_DATASET_READERS, 'openicl.icl_dataset_reader'),
    (ICL_PROMPT_TEMPLATES, 'openicl.icl_prompt_template'),
    (ICL_EVALUATORS, 'openicl.icl_evaluator'),
    (METRICS, 'metrics'),
    (TOT_WRAPPER, 'datasets'),
    (CLIENTS, 'clients'),
    (PERF_METRIC_CALCULATORS, 'calculators'),
):
    _registry._locations.extend(get_plugin_locations(_module_dir))


def build_from_cfg(cfg):
    """A helper function that builds object with MMEngine's new config."""
    return PARTITIONERS.build(cfg)
