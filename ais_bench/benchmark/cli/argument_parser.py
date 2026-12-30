import argparse
import json
from ais_bench.benchmark.cli.utils import (
    SWEEP_COOLDOWN_SECONDS,
    get_current_time_str,
    validate_batch_size,
    validate_cooldown,
    validate_max_workers,
    validate_max_workers_per_gpu,
    validate_num_prompts,
    validate_num_warmups,
    validate_prefix_len,
    validate_pressure_time,
    validate_request_count,
    validate_request_size,
)
from ais_bench.benchmark.cli.utils import DEFAULT_PRESSURE_TIME


class ArgumentParser():
    # agentx_raw 的 agentx 命令完全由 --agentx-extra-arg 描述，因此除子进程定位/环境/
    # 透传参数外，只保留 AISBench 自身的运行控制参数；其余参数一律拒绝，避免用户误以为
    # --batch-size/--url/--agentx-run-mode 等仍会生效。
    AGENTX_RAW_ALLOWED_DESTS = frozenset({
        'help', 'mode', 'work_dir', 'reuse', 'dry_run', 'debug', 'summarizer', 'search',
        'agentx_python', 'agentx_bin', 'agentx_env', 'agentx_extra_arg',
    })

    def __init__(self):
        self.parser = argparse.ArgumentParser(description='Run a benchmark task')
        self.parser.add_argument('config', nargs='?', help='Benchmark config file path')
        self._base_parser()
        self._perf_parser()
        self._accuracy_parser()
        self._custom_dataset_parser()
        self._agent_parser()
        self._api_model_parser()
        self._synthetic_dataset_parser()
        self._agentx_parser()

    def parse_args(self):
        args = self.parser.parse_args()
        if args.mode == 'agentx_raw':
            self._validate_agentx_raw_args(args)
        # --batch-size / --num-prompts 使用 nargs='+'，单个取值也会变成列表。
        # 这里统一解包，保证单值场景下 args 与落盘 cli_args 的类型和旧版一致；
        # 多值（多档 sweep）仍保留列表。
        for name in ("batch_size", "num_prompts"):
            value = getattr(args, name, None)
            if isinstance(value, list) and len(value) == 1:
                setattr(args, name, value[0])
        args.cfg_time_str = args.dir_time_str = get_current_time_str()
        if args.dry_run:
            args.debug = True
        return args

    def _validate_agentx_raw_args(self, args):
        """拒绝 agentx_raw 下不会生效的参数，避免用户误以为它们仍会注入命令。"""
        rejected = []
        for action in self.parser._actions:
            if not action.option_strings:
                continue
            if action.dest in self.AGENTX_RAW_ALLOWED_DESTS:
                continue
            if getattr(args, action.dest, None) == action.default:
                continue
            rejected.append(action.option_strings[-1])
        if rejected:
            self.parser.error(
                '--mode agentx_raw only accepts --agentx-python/--agentx-bin/--agentx-env/'
                '--agentx-extra-arg, plus AISBench lifecycle options --work-dir/--reuse/'
                '--dry-run/--debug/--summarizer/--search; remove: ' + ' '.join(rejected)
            )

    def _base_parser(self):
        """These args are all for the base configuration."""
        parser = self.parser.add_argument_group('base_args')
        parser.add_argument('--models', nargs='+', help='', default=None)
        parser.add_argument('--datasets', nargs='+', help='', default=None)
        parser.add_argument('--summarizer', help='', default=None)
        parser.add_argument(
            '--debug',
            help='Debug mode, in which scheduler will run tasks '
            'in the single process, and output will not be '
            'redirected to files',
            action='store_true',
            default=False
        )
        parser.add_argument(
            '-s',
            '--search',
            help='Searching for the configs abs paths of --models --datasets and --summarizer',
            action='store_true',
            default=False
        )
        parser.add_argument(
            '--dry-run',
            help='Dry run mode: validate and dump the configuration '
            'without running tasks or sending requests',
            action='store_true',
            default=False
        )
        parser.add_argument(
            '-m',
            '--mode',
            help='Running mode. Choose "perf" for performance evaluation, "infer" to run inference only, '
            '"eval" to evaluate existing inference results, "viz" to visualize the results, '
            '"agentx" for AgentX session-trace performance, or "agentx_raw" to run a complete '
            'agentx command supplied through --agentx-extra-arg '
            '(AISBench generated options still take precedence) '
            'The default mode is "all", which runs all steps.',
            choices=['all', 'infer', 'eval', 'viz', 'perf', 'perf_viz', 'judge', 'infer_judge',
                     'agent', 'agent_viz', 'agentx', 'agentx_raw'],
            default='all',
            type=str
        )
        parser.add_argument(
            '-r',
            '--reuse',
            nargs='?',
            type=str,
            const='latest',
            help='Reuse previous outputs & results, and run any '
            'missing jobs presented in the config. If its '
            'argument is not specified, the latest results in '
            'the work_dir will be reused. The argument should '
            'also be a specific timestamp, e.g. 20230516_144254'
        )
        parser.add_argument(
            '-w',
            '--work-dir',
            help='Work path, all the outputs will be '
            'saved in this path, including the predictions, '
            'the evaluation results, the summary results, etc.'
            'If not specified, the work_dir will be set to '
            'outputs/default.',
            default=None,
            type=str
        )
        parser.add_argument(
            '--config-dir',
            default='configs',
            help='Use the custom config directory instead of config/ to '
            'search the configs for datasets, models and summarizers',
            type=str
        )
        parser.add_argument(
            '--max-num-workers',
            help='Max number of workers to run in parallel. ',
            type=validate_max_workers,
            default=1
        )
        parser.add_argument(
            '--max-workers-per-gpu',
            help='Max task to run in parallel on one GPU. '
            'It will only be used in the local runner.',
            type=validate_max_workers_per_gpu,
            default=1
        )
        parser.add_argument(
            '--cooldown',
            help='Seconds to wait between consecutive benchmark tasks. '
            f'Multiple concurrency levels default to {SWEEP_COOLDOWN_SECONDS} '
            'when tasks run serially (--max-num-workers 1); set 0 to disable. '
            'A single concurrency level has no between-level wait.',
            type=validate_cooldown,
            default=None
        )
        parser.add_argument(
            '--num-prompts',
            help='Num Prompts, Specify the number of prompts to infer and evaluate. '
            'Must be integer >= 1, If not provided, all prompts will be inferred and evaluated. '
            'Accepts 1..N integers; with multiple values each one pairs with the '
            'corresponding --batch-size value, so the number of values must match '
            'the number of --batch-size values (the same mode and combination '
            'limits as --batch-size apply). Put the positional config before '
            'these values, or separate it with "--".',
            type=validate_num_prompts,
            nargs='+',
            default=None
        )
        parser.add_argument(
            '--num-warmups',
            help='Number of warmups, Specify the number of warmups. '
            'Must be integer >= 0, use 0 to disable warmups. If not provided, the default is 1. ',
            type=validate_num_warmups,
            default=1
        )
        parser.add_argument(
            '--response-anomaly',
            action='store_true',
            default=False,
            help='Enable msProbe response anomaly detection. This command-line '
            'switch is the only way to enable the feature; detection is disabled '
            'when the flag is absent (response_anomaly.enabled in the config '
            'file is not supported and is ignored). '
            'Only supported in all/infer/infer_judge modes; perf and Agent modes are unsupported.'
        )
        parser.add_argument(
            '--response-anomaly-payload-retention',
            choices=('all', 'anomalies', 'none'),
            default=None,
            help='Select which response anomaly payloads to retain after detection. '
            'The command-line value overrides response_anomaly.payload_retention '
            'in the config file. Defaults to anomalies when neither is set.'
        )

    def _accuracy_parser(self):
        """These args are all for the accuracy evaluation."""
        parser = self.parser.add_argument_group('accuracy_args')
        parser.add_argument(
            '--merge-ds',
            help='Whether to merge dataset with multi files(mmlu, ceval)',
            action='store_true',
        )
        parser.add_argument(
            '--dump-eval-details',
            help='Whether to dump the evaluation details, including the '
            'correctness of each sample, bpb, etc.',
            action='store_true',
        )
        parser.add_argument(
            '--dump-extract-rate',
            help='Whether to dump the extract rate of evaluation (samples per sec)',
            action='store_true',
        )

    def _perf_parser(self):
        """These args are all for the performance benchmark."""
        parser = self.parser.add_argument_group('perf_args')
        parser.add_argument(
            '--pressure',
            help='Whether to enable pressure test in perf mode (only attr service)',
            action='store_true',
        )
        parser.add_argument(
            '--pressure-time',
            help=f'Pressure test time, only valid when --pressure is True.Must be integer >= 1, default is {DEFAULT_PRESSURE_TIME} seconds',
            type=validate_pressure_time,
            default=DEFAULT_PRESSURE_TIME
        )
        parser.add_argument(
            '--spec-decode',
            help='Enable speculative decoding metrics collection. Only effective in --mode perf.',
            action='store_true',
            default=False,
        )

    def _custom_dataset_parser(self):
        """These args are all for the quick construction of custom datasets."""
        parser = self.parser.add_argument_group('custom_dataset_args')
        parser.add_argument('--custom-dataset-path', type=str)
        parser.add_argument('--custom-dataset-meta-path', type=str)
        parser.add_argument('--custom-dataset-data-type',
                            type=str,
                            choices=['mcq', 'qa'])
        parser.add_argument('--custom-dataset-infer-method',
                            type=str,
                            choices=['gen'])

    def _agent_parser(self):
        """These args are all for the harbor agent evaluation (mode=agent)."""
        parser = self.parser.add_argument_group('agent_args')
        parser.add_argument(
            '-a',
            '--agent',
            help='Agent name (see harbor AgentName) or a custom agent import '
            'path (module.path:ClassName)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--agent-import-path',
            help='Import path of a custom agent (module.path:ClassName)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--model',
            help='Model name for the agent (can be used multiple times)',
            nargs='+',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--api-base',
            help='Model service base url (unified semantic parameter)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--agent-api-key',
            help='API key for the model service (agent semantic parameter)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--ak',
            '--agent-kwarg',
            dest='agent_kwarg',
            help="Additional agent kwarg in 'key=value' format "
            "(can be used multiple times)",
            action='append',
            nargs='+',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--ae',
            '--agent-env',
            dest='agent_env',
            help="Environment variable for the agent in 'KEY=VALUE' format "
            "(can be used multiple times)",
            action='append',
            nargs='+',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--agent-deps',
            help='Path to an offline agent deps bundle (<agent>.tar.gz), or a '
            'directory of per-base-image bundles auto-matched at runtime',
            type=str,
            default=None,
        )
        parser.add_argument(
            '-p',
            '--agent-dataset-path',
            help='Local dataset path (or a single task directory)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '-d',
            '--dataset',
            help='Remote dataset name@version (registry or package)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '-n',
            '--n-concurrent',
            help='Number of concurrent trials to run',
            type=int,
            default=None,
        )
        parser.add_argument(
            '-k',
            '--n-attempts',
            help='Number of attempts per trial',
            type=int,
            default=None,
        )
        parser.add_argument(
            '-e',
            '--environment',
            help='Harbor environment type (docker, daytona, e2b, modal, ...)',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--timeout-multiplier',
            help='Multiplier for task timeouts',
            type=float,
            default=None,
        )
        parser.add_argument(
            '--max-retries',
            help='Maximum number of retry attempts',
            type=int,
            default=None,
        )
        parser.add_argument(
            '--include-task-name',
            help='Task name to include (supports glob, can be used multiple times)',
            nargs='+',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--exclude-task-name',
            help='Task name to exclude (supports glob, can be used multiple times)',
            nargs='+',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--n-tasks',
            help='Maximum number of tasks to include from the dataset',
            type=int,
            default=None,
        )
        parser.add_argument(
            '--disable-verification',
            help='Disable the verifier',
            action='store_true',
            default=None,
        )
        parser.add_argument(
            '--force-build/--no-force-build',
            help='Whether to force rebuild the environment',
            action=argparse.BooleanOptionalAction,
            default=None,
        )
        parser.add_argument(
            '--host-network',
            help='Run all task containers sharing the host network '
            '(docker-compose network_mode: host)',
            action='store_true',
            default=None,
        )
        parser.add_argument(
            '--extra-docker-compose',
            help='Additional Docker Compose overlay file path. '
            'Can be used multiple times (one file each).',
            action='append',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--delete/--no-delete',
            help='Whether to delete the environment after completion',
            action=argparse.BooleanOptionalAction,
            default=None,
        )
        parser.add_argument(
            '--purge-exception-cases',
            help='Before execution, delete all case dirs that ended with an '
            'exception (from each job result.json exception_stats), to '
            'automatically retry them. Only effective when --reuse is set.',
            action='store_true',
            default=False,
        )
        parser.add_argument(
            '-q',
            '--quiet',
            help='Suppress individual trial progress displays',
            action='store_true',
            default=None,
        )
        parser.add_argument(
            '-y',
            '--yes',
            help='Automatically confirm environment variable prompts',
            action='store_true',
            default=None,
        )
        parser.add_argument(
            '--env-file',
            help='Path to a .env file',
            type=str,
            default=None,
        )
        parser.add_argument(
            '--monitor-port',
            help='Port of the harbor monitor HTTP service (0 = disabled, default 0)',
            type=int,
            default=0,
        )
    def _api_model_parser(self):
        """API 模型通用参数，覆盖执行的所有模型配置（mindie_api/tgi_api/triton_api/vllm_api）。

        All args default to None so that they only take effect when explicitly
        specified on the command line.
        """
        parser = self.parser.add_argument_group('api_model_args')
        parser.add_argument('--path', type=str, default=None,
                            help='Path override for all API model configs')
        parser.add_argument('--model-name', type=str, default=None,
                            help='Model name override. Written to the `model` or `model_name` '
                            'field depending on the model type. Named --model-name to avoid '
                            'confusion with --models')
        parser.add_argument('--request-rate', type=float, default=None,
                            help='Request rate override in the range [0, 64000]')
        parser.add_argument('--prefill-concurrency', type=int, default=None,
                            help='Global number of streaming requests allowed before their first token; 0 disables it')
        parser.add_argument('--retry', type=int, default=None,
                            help='Retry count override in the range [0, 1000]')
        parser.add_argument('--api-key', type=str, default=None,
                            help='API key override')
        parser.add_argument('--host-ip', type=str, default=None,
                            help='Host ip override')
        parser.add_argument('--host-port', type=int, default=None,
                            help='Host port override in the range (0, 65536)')
        parser.add_argument('--url', type=str, default=None,
                            help='Endpoint url override')
        parser.add_argument('--max-out-len', type=int, default=None,
                            help='Max output length override')
        parser.add_argument('--batch-size', type=validate_batch_size, nargs='+',
                            default=None,
                            help='Batch size override in the range (0, 100000]. '
                            'Accepts 1..N unique integers. Two or more values are '
                            'only supported in --mode perf / --mode perf_viz / --mode agentx')
        parser.add_argument(
            '--trust-remote-code',
            action=argparse.BooleanOptionalAction,
            default=None,
            help='Trust remote code override (--trust-remote-code / --no-trust-remote-code)'
        )
        parser.add_argument('--generation-kwargs', type=json.loads, default=None,
                            help='Generation kwargs override as a JSON object, '
                            'e.g. \'{"temperature": 0.01, "ignore_eos": false}\'. '
                            'The `stream` key is not allowed here, use --stream instead.')
        parser.add_argument('--model-abbr', type=str, default=None,
                            help='Model abbr override; requires exactly one model. '
                            'With multiple --batch-size values each combination '
                            'appends -bs{N}; a single batch size keeps it unchanged')
        parser.add_argument(
            '--stream',
            action=argparse.BooleanOptionalAction,
            default=None,
            help='Stream override (--stream / --no-stream); only streaming can measure TTFT/TPOT'
        )
        parser.add_argument(
            '--use-timestamp',
            action=argparse.BooleanOptionalAction,
            default=None,
            help='use_timestamp override (--use-timestamp / --no-use-timestamp); '
            'request_rate is ignored when enabled'
        )

    def _synthetic_dataset_parser(self):
        """这些参数用于覆盖随机合成数据集配置，均为单值，1:1 映射配置字段。"""
        parser = self.parser.add_argument_group('synthetic_dataset_args')
        parser.add_argument('--request-count', type=validate_request_count, default=None,
                            help='Override RequestCount of the single random synthetic dataset '
                            '(sample pool size, 1 <= v <= 2^20)')
        parser.add_argument('--tokenid-config-request-size', type=validate_request_size,
                            default=None,
                            help='Override TokenIdConfig.RequestSize of the synthetic dataset '
                            '(total input length in tokens, 1 <= v <= 2^20)')
        parser.add_argument('--tokenid-config-prefix-len', type=validate_prefix_len,
                            default=None,
                            help='Override TokenIdConfig.PrefixLen of the synthetic dataset '
                            '(absolute token count, 0 <= v <= RequestSize)')
        parser.add_argument('--string-config-input', type=json.loads, default=None,
                            help='Override StringConfig.Input as a JSON object, '
                            'e.g. \'{"Method": "uniform", "Params": {"MinValue": 1, "MaxValue": 1024}}\'')
        parser.add_argument('--string-config-output', type=json.loads, default=None,
                            help='Override StringConfig.Output as a JSON object')
        parser.add_argument('--dataset-abbr', type=str, default=None,
                            help='Dataset abbr override (no suffix is appended); '
                            'requires exactly one dataset')

    def _agentx_parser(self):
        """AgentX 专有参数：支持不写配置文件，直接由命令行发起 profile。"""
        parser = self.parser.add_argument_group('agentx_args')
        parser.add_argument('--endpoint', type=str, default=None,
                            help='Chat Completions endpoint path appended to --url; '
                                 'defaults to /v1/chat/completions')
        parser.add_argument('--agentx-run-mode', choices=['benchmark', 'smoke'], default=None,
                            help='Execution policy. benchmark preserves the official preset; '
                            'smoke permits explicit short runs and is never benchmark-valid')
        parser.add_argument('--agentx-duration', type=float, default=None,
                            help='Profiling duration in seconds, mapped to '
                            '--benchmark-duration; benchmark requires >= 900 and '
                            'defaults to the agentx preset (3600), smoke defaults to 60')
        parser.add_argument('--agentx-trace-limit', type=int, default=None,
                            help='Smoke-only trace entry limit, mapped to '
                            '--num-dataset-entries; defaults to 4 in smoke mode and is '
                            'forbidden in benchmark mode')
        parser.add_argument('--agentx-dataset-path', type=str, default=None,
                            help='Local Weka trace directory (traces.jsonl). When omitted, '
                            'the public dataset is downloaded by the harness')
        parser.add_argument('--agentx-dataset-variant', choices=['full', '256k'], default=None,
                            help='Required trace corpus variant in --mode agentx: full or 256k; '
                                 'not required in --mode agentx_raw')
        parser.add_argument('--agentx-python', type=str, default=None,
                            help='Interpreter that has agentx-harness installed')
        parser.add_argument('--agentx-bin', type=str, default=None,
                            help='Explicit agentx executable; by default it is resolved '
                            'next to --agentx-python')
        parser.add_argument('--agentx-env', action='append', default=[], metavar='KEY=VALUE',
                            help='Extra environment variable for the harness subprocess; '
                            'repeatable')
        parser.add_argument('--agentx-extra-arg', type=str, default=None, metavar='ARGS',
                            help='Raw agentx options appended to the end of the composed '
                            '`agentx profile` command; options already generated by AISBench '
                            '(e.g. --concurrency/--output-artifact-dir) take precedence, '
                            'and conflicting extra options are ignored and recorded in the '
                            'manifest. Quote the whole value with SINGLE '
                            'quotes so the shell passes it as one argument, e.g. '
                            "--agentx-extra-arg '{ --max-context-length 204800 --random-seed 0 }'. "
                            'Inner double quotes are allowed; if the value itself contains a '
                            "single quote, close and reopen it as '\"'\"'. "
                            'In --mode agentx_raw this option is required and must describe the '
                            'whole agentx command ')
