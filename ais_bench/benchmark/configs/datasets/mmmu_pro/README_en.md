# MMMU_Pro
English | [中文](README.md)
## Dataset Introduction
MMMU-Pro tests reasoning across disciplines with multimodal multiple-choice questions. The standard split supplies the question and options as text alongside images. The vision split embeds the question and options in the images.

> 🔗 [MMMU-Pro dataset homepage](https://huggingface.co/datasets/MMMU/MMMU_Pro)

## Evaluate with Kimi Vendor Verifier settings

`mmmu_pro_kvv_gen` follows the [KVV mmmu task](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/blob/28399351e21dfb5ed94d509c7fb1874b1fea7d20/mmmu_pro_vision.py). It reads all 1,730 test examples from `standard (10 options)` in a [pinned Hugging Face snapshot](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127). Each message starts with the JPEG images in numeric order. The text retains the original `<image N>` markers and includes the actual list of options and KVV instructions. The number of options varies by question.

```bash
ais_bench --models vllm_api_mmmu_pro_kvv --datasets mmmu_pro_kvv_gen \
  --url http://127.0.0.1:8000 --model-name "$MODEL_NAME" --num-warmups 0
```

Set `MODEL_NAME` to the name served by your endpoint. Supply the server root in `--url`. The client appends `/v1/chat/completions`. The first run needs Hugging Face access. For offline use, set `path` in the [dataset config](mmmu_pro_kvv_gen.py) to the absolute path of the snapshot root. Keep `README.md` and both `standard (10 options)/test-*.parquet` shards.

The [model preset](../../models/vllm_api/vllm_api_mmmu_pro_kvv.py) follows [KVV's open-source K3 settings](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/blob/28399351e21dfb5ed94d509c7fb1874b1fea7d20/run_eval.sh#L213-L251) with `reasoning_effort=max`, `temperature=1.0`, `top_p=0.95`, `max_tokens=98304`, streaming, 50 concurrent requests and one epoch. Match the model, deployment and thinking mode on both sides. The `--generation-kwargs` option replaces all generation parameters. For an open-source K2 server, append the corresponding flags to the command above.

| KVV mode | Additional flags |
| --- | --- |
| K2 thinking | `--max-out-len 65536 --generation-kwargs '{"temperature":1.0,"top_p":0.95,"chat_template_kwargs":{"thinking":true}}'` |
| K2 non-thinking | `--max-out-len 65536 --generation-kwargs '{"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"thinking":false}}'` |

For the Kimi API, set `thinking` and related fields according to [KVV's kimi mode](https://github.com/MoonshotAI/Kimi-Vendor-Verifier/blob/28399351e21dfb5ed94d509c7fb1874b1fea7d20/eval.py#L30-L77).

### Request failures and retries

The [MMMU-Pro client](../../../models/api_models/mmmu_pro_kvv_api.py) backs off and retries the entire question after a broken stream, invalid JSON, an in-stream error or a regular HTTP error. Only the successful attempt contributes text, reasoning and token counts. If the stream ends cleanly, the client keeps the text and token counts even when both `finish_reason` and `[DONE]` are missing. The default limit is four attempts including the initial request. Both `--retry 0` and `--retry 1` send just one request. Exhausted requests go to the failure file and are excluded from scoring. AISBench timeout settings still apply.

As in Inspect AI 0.3.158 used by KVV, certain context length and content filtering errors with HTTP 400, 403 or 422 pass the error message to the scorer. This includes plain-text HTTP 400 responses containing `input length`. Unparseable messages can trigger random selection. Check `kvv_request` in the prediction JSONL. Its `attempts` and `http_status` fields record the attempt count and final status. `retry_errors` lists previous failure types and `error_code` identifies API errors scored as text.

### Scoring

The scorer reads the final message content and checks the last `Answer:` first. If all parsing rules fail, KVV picks a random option from that question's choices. Repeated scoring can vary. `random_fallbacks` counts these selections. `scored` counts graded examples and `failed` counts requests excluded from scoring. Check for `scored=1730` and `failed=0` before comparing full runs.

`accuracy` is a percentage. `kvv_accuracy` and `kvv_stderr` report the fraction correct and its standard error on a 0 to 1 scale. See `results/<model-abbr>/mmmu_pro_kvv.json` for full precision. With `--dump-eval-details`, each entry in `details` includes the original question `id` and a boolean `fallback` indicating whether the scorer picked an option at random.

## Deploy data for the original TSV tasks
- The accuracy evaluation of this dataset was aligned with OpenCompass's multimodal evaluation tool VLMEvalkit, and the dataset format was the tsv file provided by OpenCompass
- Dataset download：opencompass provided link🔗options10 [https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_10c.tsv](https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_10c.tsv)🔗 vision [https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_V.tsv](https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_V.tsv)。
- It is recommended to deploy the dataset in the directory `{tool_root_path}/ais_bench/datasets` (the default path set for dataset tasks). Taking deployment on a Linux server as an example, the specific execution steps are as follows:
```bash
# Within the Linux server, under the tool root path
cd ais_bench/datasets
mkdir mmmu_pro
cd mmmu_pro
wget https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_10c.tsv
wget https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_V.tsv
```
- Execute `tree mmmu_pro/` in the directory `{tool_root_path}/ais_bench/datasets` to check the directory structure. If the directory structure matches the one shown below, the dataset has been deployed successfully:
    ```
    mmmu_pro
    ├── MMMU_Pro_10c.tsv
    └── MMMU_Pro_V.tsv
    ```

## Available Dataset Tasks
#### Basic Information
| Task Name | Introduction | Evaluation Metric | Few-Shot | Prompt Format | Import Statement | Corresponding Source Code Configuration File Path |
| --- | --- | --- | --- | --- | --- | --- |
|mmmu_pro_kvv_gen|KVV MMMU-Pro standard (10 options)|accuracy, kvv_accuracy, kvv_stderr|0-shot|Image and text|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_kvv_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_kvv_gen.py](mmmu_pro_kvv_gen.py)|
|mmmu_pro_options10_cot_gen|mmmu_pro options10 dataset thinking chain generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_cot_gen.py](mmmu_pro_options10_cot_gen.py)|
|mmmu_pro_options10_gen|mmmu_pro options10 dataset generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_options10_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_options10_gen.py](mmmu_pro_options10_gen.py)|
|mmmu_pro_vision_cot_gen|mmmu_pro vision dataset thinking chain generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_cot_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_cot_gen.py](mmmu_pro_vision_cot_gen.py)|
|mmmu_pro_vision_gen|mmmu_pro vision dataset generative task|acc|0-shot|String format|`from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_vision_gen import mmmu_pro_datasets as datasets`|[mmmu_pro_vision_gen.py](mmmu_pro_vision_gen.py)|
