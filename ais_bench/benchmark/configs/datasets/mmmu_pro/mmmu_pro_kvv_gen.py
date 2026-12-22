from ais_bench.benchmark.datasets.mmmu_pro_kvv import (
    MMMUProKVVDataset,
    MMMUProKVVEvaluator,
    MMMUProKVVGenInferencer,
)
from ais_bench.benchmark.openicl.icl_prompt_template.icl_prompt_template_mm import MMPromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever

mmmu_pro_infer_cfg = {
    "prompt_template": {
        "type": MMPromptTemplate,
        "template": {
            "round": [
                {
                    "role": "HUMAN",
                    "prompt_mm": {
                        "image": {"type": "image_url", "image_url": {"url": "{image}", "detail": "auto"}},
                        "text": {"type": "text", "text": "{question}"},
                    },
                },
            ],
        },
    },
    "retriever": {"type": ZeroRetriever},
    "inferencer": {"type": MMMUProKVVGenInferencer},
}

mmmu_pro_datasets = [
    {
        "abbr": "mmmu_pro_kvv",
        "type": MMMUProKVVDataset,
        "path": "MMMU/MMMU_Pro",
        "revision": "0d7426df4ccb3d8704a992fe6850abee7c262127",
        "reader_cfg": {"input_columns": ["content"], "output_column": "answer"},
        "infer_cfg": mmmu_pro_infer_cfg,
        "eval_cfg": {"evaluator": {"type": MMMUProKVVEvaluator}, "extra_detail_fields": ["id", "fallback"]},
    },
]
