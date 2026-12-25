from mmengine import read_base

with read_base():
    from .gsm8k_gen_0_shot_cot_chat_prompt import gsm8k_datasets

# Keep the smoke run small under AISBENCH_SMOKE_FAST (PR mode).
if __import__('os').environ.get('AISBENCH_SMOKE_FAST') == '1':
    gsm8k_datasets[0]['reader_cfg']['test_range'] = '[0:20]'
