"""Round-1 SFT of a Qwen3.5-4B LoRA on the official trajectories (stdlib at import time).

torch / transformers / peft are imported lazily inside `sft.train`; everything else here
(config validation, adapter checks, step planning, metadata) runs on a CPU-only machine.
This package must not import the research toolkit (`adlresearch`): it is part of the submission.
"""
