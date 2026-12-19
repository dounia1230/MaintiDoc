"""Adaptation LoRA de Qwen2.5-VL sur l'export LLaMA-Factory de MAINTiDOC.

Lancement : uv run python train_qwen_vl_local.py --help
Le code est dans maintidoc.training.vlm.
"""

from maintidoc.training.vlm import main

if __name__ == "__main__":
    main()
