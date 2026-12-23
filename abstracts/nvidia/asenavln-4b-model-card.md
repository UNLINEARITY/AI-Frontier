# ASENA-VLN-4B model card

[Official source](https://huggingface.co/nvidia/asenavln-4b)

## ASENA-VLN-4B

ASENA-VLN-4B is a vision-language navigation model fine-tuned from Qwen3-VL-4B-Instruct. It reads a navigation instruction and the egocentric RGB frames of the episode so far. It predicts the route ahead as metric waypoints in the agent's body frame, and whether the route ends there.

Part of ASENA: Self-evolving Agents for Embodied Navigation (arXiv). The inference code is the asena_vln/ folder of the ASENA code release.

This model is intended for noncommercial research. The model card describes the training data, the 100-episode R2R evaluation, overlap between training and validation scenes, and limitations for physical deployment.
