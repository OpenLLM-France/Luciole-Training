"""Shared configuration for the safety DPO pipeline.

All intermediate and final files are written under the data directory, given by
the SAFETY_DPO_DIR environment variable, or by default
$OpenLLM_OUTPUT/data/posttraining/nemotron_safety_dpo. The Slurm scripts in
slurm/ use the same directory.
"""

import json
import os

here = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(here, "config.json"), "r") as f:
    config = json.load(f)


def get_data_dir():
    data_dir = os.environ.get("SAFETY_DPO_DIR")
    if data_dir:
        return data_dir
    output = os.environ.get("OpenLLM_OUTPUT")
    if not output:
        raise RuntimeError("Set SAFETY_DPO_DIR, or OpenLLM_OUTPUT (see the repository README).")
    return os.path.join(output, "data", "posttraining", "nemotron_safety_dpo")


data_dir = get_data_dir()
