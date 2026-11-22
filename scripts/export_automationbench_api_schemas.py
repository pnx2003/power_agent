#!/usr/bin/env python3
"""Export API tool schemas from AutomationBench's official runner."""

from __future__ import annotations

import json

from datasets import Dataset

from automationbench.rubric import create_rubric
from automationbench.runner import AutomationBenchEnv


def main() -> None:
    environment = AutomationBenchEnv(
        dataset=Dataset.from_list([]),
        rubric=create_rubric(),
        toolset="api",
    )
    print(json.dumps(environment._all_oai_tools, ensure_ascii=False))


if __name__ == "__main__":
    main()
