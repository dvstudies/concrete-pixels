# Pipeline Framework Library

Runtime-only library for building CSV enrichment pipelines from JSON config.

This package contains the core framework only: base classes, config parsing,
dynamic class loading, template resolution, step execution, and the runner. It
does not include CLI scripts, example configs, built-in steps, built-in loaders,
or vLLM server helpers.

## Install

```bash
python3 -m pip install -e /home/rtx6000/andrea_alf/pipeline_framework_library
```

If your system Python is externally managed, use a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e /home/rtx6000/andrea_alf/pipeline_framework_library
```

## Use From Another Project

```python
from pipeline_framework_library import (
    BaseDataLoader,
    BaseStep,
    PipelineRunner,
    load_config,
)
```

Subclass `BaseDataLoader` and `BaseStep` in your own project:

```python
from pipeline_framework_library import BaseStep


class MyStep(BaseStep):
    def run_batch(self, values):
        return [value.upper() for value in values]
```

Use fully qualified import paths in JSON config:

```json
{
  "class": "my_project.steps.MyStep"
}
```

Run a pipeline from your project code:

```python
from pipeline_framework_library import PipelineRunner, load_config


config = load_config("pipeline.json")
PipelineRunner(config).run(force=True)
```

Legacy paths from the old flat source tree, such as `steps.text.MyStep`,
`loaders.pdf.PDFChunkLoader`, or `from base import BaseStep`, are not supported.
