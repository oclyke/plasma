# plasma

Learning plasma physics, module by module. See [FRC_ROADMAP.md](FRC_ROADMAP.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync                              # create .venv and install everything from uv.lock
uv run nbstripout --install --attributes .gitattributes   # once per clone (see Notebooks)
uv run jupyter lab                   # start Jupyter using the project environment
```

## Managing packages

uv is the package manager. Dependencies live in `pyproject.toml` and are pinned in `uv.lock`. Commit both files.

```sh
uv add <package>       # install and record a new dependency
uv remove <package>    # uninstall and drop it
```

Don't use `uv pip install`. Packages installed that way aren't recorded, and the next `uv sync` or `uv run` removes them.

## Shared code

`common/` is installed into the venv as an editable package, so any notebook or script can import it, whatever folder it runs from:

```python
from common import params
params.k_b()
```

## Notebooks

- **Kernel:** use the `.venv` Python. `uv run jupyter lab` does this by default. In VS Code, choose `.venv/bin/python` as the kernel.
- **Outputs aren't committed.** A git filter ([nbstripout](https://github.com/kynan/nbstripout)) removes outputs and execution counts when you commit. Your local files keep their outputs, but anyone who clones the repo has to re-run the notebooks to see results. The filter is set up in `.git/config`, which isn't committed, so run the `nbstripout --install` command from Setup after every fresh clone. Without it, git ignores the filter and commits outputs without any warning.
- **Live-reload `common/`:** put this at the top of a notebook so changes to `common/` apply without restarting the kernel:
  ```python
  %load_ext autoreload
  %autoreload 2
  ```
