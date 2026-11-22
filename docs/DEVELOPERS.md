# Developer documentation

### Project structure

```
data/               # not commited.
docs/
  - DEVELOPERS.md   # Overview for other teammates. Examples of commands
notebooks/          # .ipynb files
outputs/            # saved models, figures,
                    # slurm job logs (logs not commited!)
presentations/      # interim and final presentation report, slides (?)
src/                # source code
```

### Installing dependencies

```bash
pip install -e ".[dev, dl]"
```

It is suggested to use Python's virtual environments.
In VCS
```
>Python: select interpreter
+ create virtual Environment...
Quick Create
```
Then you can use 
```
.\.venv\Scripts\activate
```
to activate the venv and keep packages organized to your project.
```
deactivate
```
### Linting and formatting

CI runs these on every push to `main` and on pull requests. Run them locally before pushing:

```bash
ruff check src --fix      # lint
ruff format src           # format (CI runs --check)
```
