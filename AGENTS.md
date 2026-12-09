# AGENTS.md — Notes for AI Coding Assistants

How to run **rpg2md** (PDF to Markdown converter) without getting stuck on prompts.

## Setup
- Use the project's virtual environment: `./.venv/bin/python rpg2md.py ...` (Windows: `.\.venv\Scripts\python rpg2md.py`). Don't install packages or change the environment without asking the user.
- Run commands from the repo root.

## Don't use the interactive wizard
- Running `rpg2md.py` with **no arguments**, or with `-i`, starts the interactive setup wizard, which waits for answers to numbered prompts.
- Always pass a preset or explicit flags, for example `--preset digital_rulebook`.

## Where files go
- Input: `_input/` (all PDFs there are converted unless you pass `--file`).
- Output: `_output/<DocName>/<DocName>.md` plus `_output/<DocName>/_assets/` for images.

## Common commands
```bash
# All PDFs in _input/ with a saved preset (presets/: default, digital_rulebook, vintage_scans, vintage_scans_v2)
./.venv/bin/python rpg2md.py --preset digital_rulebook

# One PDF, a page range
./.venv/bin/python rpg2md.py --file "Rulebook.pdf" --pages 10-25

# Pipeline choice: modular (default, fast), granite, granite-v2, vlm
./.venv/bin/python rpg2md.py --pipeline granite-v2 --naming-scheme heading --vlm none

# Heading levels: automatic by default (bookmarks, then heading numbers, then font sizes)
./.venv/bin/python rpg2md.py --preset default --headings      # force heading levels on
./.venv/bin/python rpg2md.py --preset default --no-headings   # flat ## headings

# Overwrite existing output
./.venv/bin/python rpg2md.py --preset default --overwrite
```

## Models
- Some pipelines and alt-text options need models that can be large (for example Granite Docling v2 500M, about 1.2 GB). Don't run `--download-models` or trigger a model download without asking the user first.

## Check the output afterward
- Look at the console notes (lines starting with 🔖) to see which heading method was used, and whether there was a flat-heading warning.
- Check the heading levels in the Markdown (`grep -n "^#" _output/<DocName>/<DocName>.md`).
- Read the **Known Issues & Limitations** section in [README.md](README.md): font-guessed deep heading levels can collapse together, words can be glued at line breaks, complex tables can break, and bold run-in labels or stat-block text can become false headings.
