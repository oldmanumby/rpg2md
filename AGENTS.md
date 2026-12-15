# AGENTS.md — Notes for AI Coding Assistants

How to run **rpg2md** (PDF to Markdown converter) without getting stuck on prompts.

## Setup
- Use the project's virtual environment: `./.venv/bin/python rpg2md.py ...` (Windows: `.\.venv\Scripts\python rpg2md.py`). Don't install packages or change the environment without asking the user.
- Run commands from the repo root.

## Don't use the interactive wizard
- Running `rpg2md.py` with **no arguments**, or with `-i`, starts the interactive setup wizard, which waits for answers to numbered prompts.
- Always pass explicit flags (or `--preset <name>` if the user has saved one in `presets/`).
- On a brand-new install the first run shows a **model download screen** and waits for a choice. If nothing can be typed (no stdin), it acts as "[3] Download each model when needed". Ask the user before choosing [1] or [2]; they download about 2 GB (or up to 8 GB with the optional 2B model).

## Where files go
- Input: `_input/` (all PDFs there are converted unless you pass `--file`).
- Output: `_output/<DocName>/<DocName>.md` plus `_output/<DocName>/_assets/` for images, named `001_<heading>.png`, `002_<heading>.png`, ...

## How each PDF is handled
- Each PDF is checked first. **Digital** PDFs go through Docling Layout & Tables (`modular`). **Scanned** PDFs (page images with no text, or with an invisible OCR text layer) go through Granite Docling v2 500M (`granite-v2`).
- `--pipeline modular | granite-v2 | granite-v2-2b` overrides the detection for every PDF in the run. `granite-v2-2b` is the slow "Rough scan" model (up to 6 GB download).

## Common commands
```bash
# All PDFs in _input/, automatic PDF type detection, built-in captions
./.venv/bin/python rpg2md.py --overwrite

# One PDF, a page range
./.venv/bin/python rpg2md.py --file "Rulebook.pdf" --pages 10-25

# No captions, or captions from the user's own OpenAI-compatible server
./.venv/bin/python rpg2md.py --vlm none
./.venv/bin/python rpg2md.py --vlm local --vlm-url http://localhost:11434/v1

# Heading levels: automatic by default (bookmarks, then heading numbers, then font sizes)
./.venv/bin/python rpg2md.py --headings      # force heading levels on
./.venv/bin/python rpg2md.py --no-headings   # flat ## headings
```

## Models
- Models download from Hugging Face into `~/.cache/huggingface/hub` the first time they are needed. Don't run `--download-models` or trigger a download of a model that isn't installed yet without asking the user first. `--download-models` shows which models are installed.

## Check the output afterward
- Look at the console notes (lines starting with 🔖) to see which heading method was used, and whether there was a flat-heading warning.
- Check the heading levels in the Markdown (`grep -n "^#" _output/<DocName>/<DocName>.md`).
- Read the **Known Issues & Limitations** section in [README.md](README.md).
