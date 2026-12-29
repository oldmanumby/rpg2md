# RPG2MD — RPG PDF to Markdown Converter

![Rules reForged Logo](Rules-reForged.png)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Docling v2](https://img.shields.io/badge/Docling-v2.157%2B-green.svg)](https://github.com/docling-project/docling)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform: macOS / Linux / Windows](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)]()

**RPG2MD** turns tabletop roleplaying game (TTRPG) PDFs, such as rulebooks, adventure modules and supplements, into clean **GitHub-flavored Markdown**, with every image saved next to it.

Put your PDFs in a folder, answer a few questions, and RPG2MD does the rest:

- **Checks each PDF for you.** Modern (digital) PDFs and scanned books are told apart automatically, and each goes to the model that suits it best. You don't need to know which is which.
- **Keeps tables and headings.** Tables become Markdown tables, and heading levels (`#`, `##`, `###`) come from the PDF's bookmarks, its heading numbers or its font sizes.
- **Keeps bold and italic on digital PDFs.** Modern PDFs keep their inline font styles, so emphasized words come out as `**bold**`, `*italic*` or `***bold italic***` in the Markdown, including when a digital PDF is converted with Granite Docling.
- **Saves every image at full quality**, named with a running number and the heading above it (`001_combat_rules.png`), so they are easy to find.
- **Writes a short caption for each image** as its alt-text, using a small built-in AI model or your own AI server.
- **Removes store watermarks automatically.** Online shops often stamp each page with a line such as your name and order number. RPG2MD spots a line that repeats at the top or bottom of most pages and removes it from the Markdown and from saved images, with no setting to turn on.
- **Removes running page numbers.** Footer or header numbers that slip into the Markdown, including `Page N` lines, are dropped when they follow the book's page sequence. Numbers that belong in the rules, tables or stat blocks stay.
- **Runs on your computer.** The AI models download once and everything runs offline after that. Nothing about your PDFs is ever uploaded.

Each book gets its own folder (`_output/<BookName>/`) with the Markdown file and an `_assets/` folder of images, ready for Obsidian, Zed, a static site generator or a wiki.

---

## Contents

- [Installation](#-installation)
- [First run: the model screen](#-first-run-the-model-screen)
- [Converting a PDF](#-converting-a-pdf)
- [Digital and scanned PDFs](#-digital-and-scanned-pdfs)
- [Image captions](#-image-captions)
- [Image names](#-image-names)
- [Presets](#-presets)
- [Command line reference](#-command-line-reference)
- [Troubleshooting](#-troubleshooting)
- [Known issues & limitations](#-known-issues--limitations)
- [Using RPG2MD with an AI assistant](#-using-rpg2md-with-an-ai-assistant)

---

## 📦 Installation

You need **Python 3.10 or newer** (3.12 recommended) and **Git**.

### macOS and Linux

```bash
git clone https://github.com/oldmanumby/rpg2md.git
cd rpg2md
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows

```powershell
git clone https://github.com/oldmanumby/rpg2md.git
cd rpg2md
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### What gets installed

- **All computers:** Docling (PDF layout, tables and the Granite Docling models) with PyTorch and Hugging Face Transformers.
- **Apple Silicon Macs only:** MLX and `mlx-vlm`, which make scanned-PDF conversion and captions much faster. `requirements.txt` installs them only on Apple Silicon (macOS on arm64); other computers skip them automatically.

### Computers without an Apple Silicon Mac

RPG2MD works on Intel Macs, Windows and Linux too. It uses PyTorch instead of MLX:

- **With an NVIDIA GPU:** install a CUDA build of PyTorch first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then `pip install -r requirements.txt`. RPG2MD uses the GPU automatically.
- **CPU only:** everything works, but scanned PDFs are slow, and **Rough scan** is very slow (RPG2MD warns you before it starts). On Linux you can save a few gigabytes by installing the CPU-only PyTorch build first:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```

Each run starts with a line that says what RPG2MD found, for example:

```text
RPG2MD v2.1.0 | 🖥️  Hardware: Apple Silicon with MLX
RPG2MD v2.1.0 | 🖥️  Hardware: CUDA GPU (NVIDIA GeForce RTX 4070)
RPG2MD v2.1.0 | 🖥️  Hardware: CPU only (no GPU found, scanned PDFs will be slow)
```

---

## 🧩 First run: the model screen

The first time you run RPG2MD, it lists the AI models it needs and asks when to download them:

```text
Before your first conversion, RPG2MD needs a few small AI models. They download once, are saved on this computer, and everything runs offline after that. Nothing about your PDFs is ever uploaded.

Required
  • Docling Layout & Tables: approx. 500 MB
      For modern PDFs. Converts the headings, text, images, and tables on each page.

  • Granite Docling v2 (500M): approx. 1.2 GB
      For older PDFs. Scans the books for headings, text, images, and tables on each page.

  • SmolVLM (256M): approx. 550 MB
      For image captions. Writes a basic caption for each image.

Optional
  • Granite Docling v2 (2B): up to 6 GB
      Slower but more accurate on rough, faded or crooked
      scans. Downloaded only if you choose "Rough scan."

  [1] Download required now (recommended)
  [2] Download required + optional now
  [3] Download each model when needed
  [4] Quit

Choice [DEFAULT=1]:
```

- **[1]** downloads the three required models now, so your first conversion starts right away.
- **[2]** also downloads the optional Rough scan model.
- **[3]** downloads each model the first time a conversion needs it.
- **[4]** quits; the screen appears again next time.

After that, RPG2MD only prints a one-line note if a required model is still missing. To see the screen again, with each model marked **Installed** or **Not downloaded**, run:

```bash
python rpg2md.py --download-models
```

Models are saved in the standard Hugging Face cache (`~/.cache/huggingface/hub`, or wherever `HF_HOME` points).

---

## 🚀 Converting a PDF

1. Put one or more PDFs in the `_input/` folder.
2. Open a terminal in the `rpg2md` folder and turn on the virtual environment. Do this **every time you open a new terminal window**:
   ```bash
   source .venv/bin/activate
   ```
   (On Windows: `.venv\Scripts\activate`.) Your prompt now starts with `(.venv)`.
3. Run RPG2MD with no options to start the setup wizard:
   ```bash
   python rpg2md.py
   ```
   Skipped step 2? Run `./.venv/bin/python rpg2md.py` instead (Windows: `.\.venv\Scripts\python rpg2md.py`).
4. Answer the questions. Press **Enter** to accept the default shown in each prompt.
5. Find the result in `_output/<BookName>/`.

### The setup wizard

This is what the wizard looks like with one digital PDF and one scanned PDF in `_input/`:

```text
============================================================
             RPG2MD - Interactive Setup Wizard
============================================================

Select Wizard Mode:
[1] Standard Setup (Essential settings)
[2] Advanced Setup (More granular control)
Choice [DEFAULT=1]:

Checking 2 PDFs in _input/...
  • Old_Module.pdf: Scanned
  • Rulebook.pdf: Digital

Scanned PDF detected. Choose a scan setting:
[1] Standard (faster)
[2] Rough scan (slower, more accurate)
Choice [DEFAULT=1]:

Write a caption for each image?
[1] Yes, built-in (SmolVLM-256M)
[2] Use my own AI server (OpenAI-compatible)
[3] No
Choice [DEFAULT=1]:

------------------------------------------------------------
-- Ready to Convert
------------------------------------------------------------
  File        : Old_Module.pdf
  Type        : Scanned
  Pipeline    : auto (detect each PDF)
  Output      : _output/Old_Module/
  File        : Rulebook.pdf
  Type        : Digital
  Pipeline    : auto (detect each PDF)
  Output      : _output/Rulebook/
  Captions    : On (built-in SmolVLM)
  Keep images : Yes

Save these settings as a preset? (y/N):

Press Enter to start (Ctrl+C to cancel)...
```

A few things only appear when they apply:

- **Use a saved preset?** is the first question, but only once you have saved a preset (see [Presets](#-presets)).
- **Scanned PDF detected** appears only when at least one PDF is a scan and the pipeline is **Auto**. If you pick a pipeline yourself, that question is skipped.
- **Output already exists (...). Overwrite?** appears on the summary screen only when a book has been converted before. Answer **N** to skip those books.
- **Advanced Setup** asks which pipeline to use after the PDFs are found, then adds two questions after the caption question:

```text
Pipeline:
[1] Auto (detect each PDF)
[2] Digital (Docling Layout & Tables)
[3] Granite Docling v2 (500M)
[4] Granite Docling v2 (2B), Rough scan
Choice [DEFAULT=1]:
```

**Auto** is the default: RPG2MD checks each PDF and picks the model for you. **Digital** uses Docling Layout & Tables for every PDF. **Granite Docling v2 (500M)** and **Granite Docling v2 (2B), Rough scan** use those models for every PDF. The summary screen shows the pipeline you chose.

```text
------------------------------------------------------------
-- Advanced Settings
------------------------------------------------------------

Keep images? (Y/n):

Heading Levels (heading hierarchy):
[1] Auto (levels from PDF bookmarks, else heading numbering, else font sizes)
[2] Always on (Docling's own inference: bookmarks, numbering and font style)
[3] Always off (flat ## headings)
Choice [DEFAULT=1]:
```

Everything else is picked for you: images are always saved at the highest quality (3x), tables always use the most accurate table model, and the compute device and number of CPU threads are detected automatically. You can still change these from the command line (see the [reference](#-command-line-reference)).

When a conversion finishes, RPG2MD asks whether you want to run another one, with the same settings or new ones.

### What you get

```text
_output/
└── Rulebook/
    ├── Rulebook.md
    └── _assets/
        ├── 001_img.png
        ├── 002_combat_rules.png
        └── 003_ancient_red_dragon.png
```

Store watermarks are removed automatically. When one is found and taken out, RPG2MD prints a line such as `🧹 Removed watermark: Brian Umberger (Order #…) from 195 pages`.

---

## 🔍 Digital and scanned PDFs

Before converting, RPG2MD checks each PDF (up to 30 pages, spread through the book):

- **Scanned:** most pages are a full-page picture with no visible text. That covers plain scans (pictures only) and scans that were run through OCR, which adds an invisible text layer on top of the page picture.
- **Digital:** everything else, such as PDFs exported from a layout program, even when they have full-page background art behind the text.

| Detected type | Model used | Notes |
|---|---|---|
| Digital | Docling Layout & Tables | Reads the PDF's own text, so it is fast and exact. |
| Scanned (Standard) | Granite Docling v2 (500M) | Reads the page pictures. Ignores any OCR text layer, which is often poor. |
| Rough scan | Granite Docling v2 (2B) | Slower but more accurate on rough, faded or crooked scans. Up to 6 GB download. |

A scanned PDF uses **Standard** unless you choose **Rough scan** in the wizard (or save it in a preset). To skip the detection and use one model for every PDF in a run, pick a pipeline in **Advanced Setup**, or use `--pipeline`:

```bash
python rpg2md.py --pipeline modular        # Docling Layout & Tables for every PDF
python rpg2md.py --pipeline granite-v2     # Granite Docling v2 (500M) for every PDF
python rpg2md.py --pipeline granite-v2-2b  # Granite Docling v2 (2B), "Rough scan", for every PDF
```

---

## 🖼️ Image captions

Captions are written into each image's Markdown alt-text, for example `![Ancient red dragon breathing fire](_assets/004_ancient_red_dragon.png)`. They are kept to 5 words or less.

**Yes, built-in (SmolVLM-256M)** is the default. It works offline with nothing to set up, on digital and scanned PDFs alike. It is a small model, so its captions are basic.

**Use my own AI server (OpenAI-compatible)** sends each image to an AI server you run, for better captions. The wizard asks for the server address only:

```text
Write a caption for each image?
[1] Yes, built-in (SmolVLM-256M)
[2] Use my own AI server (OpenAI-compatible)
[3] No
Choice [DEFAULT=1]: 2
   ↳ The model must be able to read images (a vision model).
   ↳ Examples: http://localhost:11434/v1 (Ollama), http://localhost:8000/v1 (oMLX)
   ↳ AI server address: http://localhost:11434/v1

Choose the model to use for captions:
[1] llama3.2:3b
[2] qwen2.5vl:7b
Choice [DEFAULT=1]: 2
  ✔ Server responded. Using model: qwen2.5vl:7b
```

RPG2MD checks right away that the server responds, then asks it which models it has. If there is only one, it is used without asking. If the server can't be reached, you can try another address or fall back to the built-in captions.

Common addresses:

| Server | Address |
|---|---|
| Ollama | `http://localhost:11434/v1` |
| oMLX | `http://localhost:8000/v1` |
| LM Studio | `http://localhost:1234/v1` |

From the command line:

```bash
python rpg2md.py --vlm local --vlm-url http://localhost:11434/v1
python rpg2md.py --vlm local --vlm-url http://localhost:11434/v1 --vlm-model qwen2.5vl:7b   # when the server has several models
```

**No** leaves captions out. Images still get a plain `RPG Illustration` alt-text.

---

## 🏷️ Image names

Every image name starts with one running number for the whole book, followed by the heading the image appears under:

```text
001_img.png                  (an image before the first heading)
002_combat_rules.png
003_combat_rules.png
004_ancient_red_dragon.png
```

The number never restarts, so the files sort in the order they appear in the book and each image has its own number to look up. Books with more than 999 images get four-digit numbers (`0001_...`) so the sorting still works.

---

## 💾 Presets

A preset saves your wizard answers so you can reuse them.

- **Saving:** on the summary screen, answer **y** to **Save these settings as a preset?**, then give it a name and an optional description. It is saved as `presets/<name>.json`.
- **Using in the wizard:** once you have a preset, the wizard starts with **Use a saved preset?** and lists your presets with their descriptions. Pick one to skip straight to the summary screen.
- **Using from the command line:**
  ```bash
  python rpg2md.py --preset my_preset
  ```
  Options you add on the command line override the preset.

A preset stores the caption choice (and your AI server address and model), the caption length, whether images are kept, the heading-level setting, the scan setting (Standard or Rough scan) and the pipeline. Older presets without a pipeline still load and use **Auto**. Presets from RPG2MD 1.x still load. Settings that no longer exist (such as the OCR engine, image scale or naming scheme) are ignored, with a one-line note.

---

## 🛠️ Command line reference

Running `rpg2md.py` with no options starts the wizard. With options, it converts right away without asking questions.

| Option | Default | What it does |
|---|---|---|
| `-h`, `--help` | | Show the help and exit. |
| `-v`, `--version` | | Show the version and exit. |
| `-i`, `--interactive` | | Start the setup wizard (also starts when no options are given). |
| `--preset NAME` | | Load settings from a preset you saved in `presets/`. |
| `--download-models` | | Show the model download screen (each model marked Installed / Not downloaded) and exit. |
| `--file NAME` | all PDFs | Convert one PDF from `_input/` (or a full path). |
| `--pages RANGE` | all | Pages to convert: `10-25`, `5` or `all`. |
| `--overwrite` | off | Convert again even if the book is already in `_output/`. |
| `--pipeline` | `auto` | `auto` (detect each PDF), `modular` (Docling Layout & Tables), `granite-v2` (Granite Docling v2 500M) or `granite-v2-2b` (Granite Docling v2 2B, Rough scan). |
| `--scale` | `3.0` | Image resolution scale. 3.0 is the highest quality. |
| `--no-images` | off | Don't keep images. |
| `--vlm` | `smolvlm` | Captions: `smolvlm` (built-in), `local` (your own AI server) or `none`. |
| `--vlm-url URL` | | Your AI server address for `--vlm local`, e.g. `http://localhost:11434/v1`. |
| `--vlm-model ID` | auto | Model on your AI server. Picked automatically when the server has only one. |
| `--vlm-words N` | `5` | Maximum words per caption. |
| `--table-mode` | `accurate` | Table model for digital PDFs: `accurate`, `fast` or `none`. |
| `--table-images` | off | Also save a picture of each table. |
| `--headings` | | Force heading levels on (Docling's full inference). |
| `--no-headings` | | Force flat `##` headings. |
| `--device` | `auto` | Compute device: `auto`, `mps`, `cpu` or `cuda`. |
| `--threads N` | CPU cores − 2 | Number of CPU worker threads. |

Examples:

```bash
# Every PDF in _input/, with automatic detection and built-in captions
python rpg2md.py

# One book, pages 10 to 25, converted again
python rpg2md.py --file "Rulebook.pdf" --pages 10-25 --overwrite

# No captions and flat ## headings
python rpg2md.py --vlm none --no-headings
```

### Heading levels

By default heading levels are automatic for each PDF. Properly nested bookmarks are used as they are. When the bookmarks are only one level deep (for example, ShadowHack's 96 flat bookmarks), they cannot show the book's hierarchy, so headings are ranked by font size and weight. Bookmarked headings act as section anchors, and the result is compacted to H1 to H4. When the PDF has no bookmarks, RPG2MD tries heading numbers (`3`, `3.2`, `3.2.1`, or `Chapter 3`) first, then font sizes.

Granite runs (`granite-v2` / `granite-v2-2b`) on digital PDFs rebuild flat or missing outlines from font size and weight the same way. True scans have no font sizes to go on, so when they have no nested bookmarks or usable heading numbers, RPG2MD keeps the levels Granite Docling read from the page.

Auto and Always on (`--headings`) give the same result when a PDF has bookmarks. They differ only in two cases: if the levels still come out flat, Auto writes `##` and warns, while Always on writes the real levels; and PDFs with no bookmarks, where Auto uses numbering and then fonts, while Always on uses Docling's full inference.

Afterward, all headings are shifted up so the top one is `#`. A line starting with 🔖 in the console says which method was used. If Auto still comes out flat (every heading on one level), flat `##` headings are written and the console says so; try `--headings` or `--no-headings`.

---

## 🩺 Troubleshooting

**"No PDF files found in '_input/'"**
Put your PDFs in the `_input/` folder inside the RPG2MD folder, or pass a full path with `--file`.

**A book was skipped ("already converted")**
Its output folder already exists. Answer **y** to the overwrite question in the wizard, or add `--overwrite`.

**A model download failed or stopped**
Check your internet connection and run `python rpg2md.py --download-models` to see which models are missing and download them again. Downloads pick up where they left off.

**A digital PDF came out as "Scanned" (or the other way round)**
Override the detection with `--pipeline modular` (digital) or `--pipeline granite-v2` (scanned).

**"Couldn't reach" my AI server**
Make sure the server is running and the address ends in `/v1`, for example `http://localhost:11434/v1` for Ollama or `http://localhost:8000/v1` for oMLX. The model you pick must be a vision model that can read images.

**"The AI server has several models"**
From the command line, choose one with `--vlm-model`. The wizard shows a numbered list instead.

**Scanned PDFs are very slow**
Check the hardware line at the start of the run. On a computer with no GPU ("CPU only"), Granite Docling runs on the processor, which can take a minute or more per page, and Rough scan takes several minutes per page. On an Apple Silicon Mac, make sure MLX was installed (the line should say "Apple Silicon with MLX").

**The heading levels look wrong**
Try `--headings` to force Docling's full heading inference, or `--no-headings` for flat `##` headings.

**Captions are odd or cut short**
The built-in SmolVLM model is small and captions are limited to 5 words. For better captions, use your own AI server with a larger vision model, or raise `--vlm-words`.

---

## ⚠️ Known issues & limitations

RPG2MD leans on Docling's layout and heading analysis, so the Markdown is only as good as what the PDF gives it. Please check the output before you rely on it.

- **Heading levels from font size and weight**: when bookmarks are missing or only one level deep, levels ranked from the type are often right for the top levels, but similar sizes can still share a heading level, and the result is kept to H1 to H4. Scanned PDFs often come out flat because they have no font sizes to rank.
- **Glued-together words**: when a word is split across a line break, RPG2MD can't always tell a real hyphen from a line-break hyphen, and some PDFs have no space where one should be (`psionicsusing`, `youmold`).
- **Complex tables**: tables with several header rows, merged cells or unusual layouts can come out broken, or be saved as an image.
- **Table of contents**: a book's contents pages often come out as a jumbled table, especially two-column contents, with page numbers in the wrong cells. Most people delete the table of contents from the Markdown after converting, since the headings already give the book's structure.
- **Watermarks on scanned PDFs**: store watermarks are found from the PDF's text. A scanned PDF without a text layer has no text to check, so its watermarks can't be detected and stay in the Markdown and images.
- **Password-protected PDFs**: PDFs that need a password to open can't be converted, because RPG2MD has no way to enter one. PDFs that are only locked against copying, editing or printing convert normally.
- **False headings**: bold run-in labels and stat-block text (`Casting Time…`, `TRAITS`, `ACTIONS`) can be picked up as headings.
- **Basic built-in captions**: SmolVLM is small, so its captions can be vague or wrong.
- **It depends on the PDF**: results vary with how the PDF was made (digital export, scan, OCR, which tool produced it).

---

## ❓ FAQ

### Docling is powerful on its own. What does RPG2MD add?

Docling does the heavy lifting: layout analysis, multi-column reading order, table parsing and the Granite Docling models are all Docling features. RPG2MD tunes them for tabletop books and wraps them in a simple workflow:

- **Automatic PDF type detection**: digital and scanned PDFs each go to the right model without you choosing.
- **Self-contained book folders**: each PDF becomes `_output/<BookName>/` with its own `_assets/` folder and `.md` file.
- **Numbered, meaningful image names** with captions as alt-text.
- **Automatic store watermark removal**: a watermark line that repeats at the top or bottom of most pages, such as your name and order number, is removed from the Markdown and from saved images.
- **Running page numbers**: footer or header numbers that leak into the Markdown are removed when they sit at the page edge and follow the book's page sequence.
- **Heading levels** from nested bookmarks, heading numbers, or font size and weight. Flat bookmark lists are ranked from the type and compacted to H1 to H4.
- **Bold and italic on digital PDFs**: stock Docling drops inline font styles on digital PDFs, so emphasized words come out plain. RPG2MD reads those font styles back and writes `**bold**`, `*italic*` and `***bold italic***` in the Markdown. The same pass runs after Granite Docling when the PDF still has a digital text layer, and it skips pure scans.
- **A short wizard and presets** instead of dozens of Docling options, plus a one-time model screen so runs never stall on a silent download.

---

## 🤖 Using RPG2MD with an AI assistant

AI coding assistants can run RPG2MD for you. Point the assistant at [AGENTS.md](AGENTS.md), which tells it how to use the virtual environment, avoid the interactive wizard, and check the result. A sample request:

> Convert pages 10 to 25 of `_input/Rulebook.pdf` to Markdown with flat `##` headings. Don't use the wizard, and don't download any models without asking me.

```bash
./.venv/bin/python rpg2md.py --file "Rulebook.pdf" --pages 10-25 --no-headings
```

---

## 🧪 Running the tests

```bash
python -m unittest discover -s tests
```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! See the [issues page](https://github.com/oldmanumby/rpg2md/issues).

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
