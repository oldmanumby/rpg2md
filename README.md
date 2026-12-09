# RPG2MD — RPG PDF to Markdown Converter

![Rules reForged Logo](Rules-reForged.png)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Docling v2](https://img.shields.io/badge/Docling-v2.157%2B-green.svg)](https://github.com/docling-project/docling)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform: macOS / Linux / Windows](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)]()

**RPG2MD** is an automated conversion tool built to transform tabletop roleplaying game (TTRPG) rulebooks, adventure modules, and supplements into clean, structured **GitHub-flavored Markdown**.

Powered by **Docling v2** and **IBM Granite Docling (258M VLM and v2 500M VLM)**, it solves the most common PDF conversion hurdles in tabletop gaming books:
- **Self-Contained Book Folders**: Every converted PDF generates its own dedicated project folder (`_output/<DocName>/`) with `_assets/` and `<DocName>.md` for 100% portability (ideal for Obsidian, Zed, static site generators, and web publishing).
- **Dual Pipeline Architecture**: Choose between the blazing-fast **Modular Pipeline** (for modern digital rulebooks) or the end-to-end **VLM Passover** via IBM Granite Docling (for tricky scans, warped pages, and complex visual sidebars). VLM Passover offers two models: the original **Granite Docling 258M** and the newer, more accurate **Granite Docling v2 500M** (runs on Apple Silicon via MLX).
- **Preset Management System**: Save your customized wizard settings as named `.json` presets in `./presets/` and recall them instantly via wizard or CLI flag.
- **Automated Model Preflight**: Built-in models (**Granite Docling 258M**, **Granite Docling v2 500M**, **SmolVLM**, **EasyOCR**) are automatically verified in `~/.cache/huggingface/hub/` and downloaded on-demand with visual status rather than pausing silently.
- **Multi-Column Layout Preservation**: Accurately tracks reading flow across 2-column and 3-column layouts without jumping across gutters.
- **Dynamic Image Naming**: Automatically names extracted images sequentially (`img_001.png`), with custom prefixes (`dnd5e_001.png`), or based on the **preceding section heading** (`combat_rules_001.png`, `ancient_red_dragon_001.png`).
- **AI-Powered Image Descriptions (Alt-Text)**: Automatically generates concise 5-word Markdown image alt-text using built-in local models (**SmolVLM-256M**) or local Vision LLM endpoints (**Qwen2.5-VL**, **DeepSeek-OCR-2**).
- **Multi-Engine OCR**: Seamlessly switch between Native Digital Text (0% error rate), **Apple Vision** (M2/M3 Neural Engine), **Docling RapidOCR**, **EasyOCR** (for vintage/weathered scans), and **Tesseract OCR**.
- **Complex Table & Stat Block Parsing**: Uses IBM TableFormer and DocTags OTSL vocabulary for multi-line wrapped cells, spell progression charts, and monster stat blocks.
- **Continuous Multi-Batch Conversion**: Interactive post-job continuation loop allows converting multiple PDFs or folders consecutively with retained or adjusted settings without restarting the script.
- **Automatic Heading Levels**: Heading depth is chosen for each PDF automatically: from the PDF's bookmarks first, then from heading numbers (`3`, `3.2`, `3.2.1`), then from font sizes. If the result is still flat, a console warning says so. `--headings` and `--no-headings` override the choice.
- **True Heading Depth**: When heading levels are on, headings are written at their real depth (`#` for level 1, `##` for level 2, and so on) instead of one level too deep.
- **Level Normalization**: If the shallowest heading in a document is deeper than `#`, every heading is shifted up so the top one becomes `#`, keeping the gaps between levels.
- **Cleaner Text**: HTML entities that leak into the text are decoded (`D&amp;D` → `D&D`), and leftover soft hyphens from line breaks are removed (a word split as `breakwa` + soft hyphen + ` ters` becomes `breakwaters`).

---

## 📁 Directory Structure

```text
rpg2md/
├── _input/                   # Drop your PDF files here
├── _output/                  # Generated self-contained project folders
│   └── <DocName>/            # Dedicated book project folder
│       ├── _assets/          # Isolated book assets (img_001.png, combat_001.png, ...)
│       └── <DocName>.md      # Converted Markdown document
├── presets/                  # Saved conversion presets (*.json)
│   ├── digital_rulebook.json
│   ├── vintage_scans.json
│   └── vintage_scans_v2.json
├── tests/                    # Automated unit tests
│   └── test_rpg2md.py
├── .venv/                    # Virtual environment
├── requirements.txt          # Project dependencies
├── rpg2md.py                 # Main conversion script
├── LICENSE                   # MIT License
├── CHANGELOG.md              # Release history
└── README.md                 # Documentation & usage guide
```

---

## 📦 Installation & Setup

### 1. Prerequisites
- **Python 3.10 or higher** (Python 3.12 recommended).
- Git installed on your system.

> [!NOTE]
> `pip install -r requirements.txt` installs everything needed for all conversion modes, including the OCR engines and the Granite Docling VLM stack (`docling[vlm,rapidocr]`, `transformers>=5.23`, and `mlx-vlm` on Apple Silicon). Be aware that **EasyOCR pulls in PyTorch (~2 GB)** even if you never use OCR. If you only need digital-text PDFs and want a lighter install, you can skip it by installing Docling alone:
> ```bash
> pip install "docling>=2.157.0,<3"
> ```
> Optional extras: **Tesseract OCR** requires the [Tesseract engine](https://github.com/tesseract-ocr/tesseract) installed at the system level (e.g. `brew install tesseract` on macOS or `apt install tesseract-ocr` on Debian/Ubuntu).

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/rpg2md.git
cd rpg2md
```

### 3. Create a Virtual Environment & Install Dependencies

#### On macOS & Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

#### On Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Apple Silicon MLX Acceleration (macOS, included)
`requirements.txt` installs `mlx-vlm` (**0.8.1 or newer**, required for Granite Docling v2) automatically on Apple Silicon Macs. When `--device` is `auto` or `mps` and MLX is importable, both Granite pipelines run on MLX; otherwise they fall back to Hugging Face Transformers (CPU/CUDA). To install it manually into an existing environment:
```bash
pip install "mlx-vlm>=0.8.1" "transformers>=5.23.0,<6"
```

### 5. (Optional) Pre-download Built-in AI Models for Offline Use
```bash
./.venv/bin/python rpg2md.py --download-models
```
*(On Windows: `.\.venv\Scripts\python rpg2md.py --download-models`)*

---

## 🚀 Quick Start

1. Drop your `.pdf` files into the `_input/` folder.
2. Run the script:

```bash
./.venv/bin/python rpg2md.py
```
*(On Windows: `.\.venv\Scripts\python rpg2md.py`)*

> [!TIP]
> Running the script with no arguments automatically launches the **Interactive Setup Wizard**. To run directly with a saved preset or CLI flags, pass arguments (e.g. `./.venv/bin/python rpg2md.py --preset digital_rulebook`).

---

## 🧙 Interactive Setup Wizard

```text
============================================================
             RPG2MD - Interactive Setup Wizard              
============================================================

Select Wizard Mode:
[1] Standard Setup (Essential settings)
[2] Advanced Setup (More granular control)
[3] Load a Saved Preset (from ./presets/)
Choice [DEFAULT=1]: 

Select Pipeline Engine:
[1] Modular Pipeline (Fastest vector text + OCR; best for modern PDFs)
[2] VLM Passover (End-to-end neural vision; best for complex/legacy/scans)
[3] VLM Passover v2 (Granite Docling v2 500M; higher accuracy, MLX on Apple Silicon)
Choice [DEFAULT=1]: 

Image Resolution Scale:
[1] 3.0x Higher Resolution
[2] 2.0x Standard Resolution
[3] 1.0x Lower-Resolution
[4] Custom Scale Factor
[5] Discard all images
Choice [DEFAULT=1]: 
   ↳ (If [4] Custom is chosen): Enter Custom Scale Factor [DEFAULT=3.0]: 

Vision AI for Image Descriptions (Alt-Text):
[1] SmolVLM-256M (Fastest built-in model)
[2] Local LLM via Endpoint (e.g. Qwen2.5-VL)
[3] None: Standard `![Image](link)`
Choice [DEFAULT=1]: 
   ↳ (If [2] Local LLM is chosen):
       Local VLM Endpoint URL (e.g. http://127.0.0.1:8888/v1): 
       Local Model ID (e.g. Qwen2.5-VL-7B-Instruct-GGUF): 
       Max Words per Alt-Text [DEFAULT=5]: 

OCR Engine:  (Shown for Standard Pipeline)
[1] None (Digital text; fastest, most accurate for modern PDFs)
[2] Docling Default (Built-in RapidOCR; good for majority of PDFs)
[3] Apple Vision Framework (Neural Engine; better OCR accuracy)
[4] EasyOCR (Built-in PyTorch; best for legacy PDFs/scans)
[5] Tesseract OCR (Open source OCR engine)
Choice [DEFAULT=1]: 

------------------------------------------------------------
-- Advanced Settings (Only shown if [2] Advanced was chosen)
------------------------------------------------------------

Heading Levels (heading hierarchy):
[1] Auto (levels from PDF bookmarks, else heading numbering, else font sizes)
[2] Always on (Docling's own inference: bookmarks, numbering and font style)
[3] Always off (flat ## headings)
Choice [DEFAULT=1]: 

Image Naming Scheme:
[1] "img_001.png"
[2] "<YourPrefix>_001.png"
[3] "<PreviousHeading>_001.png"
Choice [DEFAULT=1]: 
   ↳ (If [2] Custom is chosen): Enter Custom Prefix [DEFAULT=img]: 

Save snapshot images of tables as assets? (y/N): 

Force full-page OCR across all pages? (y/N):  (Only shown if an OCR engine was selected)

Page Range (e.g. '1-10', '5', or Enter for All) [DEFAULT=all]: 

Table Recognition Mode:  (Standard Pipeline)
[1] Accurate (IBM TableFormer; best for complex tables)
[2] Fast (Grid matching)
[3] None (Treat tables as text)
Choice [DEFAULT=1]: 

Compute Accelerator Device:
[1] Auto (Detect Best Available)
[2] Apple Silicon MPS (Metal Performance Shaders)
[3] CPU
Choice [DEFAULT=1]: 

Worker CPU Threads [Auto Detected=??]: 

Save these settings as a reusable preset? (y/N): 
   ↳ (If 'y'): Enter Preset Name [DEFAULT=my_preset]: 
   ↳ Enter Optional Description: 

------------------------------------------------------------
-- Final Confirmation
-------------------------------------------------------------

Overwrite existing files in _output/? (y/N): 

============================================================
Configuration complete! Starting conversion...
============================================================
  ✔ Finished 'Rulebook.pdf' in 14.2s | Pages: 12 | Images: 8
  📁 Project  : _output/Rulebook/
  📄 Markdown : _output/Rulebook/Rulebook.md
  🖼️  Assets   : _output/Rulebook/_assets/

============================================================
🎉 All done! Successfully converted 1/1 document(s) in 14.2s.
============================================================

Do you wish to run another conversion? (y/N): 
   ↳ (If 'y'): Use the same settings? (Y/n): 
```

---

## 💾 Preset Management System

Save time on repeated conversions by creating named presets:

### 1. Saving a Preset
When you finish configuring your settings in the interactive wizard, answer `y` to:
```text
Save these settings as a reusable preset? (y/N): y
   ↳ Enter Preset Name [DEFAULT=my_preset]: dnd5e_custom
   ↳ Enter Optional Description: High-res conversion for 5E adventure modules
```
Your settings will be saved to `./presets/dnd5e_custom.json`.

### 2. Loading a Preset via Wizard
Choose **`[3] Load a Saved Preset`** at the top of the wizard to pick from your list of saved presets.

### 3. Loading a Preset via CLI (1-Click Run)
Run directly from terminal without prompts:
```bash
./.venv/bin/python rpg2md.py --preset digital_rulebook
./.venv/bin/python rpg2md.py --preset vintage_scans
./.venv/bin/python rpg2md.py --preset vintage_scans_v2
```

### 4. Heading Levels in Presets
The preset key `no_headings` accepts three values:

| Value | Meaning |
| :--- | :--- |
| `"auto"` | Heading levels chosen automatically: PDF bookmarks, else heading numbering, else font sizes (the built-in presets use this). See below. |
| `false` | Always on (same as `--headings`). |
| `true` | Always off, flat `##` (same as `--no-headings`). |

In **auto** mode each PDF is handled in this order, and the console prints which method was used:

1. **PDF bookmarks** (`Bookmarks found: using heading levels`): the outline gives the levels.
2. **Heading numbering** (`Heading numbering found (N of M headings numbered): using heading levels from numbers`): used when the PDF has no bookmarks and at least 5 of the items Docling labeled as headings, and at least 60% of them, start with a section number (`3`, `3.2`, `3.2.1`, or `Chapter 3` / `Appendix A`) at two or more depths. The number's depth sets the level (`3` is `#`, `3.2` is `##`, `3.2.1` is `###`). Numbers must also rise in document order, so a numbered list that Docling mislabeled as headings is not trusted. Only items already labeled as headings are looked at; list items and table rows are never promoted. A heading without a number takes the level that its font size maps to on the numbered headings, or the previous heading's level if there is no match.
3. **Font sizes** (`No usable heading numbering: using font-size heading levels`): Docling's font-style inference, for PDFs with neither bookmarks nor enough numbering.

**Level normalization**: once the levels are decided, by any method (including `--headings`), RPG2MD shifts every heading up by the same amount so the shallowest heading in the document becomes `#`. Relative gaps are kept (levels 3, 5, 6 become 1, 3, 4), so two levels that the PDF kept apart stay apart. Nothing moves when the shallowest heading is already `#`. Explicit flat output (`--no-headings`) is not touched.

If the result is flat (five or more headings, all on one level) auto mode writes flat `##` headings and prints a warning that suggests `--headings` or `--no-headings`.

Older presets that store `true` or `false` keep working unchanged. A `--headings` or `--no-headings` flag on the command line overrides the preset.

---

## 🛠️ Command Line Interface (CLI) Reference

```bash
./.venv/bin/python rpg2md.py [OPTIONS]
```

| Flag | Type / Choices | Default | Description |
| :--- | :--- | :---: | :--- |
| `-i`, `--interactive` | *flag* | `False` | Explicitly launch the interactive wizard. |
| `-v`, `--version` | *flag* | — | Show program version number and exit. |
| `--preset <name>` | *string* | `None` | Load settings from a named preset in `./presets/`. |
| `--download-models` | *flag* | `False` | Download all built-in AI models to local cache and exit. |
| `--file <filename>` | *string* | `None` | Process only a specific PDF in `_input/`. |
| `--pages <range>` | *string* | `None` | Page range to convert (e.g. `--pages 1-10` or `--pages 5`). |
| `--pipeline` | `modular` \| `granite` \| `granite-v2` \| `vlm` | `modular` | `modular` uses fast vector parsing + TableFormer; `granite` (alias `vlm`) uses IBM Granite Docling 258M VLM; `granite-v2` uses IBM Granite Docling v2 500M VLM (MLX on Apple Silicon, Transformers elsewhere). |
| `--overwrite` | *flag* | `False` | Overwrite existing `.md` files and asset folders. |
| `--scale <float>` | *float* | `3.0` | Image extraction resolution scale (1.0× to 4.0×). |
| `--no-images` | *flag* | `False` | Disable image/map extraction entirely (text and tables only). |
| `--naming-scheme` | `sequential` \| `custom` \| `heading` | `sequential` | `heading` dynamically names images after the preceding section header (e.g. `combat_rules_001.png`). |
| `--custom-prefix` | *string* | `img` | Custom prefix if `--naming-scheme custom` is selected. |
| `--vlm` | `smolvlm` \| `local` \| `none` | `smolvlm` | Vision AI model for Markdown alt-text descriptions. |
| `--vlm-url` | *string* | `http://127.0.0.1:8888/v1` | OpenAI-compatible API URL for local vision inference. |
| `--vlm-model` | *string* | `Qwen2.5-VL-7B-Instruct-GGUF` | Model name for local vision inference. |
| `--vlm-words` | *integer* | `5` | Maximum word count for generated image alt-text. |
| `--ocr` | `none` \| `docling` \| `apple` \| `easyocr` \| `tesseract` | `none` | OCR backend engine (for Modular pipeline). |
| `--ocr-scale` | *float* | `3.0` | Raster upscaling factor before OCR processing. |
| `--force-ocr` | *flag* | `False` | Force full-page raster OCR across every page. |
| `--table-mode` | `accurate` \| `fast` \| `none` | `accurate` | `accurate` uses IBM TableFormer for multi-column wrapped stat blocks. |
| `--table-images` | *flag* | `False` | Save cropped visual snapshot PNGs of tables. |
| `--headings` | *flag* | `False` | Force Docling's heading hierarchy inference on, with headings written at Docling's true level (`#` × level, so a level-1 heading is `#`). Overrides the automatic heading-level detection. |
| `--no-headings` | *flag* | `False` | Force heading hierarchy inference off (flat `##` headings). Overrides the automatic heading-level detection. When neither flag is given, heading levels are **automatic**: PDF bookmarks first, then heading numbering (`3`, `3.2`, `3.2.1`), then font sizes, with a warning if the result is still flat. Each document prints a one-line note saying which method was used, e.g. `Bookmarks found: using heading levels`. See [Heading Levels in Presets](#4-heading-levels-in-presets). |
| `--device` | `auto` \| `mps` \| `cpu` \| `cuda` | `auto` | Compute device (`mps` for Apple Silicon GPU, `cuda` for NVIDIA GPU, `cpu` for generic CPU). The Granite pipelines use MLX when this is `auto` or `mps` and `mlx-vlm` is installed. |
| `--threads` | *integer* | *Auto* | CPU worker threads (auto-detects hardware topology). |

---

## 🧪 Running Automated Unit Tests

```bash
./.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 📖 Common Conversion Recipes

### 1. Modern Digital Books (Fastest Execution)
```bash
./.venv/bin/python rpg2md.py --preset digital_rulebook
```

### 2. End-to-End Neural Vision on Weathered Scans (Granite Docling VLM)
```bash
./.venv/bin/python rpg2md.py --preset vintage_scans
```

### 3. Higher-Accuracy Neural Vision (Granite Docling v2 500M)
```bash
./.venv/bin/python rpg2md.py --preset vintage_scans_v2
# or without a preset:
./.venv/bin/python rpg2md.py --pipeline granite-v2 --naming-scheme heading --vlm none
```

### 4. Heading-Based Image Naming
Names all artwork after the section it appears under (e.g. `combat_rules_001.png`, `ancient_red_dragon_001.png`):
```bash
./.venv/bin/python rpg2md.py --naming-scheme heading
```

### 5. Convert a Specific Chapter or Page Range (e.g. Pages 10 to 25)
```bash
./.venv/bin/python rpg2md.py --file "Rulebook.pdf" --pages 10-25
```

### 6. Apple Silicon Neural OCR (macOS)
```bash
./.venv/bin/python rpg2md.py --ocr apple --scale 3.0
```

### 7. Local Vision AI for Fantasy Image Alt-Text (Qwen2.5-VL)
```bash
./.venv/bin/python rpg2md.py --vlm local --vlm-model "Qwen2.5-VL-7B-Instruct-GGUF" --vlm-words 5
```

---

## 🧠 OCR & Vision Models: Architecture & Cache Guide

| Engine / Model | Type | Cache Location | How It Is Managed |
| :--- | :--- | :--- | :--- |
| **IBM Granite Docling (258M)** | End-to-End Vision Model (~0.5 GB) | `~/.cache/huggingface/hub/models--ibm-granite--granite-docling-258M/` | Verified & downloaded on first run via `huggingface_hub`. |
| **IBM Granite Docling (258M MLX)** | Apple Silicon build of the 258M model (~0.6 GB) | `~/.cache/huggingface/hub/models--ibm-granite--granite-docling-258M-mlx/` | Downloaded instead of the 258M weights when MLX is available. |
| **IBM Granite Docling v2 (500M)** | End-to-End Vision Model, DocLang output (~1.2 GB) | `~/.cache/huggingface/hub/models--ibm-granite--granite-docling-v2-500m/` | Verified & downloaded on first `granite-v2` run via `huggingface_hub`; the same weights serve MLX and Transformers. |
| **SmolVLM-256M** | Compact Vision Model | `~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM-256M-Instruct/` | Verified & downloaded on first run for image alt-text. |
| **Docling Layout Heron** | CNN Layout Detector | `~/.cache/huggingface/hub/models--docling-project--docling-layout-heron/` | Auto-cached by Docling for multi-column parsing. |
| **EasyOCR** | PyTorch (CRAFT + ResNet) | `~/.EasyOCR/model/` | PyTorch neural network weights for legacy scans. |
| **Tesseract OCR** | Open Source OCR Engine | System binaries (`tesseract`) | Standard OCR engine for non-scanned layout text. |
| **Apple Vision (`ocrmac`)** | macOS Native Framework | **0 MB** (Built into macOS) | Native Apple Silicon Neural Engine execution. |
| **DeepSeek-OCR-2 / Qwen2.5-VL** | Frontier VLM (GGUF) | User-managed endpoint | Served locally via **LM Studio / Unsloth / `llama-server`** at `http://127.0.0.1:8888/v1`. |

### Granite Docling v2 (500M) & Apple Silicon MLX Notes

- **What it is:** the second-generation Granite Docling VLM from IBM (released Nov 30, 2026). It converts each page into **DocLang**, a markup that keeps every element's type, bounding box and reading order, which Docling then exports to Markdown. It is more accurate than the 258M model, especially on dense pages, small print, tables, and non-English text. See the [announcement](https://huggingface.co/blog/ibm-granite/granite-docling-v2-compact-vision-language-models) and the [model card](https://huggingface.co/ibm-granite/granite-docling-v2-500m).
- **Requirements:** Docling **2.155.0 or newer** (this repo pins 2.157+), `transformers>=5.23.0`, and on Apple Silicon `mlx-vlm>=0.8.1`. All three are in `requirements.txt`.
- **Engine selection:** with `--device auto` or `mps`, `mlx` and `mlx-vlm` importable, RPG2MD runs the model on **MLX**; otherwise it falls back to **Transformers** (including `--device cpu`).
- **Model sizes:** Granite Docling 258M ≈ 0.5 GB, 258M MLX ≈ 0.6 GB, Granite Docling v2 500M ≈ 1.2 GB. (The larger v2 2B model is not exposed by RPG2MD.)
- **Reference timing (M2 Max, 64 GB, 2 scan-style pages, model load included):** about 13 s with 258M on MLX and about 16-18 s with v2 500M on MLX. Your results will vary with page density and scale.
- **Output:** the Markdown, heading-based image naming and `_assets/` handling work the same as with the other pipelines.

---

## ❓ FAQ

### Docling is powerful on its own. What does RPG2MD add?

Docling does the heavy lifting: layout analysis, multi-column reading order, OCR, table and stat-block parsing, and the Granite Docling VLM pipeline are all Docling features. RPG2MD switches them on, tunes them for tabletop books, and wraps them in a workflow:

- **Self-contained book folders**: each PDF becomes `_output/<DocName>/` with its own `_assets/` folder and `.md`, ready for Obsidian, Zed, or a static site. Docling on its own writes output wherever it is pointed.
- **Meaningful image names**: extracted images are named after the heading they appear under (e.g. `ancient_red_dragon_001.png`) instead of generic names.
- **Wizard and presets**: an interactive wizard plus saved presets (Digital Rulebook, Vintage Scans) replace dozens of Docling flags.
- **Model preflight**: required models are checked and downloaded up front with visible status, so runs don't stall silently.
- **Concise alt-text**: short image descriptions from SmolVLM or a local vision model endpoint.
- **Batch loop**: convert several PDFs or folders in a row without restarting.

In short, RPG2MD is a convenience layer built for RPG books rather than a different converter. Docling's own CLI can produce similar Markdown, but with more configuration and less organized output.

---

## ⚠️ Known Issues & Limitations

RPG2MD leans on Docling's layout and heading analysis, so the Markdown is only as good as what the PDF gives it. Please check the output before you rely on it. A few things you may run into:

- **Heading levels without bookmarks or numbers**: if a PDF has no bookmarks and its headings aren't numbered, the levels are guessed from font size. That guess is often right for the top levels, but deeper levels (H3 to H6) can end up lumped together on one level.
- **Glued-together words**: when a word is split across a line break, RPG2MD can't always tell a real hyphen from a line-break hyphen, and some PDFs have no space at all where one should be. You may see things like `psionicsusing` or `youmold`.
- **Complex tables**: tables with several header rows, merged cells or unusual layouts can come out broken.
- **False headings**: bold run-in labels and stat-block text (for example `Casting Time…`, `TRAITS`, `ACTIONS`) can be picked up as headings.
- **It depends on the PDF**: results vary with how the PDF was made (digital export, scanned, OCR'd, which tool produced it).

If the heading levels look wrong, try `--headings` to force Docling's full heading inference or `--no-headings` to keep flat `##` headings. After levels are chosen, RPG2MD shifts them up so the shallowest heading in the document is `#`, but it keeps the gaps between levels. So if the shallowest heading is already `#` and a later heading sits on level 4, that heading stays `####`.

---

## 🤖 Using rpg2md with an AI Assistant

AI coding assistants can run rpg2md for you. Point the assistant at [AGENTS.md](AGENTS.md), which tells it how to use the virtual environment, avoid the interactive wizard, and check the result. Two sample requests you can paste:

> Convert the PDFs in `_input` to Markdown with the `digital_rulebook` preset. Don't use the wizard, and don't download any models without asking me.

```bash
./.venv/bin/python rpg2md.py --preset digital_rulebook
```

> Convert pages 10 to 25 of `_input/Rulebook.pdf`, name images after their headings, and keep flat `##` headings.

```bash
./.venv/bin/python rpg2md.py --file "Rulebook.pdf" --pages 10-25 --naming-scheme heading --no-headings
```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/oldmanumby/rpg2md/issues).

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
