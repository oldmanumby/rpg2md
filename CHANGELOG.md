# Changelog

All notable changes to the RPG2MD project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.1.0] - 2026-12-29

### Added
- **Wizard Pipeline question.** Advanced Setup can pick Auto (detect each PDF), Digital (Docling Layout & Tables), Granite Docling v2 (500M), or Granite Docling v2 (2B), Rough scan. The choice matches `--pipeline`, appears on the Ready to Convert summary, and is saved in presets. Older presets without the field load as Auto. Choosing anything other than Auto skips the Scanned PDF scan-setting question.
- **Conversion progress bar.** Long conversions show page progress in the terminal (`42/234 pages`) instead of a silent spinner. Redirected or non-TTY output prints plain progress lines and does not emit carriage-return or ANSI updates.
- **Bold and italic on digital PDFs.** After conversion, RPG2MD reads character-level font names from the PDF and writes `**bold**`, `*italic*` and `***bold italic***` in paragraphs, list items and table cells. This runs on Docling Layout & Tables and on Granite Docling v2 whenever the PDF still has a visible digital text layer. Headings and code stay unwrapped. Unmatched text is left plain. Pure scans with no digital font layer skip the pass.

### Fixed
- **Leaked running page numbers.** Docling sometimes labels a footer (or header) page number as body text, so it survives into the Markdown, often as a bold `**12**` line after font-style recovery. RPG2MD now drops short lines that are only a number, or `Page N` style, when they sit at the top or bottom of the page and increase with the PDF page number. A constant offset between printed and PDF numbers is allowed, and skipped pages are fine. Body numbers in stat blocks, tables, lists and headings stay. The same cleanup runs on `modular`, `granite-v2` and `granite-v2-2b`.
- **Heading levels when bookmarks are flat or missing.** When every bookmark sits at the same outline depth, or the PDF has no bookmarks, RPG2MD no longer treats each bookmark as H1 and pushes unmatched headings to H5/H6. Levels are ranked from font size and weight, bookmarks still mark section headings, unmatched headings follow nearby bookmarked sizes, and the result is compacted into H1-H4 without unused gaps. Nested bookmark outlines keep their existing depths. The same rebuild runs on digital PDFs converted with `granite-v2` or `granite-v2-2b`, matching Granite headings to PDF lines by provenance and text.
- **Forced `--pipeline` type label.** The Processing line now prints the detected PDF type (Digital or Scanned). When `--pipeline` is forced, a second line names the pipeline and model in use, so a digital book run through Granite is no longer labeled Scanned.
- **Page progress on Granite Docling v2.** `granite-v2` and `granite-v2-2b` now drive the same page progress bar as the modular pipeline, including the VLM pipeline's per-page completion events.
- **No Images** (`--no-images` / Keep images? No) no longer leaves `<!-- image -->` placeholders in the Markdown. Omitted pictures are dropped entirely, and surrounding headings, paragraphs, lists, tables and code keep normal spacing. Verified on both the digital (`modular`) and scanned (`granite-v2`) conversion paths, which share the same Markdown export.

## [2.0.0] - 2026-12-14

A big simplification for end users: RPG2MD now works out which model each PDF needs, asks far fewer questions, and names every image the same way.

### Added
- **Automatic PDF type detection.** Each PDF is checked before conversion (up to 30 pages, spread through the book, with pypdfium2). A PDF counts as **Scanned** when most pages are page-sized images with no visible text: image-only pages, or an invisible OCR text layer (text render mode 3 or 7) over the page image. Everything else is **Digital**. Digital PDFs use Docling Layout & Tables (`modular`); scanned PDFs use Granite Docling v2 500M (`granite-v2`). Unreadable PDFs are treated as digital.
- **Granite Docling v2 2B ("Rough scan")**, Docling preset `granite_docling_v2_2b`. When a scan is detected the wizard asks: Standard (faster) or Rough scan (slower, more accurate). `--pipeline granite-v2-2b` selects it from the command line.
- **First-run model screen** listing the required models (Docling Layout & Tables, Granite Docling v2 500M, SmolVLM 256M) and the optional 2B model, with download now / download required + optional / download when needed / quit. Shown once (tracked with a `.first_run_done` marker file); afterward only a one-line note appears when a required model is missing. `--download-models` reopens the screen with each model marked Installed / Not downloaded. If no answer can be typed (no stdin), it acts as "download when needed".
- **Hardware line** at startup (Apple Silicon with MLX, Apple Silicon GPU without MLX, CUDA GPU, or CPU only), and a warning before Rough scan on CPU-only computers.
- **Automatic store watermark removal.** Before conversion, RPG2MD reads the text in the top and bottom 8% of every page with pypdfium2. A line that repeats exactly on at least half the pages (and at least 3 pages), ignoring lines that are only a page number and rotated side tabs, counts as a watermark. Markdown lines whose text is exactly that watermark are removed (including a table row whose only filled cell is the watermark), and the blank lines left behind are collapsed. Watermarks baked into saved images (for example a crop of the page number with the watermark beside it) are cleaned too: a temporary copy of the PDF is written with the matching top-level watermark text objects removed from the edge strips, and only the watermark area of each affected image is repainted from that copy. Docling still converts the original PDF, so layout and text are unchanged, and the original PDF is never modified. One console line reports it, e.g. `🧹 Removed watermark: Brian Umberger (Order #…) from 195 pages`, with the order number hidden. There is no setting; scanned PDFs without a text layer simply find nothing, and any error in these steps never stops a conversion.
- **Captions on scanned PDFs**: built-in SmolVLM captions now also run on the Granite Docling v2 pipelines (Docling's picture-description step).
- **Own AI server checks**: the wizard asks for the server address only (examples for Ollama `http://localhost:11434/v1` and oMLX `http://localhost:8000/v1`), checks that the server responds, reads its model list (`GET /v1/models`) and uses the only model or shows a numbered list. From the command line `--vlm-model` is optional when the server has one model.
- **Summary screen** before each conversion: every file with its detected type (Digital / Scanned / Rough scan) and output folder, captions on/off, and whether images are kept. Press Enter to start.
- **Heading-level cascade on Granite Docling v2 output**: PDF bookmarks (and, with `--headings`, heading numbering) now set heading levels on scanned PDFs too, through Docling's heading-hierarchy model after conversion. Without bookmarks, RPG2MD's heading-numbering rule runs, and if numbering isn't usable the levels Granite Docling read from the page are kept.
- Unit tests for PDF type detection (with small generated PDFs), the model screen wording and choices, model cache checks, image numbering, caption cleanup, server model selection, presets and the new command line options.

### Changed
- **Image names**: every image starts with one running number for the whole book, then the heading above it: `001_img.png` (before the first heading), `002_combat_rules.png`, `003_ancient_red_dragon.png`. Numbers widen to 4+ digits when a book has over 999 images so sorting holds.
- **Captions go into the alt-text** (`![A red dragon](_assets/004_ancient_red_dragon.png)`) instead of a separate paragraph after the image; leading filler such as "This is a map of" and model tokens are removed and captions are kept to `--vlm-words` (5) words. The picture class line Docling added on scanned PDFs ("Other") is no longer written.
- **Wizard**: the caption question is now "Write a caption for each image?" (Yes, built-in (SmolVLM-256M) [default] / Use my own AI server (OpenAI-compatible) / No). "Keep images?" moved to Advanced. Advanced now holds only "Keep images?" and heading levels. "Use a saved preset?" is asked only when you have saved presets, and lists them with their descriptions. The overwrite question is asked only when a book's output folder already exists. "Save these settings as a preset?" is asked once, on the summary screen.
- Images are always saved at 3.0x; tables always use TableFormer Accurate; device and thread count are picked automatically. `--scale`, `--table-mode`, `--device` and `--threads` still override them.
- `--pipeline` now accepts `auto` (default), `modular`, `granite-v2` and `granite-v2-2b`.
- `--vlm-url` and `--vlm-model` no longer have defaults (the old `http://127.0.0.1:8888/v1` and `Qwen2.5-VL-7B-Instruct-GGUF` were out of date). `--vlm local` without `--vlm-url` stops with an error that shows example addresses.
- **Presets** store only the settings RPG2MD 2.0 uses (captions, AI server address and model, caption words, keep images, heading levels, scan setting). Older presets still load; unknown keys (pipeline, ocr, scale, naming_scheme, ...) are ignored with a one-line note. Your own presets in `presets/` are now git-ignored.
- Model downloads fetch only weights, configs and tokenizers. Docling's own downloads for SmolVLM and Granite Docling v2 go through the same filter, so the standard SmolVLM repo's ~3 GB of unused ONNX files are no longer downloaded on non-MLX computers. Model cache checks now look for the weight files themselves rather than any snapshot folder.
- `requirements.txt`: `mlx` and `mlx-vlm` install only on macOS arm64 (platform markers); `easyocr` and `ocrmac` were removed.
- README rewritten for end users (install on Mac and other computers, first run, the wizard, detection, captions, image names, presets, command line reference, troubleshooting). AGENTS.md updated.

### Removed
- Granite Docling 258M (`--pipeline granite` / `vlm`) and its downloads.
- The OCR engine menu and `--ocr`, `--ocr-scale` and `--force-ocr` (EasyOCR, Apple Vision, RapidOCR and Tesseract options). Scanned PDFs use Granite Docling v2 instead.
- The pipeline, image scale, image naming, device, threads, table mode, table snapshot and page range questions from the wizard (`--table-images` and `--pages` remain on the command line).
- `--naming-scheme` and `--custom-prefix`, and the `naming_scheme` / `custom_prefix` preset fields.
- The built-in presets `default`, `digital_rulebook`, `vintage_scans` and `vintage_scans_v2`.

## [1.4.0] - 2026-12-08

### Added
- Added `AGENTS.md` with instructions for AI coding assistants (use `.venv`, skip the interactive wizard, use presets or flags, don't download large models without asking, check the output), and a README section **Using rpg2md with an AI assistant** with sample requests. The README feature list now also highlights automatic heading levels, true heading depth, level normalization, and HTML entity / soft-hyphen cleanup.
- Added **Granite Docling v2 500M** as a new, additive pipeline choice (`--pipeline granite-v2`, wizard option `[3] VLM Passover v2`), built on Docling's `granite_docling_v2_500m` preset (DocLang output). Runs on **MLX** on Apple Silicon (`--device auto`/`mps` with `mlx-vlm` installed) and falls back to Transformers otherwise. The existing Granite Docling 258M (`granite` / `vlm`) option is unchanged.
- Added the `vintage_scans_v2` preset (`presets/vintage_scans_v2.json`) next to `vintage_scans`.
- Added model preflight and `--download-models` support for `ibm-granite/granite-docling-v2-500m` (~1.2 GB), plus the `ibm-granite/granite-docling-258M-mlx` weights (~0.6 GB) used by the 258M pipeline when MLX is available.
- Added README sections for Granite Docling v2 and Apple Silicon MLX notes (requirements, engine selection, model sizes, reference timing) and a new **FAQ** section ("Docling is powerful on its own. What does RPG2MD add?").
- Added unit tests for pipeline labels, the `vintage_scans_v2` preset, v2 model preflight, MLX/Transformers engine selection, and the OCR mode mapping.

### Changed
- Upgraded the Docling stack to `docling[vlm,rapidocr]>=2.157.0` (the `rapidocr` extra adds `onnxruntime`, which Docling's default RapidOCR engine now needs; docling-core 2.110, docling-ibm-models 4.0.5, docling-parse 7.29) with `mlx-vlm>=0.8.1` and `transformers>=5.23.0,<6` in `requirements.txt`; `mlx-vlm` is no longer an optional, commented-out line. Docling's reading-order, heading-hierarchy and Markdown serializer updates can shift heading depth (`##` vs `#####`) and whitespace in output compared with 1.3.x; image naming by preceding heading still works.
- Docling's heading-hierarchy inference (added upstream in Docling 2.106, off by default there) is now off by default in RPG2MD as well, restoring the flat `##` headings of 1.3.x. RPG2MD had always switched it on, but it only started changing output once Docling 2.144 let its font-style signal run without `generate_parsed_pages`; on the 4-page Shadowrun sample that pushed headings such as `## Forging a legend` down to `#####`. Pass `--headings` (or choose Always on in the wizard's Advanced heading-levels question) to force the inference on.
- With `--headings`, Markdown headings are now written at Docling's true level (`#` × `SectionHeaderItem.level`, clamped to 1..6) through a custom docling-core Markdown text serializer (`TrueLevelMarkdownTextSerializer`, overriding `_format_heading`). Docling's own serializer writes `min(level + 1, 6)` hashes, which put every heading one level too deep and collapsed levels 5 and 6 into `######`. A document title stays `#`. The default (`--headings` off) still uses Docling's standard export and keeps flat `##` headings. Also removed the misleading `(default: True)` from the `--headings` / `--no-headings` help text.
- Heading levels are now **automatic by default**: when the input PDF has a bookmark outline (checked cheaply with pypdfium2), Docling's heading-hierarchy inference is turned on and headings are written at Docling's true level; PDFs without bookmarks keep flat `##` headings. `--headings` forces it on and `--no-headings` forces it off, overriding the auto-detection. Each document prints a one-line note saying which mode was used and why (e.g. `Bookmarks found: using heading levels`). The Docling pipeline is built once with the heading-hierarchy stage enabled and the stage is skipped per document, so mixed batches don't reload models.
- Presets: the existing `no_headings` key now also accepts `"auto"` (bookmark auto-detection). Old presets with `true` (off) or `false` (on) still work. The four built-in presets now use `"no_headings": "auto"`. The wizard's Advanced heading question is now a three-way choice: Auto / Always on / Always off.
- Auto heading levels now use a three-step cascade instead of bookmarks only. For PDFs without bookmarks, RPG2MD first looks at **heading numbering**: when at least 5 of the items Docling labeled as section headers, and at least 60% of them, start with a section number (`3`, `3.2`, `3.2.1`, or `Chapter 3` / `Appendix A`) at two or more depths, the number's depth sets the heading level. Only existing section headers are examined (numbered list items and table rows are never promoted), and a number only counts if it fits the increasing order of the other numbers in the document (longest increasing run), which filters out numbered lists that Docling mislabeled as headings. Unnumbered headings in a numbered document take the level their font size maps to on the numbered headings, or the previous heading's level when there is no match. Otherwise **font-size inference** (Docling's style signal) is used. Each document prints which method was used (`Bookmarks found: ...`, `Heading numbering found (N of M headings numbered): ...`, or `No usable heading numbering: using font-size heading levels`).
- If the auto result is flat (five or more headings, all on one level), flat `##` headings are written and a console warning suggests `--headings` or `--no-headings`. `--headings` and `--no-headings` still override the whole cascade. The wizard's Auto option text and the README were updated to match.
- Heading level normalization: after heading levels are decided (bookmarks, heading numbering, font sizes, or `--headings`), all section headings are shifted up by the same amount so the shallowest heading in the document is `#`. Relative gaps are kept instead of closed. When a shift happens, the console notes it (`Heading levels shifted up by N so the top heading is #`). Explicit flat output (`--no-headings`) is not changed, and a flat auto result that falls back to flat `##` is not shifted either. On the test PDFs (Psion, the round-trip sample, its numbered variant and the Shadowrun sample) the shallowest heading was already `#`, so their output is unchanged.
- README: added a **Known Issues & Limitations** section covering font-guessed heading levels collapsing at depth, glued-together words at line breaks, complex tables, false headings from run-in labels and stat-block text, and dependence on how the PDF was made, with a recommendation to check the output and use `--headings` / `--no-headings`.
- Markdown text cleanup: HTML entities that Docling's Markdown serializer escapes into text are decoded (`D&amp;D` → `D&D`, `(&lt;30%` → `(<30%`), except inside fenced code blocks and inline code, and except pipe entities (`&#124;`) inside table rows. Soft hyphens (U+00AD) left at line breaks are removed along with a stray space after them (`breakwa<U+00AD> ters` → `breakwaters`). Known limitation: a real hyphen at a line break in a hyphenated compound (Psion PDF: `psionics-` / `using`) is still dropped by Docling's line joining (`psionicsusing`), because ordinary hyphenation breaks in other PDFs (Shadowrun sample: `be-` / `cause`) use the same hyphen character, so keeping it would add stray hyphens there.
- MLX detection now requires both `mlx` and `mlx-vlm` to be importable (previously only `mlx.core`).
- Replaced the deprecated Docling `force_full_page_ocr` option with `mode=OcrMode.FULL_PAGE` (otherwise `OcrMode.DEFAULT`) for all OCR engines.

## [1.3.5] - 2026-08-27

### Added
- Added interactive post-job continuation loop: upon completing a batch conversion, users are prompted whether to run another conversion and whether to keep or adjust settings.

### Fixed
- Fixed false image matching in asset post-processing by comparing exact basenames instead of substrings, preventing links like `img_1.png` from incorrectly matching assets like `raw_img_10.png`; unmatched links now retain their original reference.
- Fixed existing Markdown alt-text being clobbered during post-processing: captions already embedded by Docling/SmolVLM are preserved in non-local VLM modes, with the generic `RPG Illustration` fallback applied only when a caption is empty.
- Added regression unit tests covering exact-basename matching and alt-text preservation.

## [1.3.4] - 2026-08-19

### Fixed
- Fixed CLI `--preset` argument loading by removing the `hasattr` restriction in `load_preset_file()`, ensuring preset values correctly populate the argument parser defaults.
- Fixed SmolVLM pre-downloading in `ensure_models_ready()` by restricting it to the Modular pipeline (where Docling supports it), avoiding unnecessary downloads during Granite VLM runs.
- Fixed stale asset retention on `--overwrite` by purging existing image assets in `_output/<DocName>/_assets/` before extracting new images.
- Added automated unit tests for CLI preset preloading and namespace population.

## [1.3.3] - 2026-08-19

### Added
- Added automated unit test suite in `tests/test_rpg2md.py` covering slugification, page range validation, preset persistence, and asset post-processing.
- Added explicit input validation helpers (`prompt_int`, `prompt_float`) with retry loops in the interactive wizard.
- Added HTML entity unescaping (`html.unescape`) and spaced-out title collapse (`B A L D U R ' S  G A T E` -> `baldurs_gate`) in heading slugification.
- Added Tesseract OCR support to the interactive wizard OCR selection menu.
- Added support for `.jpeg` and `.webp` asset extraction alongside `.png` and `.jpg` with $O(1)$ dictionary lookup.
- Added `--version` / `-v` CLI flag.

### Fixed
- Fixed dead `--ocr local` option by removing it from the OCR engine selection (local LLM endpoints are properly utilized via `--vlm local` for Vision Alt-Text).
- Fixed cross-platform device handling in Granite VLM pipeline by removing hardcoded `mps` fallback, allowing native auto-detection across Linux (`cuda`/`cpu`), Windows (`cuda`/`cpu`), and macOS (`mps`).
- Fixed silent exception swallowing in `query_local_vlm()` by adding diagnostic warnings to `stderr` when local endpoints are unreachable.
- Fixed project directory anchoring by resolving `BASE_DIR = Path(__file__).resolve().parent` so the script can be executed from any working directory.
- Fixed silent full-book conversion on malformed `--pages` arguments by enforcing strict syntax parsing and error exit.
- Fixed Hugging Face cache checking in `is_hf_model_cached()` to verify snapshot integrity rather than checking folder existence alone.
- Fixed TTY awareness in `LiveActivityStatus` so background/piped logs do not spam carriage returns.

## [1.3.2] - 2026-08-19

### Added
- Added pre-conversion PDF page count detection using `pypdfium2` (`▶ Processing: <document>.pdf (XX pages)`).

### Fixed
- Fixed PyTorch Dynamo and Hugging Face warning pollution (`Graph break: from user code at...` and `generation_config`) by enforcing early environment suppression (`TORCHDYNAMO_DISABLE=1`, `TORCH_CPP_LOG_LEVEL=ERROR`), preserving a clean single-line live activity timer.

## [1.3.1] - 2026-08-19

### Added
- Standardized output structure into self-contained project folders: each PDF converts to `_output/<DocName>/<DocName>.md` with assets in `_output/<DocName>/_assets/`.
- Updated Markdown image links to use portable relative paths (`![Alt Text](_assets/img_001.png)`).

### Fixed
- Fixed duplicate preset list output when selecting `[3] Load a Saved Preset` in the interactive wizard.

## [1.3.0] - 2026-08-18

### Added
- Added **Automated Model Preflight Verification**: Automatically checks `~/.cache/huggingface/hub/` and `~/.EasyOCR/model/` for required model weights before conversion begins.
- Added visual download progress reporting for first-run downloads of IBM Granite Docling 258M, SmolVLM-256M, and EasyOCR.
- Added **`--download-models` CLI flag** allowing users to pre-download all built-in AI models up front for offline use.
- Documented cache architecture and directory paths in `README.md`.

## [1.2.0] - 2026-08-18

### Added
- Added **Preset Management System** allowing users to save wizard settings as custom-named `.json` files in `./presets/`.
- Added **Preset Loader in Wizard**: Option `[3] Load a Saved Preset (from ./presets/)` at the top of the interactive setup wizard.
- Added **CLI `--preset <name>` Flag** for instant 1-click batch conversion without going through the wizard.
- Added starter presets: `presets/digital_rulebook.json` and `presets/vintage_scans.json`.

## [1.1.0] - 2026-08-18

### Added
- Integrated **IBM Granite Docling (258M VLM)** end-to-end neural vision pipeline (`--pipeline granite` / `VLM Passover`) utilizing DocTags and OTSL structured representations for complex and legacy scans.
- Added **Wizard-First Execution**: Running `rpg2md.py` with no command-line arguments now automatically launches the Interactive Setup Wizard.
- Added active **Live Heartbeat Activity Spinner** with real-time elapsed timer (`[MM:SS elapsed]`) and sub-progress indicators for image captioning.
- Added dynamic CPU core topology auto-detection (`Worker CPU Threads [Auto Detected={count}]`).

### Fixed
- Fixed Hugging Face `transformers` `generation_config` conflict deprecation warning during SmolVLM alt-text inference.
- Improved heading slugification for complex non-chapter headings and appendices.

## [1.0.0] - 2026-08-17

### Added
- Initial release of `rpg2md.py` conversion utility for converting tabletop RPG PDFs into GitHub-flavored Markdown.
- Integration with Docling v2 conversion pipeline featuring multi-column layout preservation and reading order detection.
- High-resolution image and battlemap extraction pipeline with configurable scaling factors (default 3.0x retina).
- Dynamic image naming schemes: sequential (`img_001.png`), custom prefix (`<prefix>_001.png`), and section-heading slugification (`<previous_heading>_001.png`).
- Vision-Language Model (VLM) integration supporting built-in SmolVLM-256M and local OpenAI-compatible endpoints (Qwen2.5-VL, DeepSeek-OCR) for concise 5-word Markdown alt-text generation.
- Multi-engine OCR support supporting Direct Vector Extraction (0% error rate for digital PDFs), Apple Vision Framework (Neural Engine), RapidOCR, and EasyOCR.
- IBM TableFormer table and stat block parsing with optional visual snapshot image exports.
- Numbered interactive setup wizard (`-i`) featuring Standard and Advanced configuration modes.
- Page range selector supporting custom page intervals (`--pages`).
- Project configuration including `.gitignore`, `requirements.txt`, `LICENSE` (MIT), and `README.md` documentation.
