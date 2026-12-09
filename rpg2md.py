#!/usr/bin/env python3
"""
rpg2md.py - RPG PDF to GitHub-Flavored Markdown Converter
Powered by Docling v2, IBM Granite Docling VLM (258M and v2 500M), Apple Vision, and Local VLMs.

Converts tabletop RPG PDFs in `_input/` to clean Markdown in `_output/<DocName>/`,
extracting high-res images into `_output/<DocName>/_assets/` with AI alt-text.
"""

import os
import sys

# Silence noisy PyTorch Dynamo and low-level C++ tracing warnings before importing libraries
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import base64
import html
import html.entities
import itertools
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__version__ = "1.4.0"

# Base directory anchoring (resolves reliably regardless of current working directory)
BASE_DIR = Path(__file__).resolve().parent

# Target logging & warning suppression on third-party libraries
warnings.filterwarnings("ignore", module="transformers")
warnings.filterwarnings("ignore", module="torch")
warnings.filterwarnings("ignore", module="docling")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("docling").setLevel(logging.ERROR)
logging.getLogger("urllib3").setLevel(logging.ERROR)

# Docling Imports
from docling.datamodel import vlm_model_specs
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorOptions,
    EasyOcrOptions,
    HeadingHierarchyOptions,
    OcrMacOptions,
    OcrMode,
    PdfPipelineOptions,
    RapidOcrOptions,
    TableFormerMode,
    TableStructureOptions,
    TesseractOcrOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions, TransformersVlmEngineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import ImageRefMode
from docling_core.types.doc.document import DoclingDocument, SectionHeaderItem, TitleItem
from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer,
    MarkdownParams,
    MarkdownTextSerializer,
)


# ---------------------------------------------------------------------------
# Hardware & Environment Detection
# ---------------------------------------------------------------------------

def get_optimal_threads() -> int:
    """Detect available CPU cores and calculate optimal worker threads."""
    cores = os.cpu_count() or 4
    return max(1, cores - 2) if cores > 4 else cores


# Pipelines that run an end-to-end Granite Docling VLM ("vlm" is an alias of "granite")
VLM_PIPELINES = ("vlm", "granite", "granite-v2")
GRANITE_V2_REPO = "ibm-granite/granite-docling-v2-500m"


def get_pipeline_label(pipeline: str) -> str:
    """Human-readable label for the selected pipeline engine."""
    if pipeline == "granite-v2":
        return "IBM Granite Docling v2 VLM (500M)"
    if pipeline in ("vlm", "granite"):
        return "IBM Granite Docling VLM (258M)"
    return "Modular Pipeline"


def is_mlx_available() -> bool:
    """True when MLX and mlx-vlm (>=0.8.1 for Granite Docling v2) can be imported (Apple Silicon only)."""
    if sys.platform != "darwin":
        return False
    try:
        import mlx.core  # noqa: F401
        import mlx_vlm  # noqa: F401
        return True
    except ImportError:
        return False


def get_pdf_page_count(pdf_path: Path) -> int:
    """Quickly read total page count of a PDF file using pypdfium2."""
    try:
        import pypdfium2
        doc = pypdfium2.PdfDocument(str(pdf_path))
        count = len(doc)
        doc.close()
        return count
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Model Cache Verification & Preflight Downloader
# ---------------------------------------------------------------------------

def is_hf_model_cached(repo_id: str) -> bool:
    """Check if Hugging Face repo has a valid downloaded snapshot in ~/.cache/huggingface/hub/."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    folder_name = f"models--{repo_id.replace('/', '--')}"
    target_dir = hub_dir / folder_name
    snapshots_dir = target_dir / "snapshots"
    if snapshots_dir.exists() and any(snapshots_dir.iterdir()):
        return True
    return False


def prefetch_hf_model(repo_id: str, display_name: str, est_size_mb: int) -> bool:
    """Download Hugging Face model with visual status if not already cached in ~/.cache/huggingface/hub/."""
    if is_hf_model_cached(repo_id):
        print(f"  ✔ Model '{display_name}' verified in cache.")
        return True

    print(f"\n⬇ Downloading {display_name} weights (~{est_size_mb} MB) from Hugging Face Hub...")
    print(f"  Cache Path: ~/.cache/huggingface/hub/models--{repo_id.replace('/', '--')}/")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=repo_id)
        print(f"  ✔ {display_name} downloaded successfully!")
        return True
    except Exception as e:
        print(f"  ⚠️ Hugging Face prefetch notice: {e}. Proceeding with dynamic loader.", file=sys.stderr)
        return False


def is_easyocr_cached() -> bool:
    """Check if EasyOCR PyTorch weights exist in ~/.EasyOCR/model/."""
    easyocr_dir = Path.home() / ".EasyOCR" / "model"
    craft_file = easyocr_dir / "craft_mlt_25k.pth"
    return craft_file.exists()


def prefetch_easyocr() -> bool:
    """Download EasyOCR PyTorch weights if missing."""
    if is_easyocr_cached():
        print("  ✔ EasyOCR weights verified in cache (~/.EasyOCR/model/).")
        return True

    print("\n⬇ Downloading EasyOCR PyTorch weights (~45 MB)...")
    try:
        import easyocr
        easyocr.Reader(["en"], verbose=False)
        print("  ✔ EasyOCR weights downloaded successfully!")
        return True
    except Exception as e:
        print(f"  ⚠️ EasyOCR prefetch notice: {e}", file=sys.stderr)
        return False


def ensure_models_ready(args: argparse.Namespace):
    """Preflight check for built-in models selected in the active configuration."""
    # 1. Granite Docling VLM
    if getattr(args, "pipeline", "modular") in ("vlm", "granite"):
        if getattr(args, "device", "auto") in ("mps", "auto") and is_mlx_available():
            prefetch_hf_model("ibm-granite/granite-docling-258M-mlx", "IBM Granite Docling (258M MLX)", 631)
        else:
            prefetch_hf_model("ibm-granite/granite-docling-258M", "IBM Granite Docling (258M VLM)", 512)
    elif getattr(args, "pipeline", "modular") == "granite-v2":
        prefetch_hf_model(GRANITE_V2_REPO, "IBM Granite Docling v2 (500M VLM)", 1180)

    # 2. SmolVLM-256M Alt-Text (Modular pipeline only)
    if getattr(args, "pipeline", "modular") == "modular" and not getattr(args, "no_images", False) and getattr(args, "vlm", "smolvlm") == "smolvlm":
        prefetch_hf_model("HuggingFaceTB/SmolVLM-256M-Instruct", "SmolVLM-256M", 550)

    # 3. EasyOCR
    if getattr(args, "pipeline", "modular") == "modular" and getattr(args, "ocr", "none") == "easyocr":
        prefetch_easyocr()


def download_all_builtin_models():
    """Command to download all built-in models up front for offline use."""
    print("=" * 60)
    print("          RPG2MD - Pre-downloading Built-in AI Models         ")
    print("=" * 60)
    prefetch_hf_model("ibm-granite/granite-docling-258M", "IBM Granite Docling (258M VLM)", 512)
    if is_mlx_available():
        prefetch_hf_model("ibm-granite/granite-docling-258M-mlx", "IBM Granite Docling (258M MLX)", 631)
    prefetch_hf_model(GRANITE_V2_REPO, "IBM Granite Docling v2 (500M VLM)", 1180)
    prefetch_hf_model("HuggingFaceTB/SmolVLM-256M-Instruct", "SmolVLM-256M", 550)
    prefetch_hf_model("docling-project/docling-layout-heron", "Docling Layout Heron", 150)
    prefetch_easyocr()
    print("\n" + "=" * 60)
    print("🎉 All built-in models are downloaded and verified in local cache!")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Preset Management
# ---------------------------------------------------------------------------

def get_presets_dir() -> Path:
    """Get the presets directory path, creating it if needed."""
    presets_dir = BASE_DIR / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    return presets_dir


def list_presets(presets_dir: Path) -> List[Path]:
    """List all available .json presets in the presets directory."""
    return sorted(list(presets_dir.glob("*.json")))


def save_preset(
    name: str,
    args: Any,
    presets_dir: Path,
    description: str = ""
) -> Path:
    """Serialize conversion settings into a named JSON preset file."""
    clean_name = slugify(name, max_length=50)
    preset_file = presets_dir / f"{clean_name}.json"

    preset_data = {
        "name": clean_name,
        "description": description or f"Custom preset '{clean_name}'",
        "pipeline": getattr(args, "pipeline", "modular"),
        "scale": getattr(args, "scale", 3.0),
        "no_images": getattr(args, "no_images", False),
        "naming_scheme": getattr(args, "naming_scheme", "sequential"),
        "custom_prefix": getattr(args, "custom_prefix", "img"),
        "vlm": getattr(args, "vlm", "smolvlm"),
        "vlm_url": getattr(args, "vlm_url", "http://127.0.0.1:8888/v1"),
        "vlm_model": getattr(args, "vlm_model", "Qwen2.5-VL-7B-Instruct-GGUF"),
        "vlm_words": getattr(args, "vlm_words", 5),
        "ocr": getattr(args, "ocr", "none"),
        "ocr_scale": getattr(args, "ocr_scale", 3.0),
        "force_ocr": getattr(args, "force_ocr", False),
        "table_mode": getattr(args, "table_mode", "accurate"),
        "table_images": getattr(args, "table_images", False),
        "no_headings": normalize_headings_setting(getattr(args, "no_headings", HEADINGS_AUTO)),
        "device": getattr(args, "device", "auto"),
        "threads": getattr(args, "threads", get_optimal_threads()),
    }

    preset_file.write_text(json.dumps(preset_data, indent=2), encoding="utf-8")
    return preset_file


def load_preset_file(preset_path: Path, args: Any) -> Any:
    """Load JSON preset file and populate the arguments namespace."""
    if not preset_path.exists():
        print(f"Error: Preset file '{preset_path.name}' not found.", file=sys.stderr)
        return args

    try:
        data = json.loads(preset_path.read_text(encoding="utf-8"))
        for k, v in data.items():
            if k not in ("file", "pages", "overwrite", "interactive", "download_models"):
                if k == "no_headings":
                    v = normalize_headings_setting(v)
                setattr(args, k, v)
        return args
    except Exception as e:
        print(f"Error reading preset '{preset_path.name}': {e}", file=sys.stderr)
        return args


# ---------------------------------------------------------------------------
# Interactive Menu Utilities & Input Validation
# ---------------------------------------------------------------------------

def prompt_choice_custom(
    title: str,
    options: List[str],
    default_idx: int = 1,
    prompt_label: str = "Choice [DEFAULT=1]: "
) -> int:
    """Prompt user with formatted options and robust numeric choice validation."""
    print(f"\n{title}")
    for idx, opt in enumerate(options, 1):
        print(f"[{idx}] {opt}")

    while True:
        choice = input(prompt_label).strip()
        if not choice:
            return default_idx
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return int(choice)
        print(f"Invalid selection. Please enter a number between 1 and {len(options)}.")


def prompt_text(title: str, default: str = "", prompt_prefix: str = "") -> str:
    """Prompt user for text input with optional default value."""
    prefix = f"{prompt_prefix} " if prompt_prefix else ""
    default_str = f" [DEFAULT={default}]" if default else ""
    val = input(f"{prefix}{title}{default_str}: ").strip()
    return val if val else default


def prompt_int(title: str, default: int, prompt_prefix: str = "", min_val: int = 1) -> int:
    """Prompt user for integer input with retry validation."""
    prefix = f"{prompt_prefix} " if prompt_prefix else ""
    while True:
        val = input(f"{prefix}{title} [DEFAULT={default}]: ").strip()
        if not val:
            return default
        try:
            int_val = int(val)
            if int_val >= min_val:
                return int_val
            print(f"Please enter an integer greater than or equal to {min_val}.")
        except ValueError:
            print("Invalid input. Please enter a valid whole number.")


def prompt_float(title: str, default: float, prompt_prefix: str = "", min_val: float = 0.1) -> float:
    """Prompt user for float input with retry validation."""
    prefix = f"{prompt_prefix} " if prompt_prefix else ""
    while True:
        val = input(f"{prefix}{title} [DEFAULT={default}]: ").strip()
        if not val:
            return default
        try:
            float_val = float(val)
            if float_val >= min_val:
                return float_val
            print(f"Please enter a number greater than or equal to {min_val}.")
        except ValueError:
            print("Invalid input. Please enter a valid decimal number.")


def prompt_yn(title: str, default_yes: bool = True) -> bool:
    """Prompt user for (Y/n) or (y/N) boolean."""
    prompt_suffix = " (Y/n): " if default_yes else " (y/N): "
    choice = input(f"{title}{prompt_suffix}").strip().lower()
    if not choice:
        return default_yes
    return choice in ("y", "yes", "true", "1")


def collapse_spaced_words(text: str) -> str:
    """Collapse spaced single characters on fantasy covers (e.g. 'B A L D U R \\' S   G A T E' -> 'BALDUR\\'S GATE')."""
    text = re.sub(r"\s*'\s*", "'", text)
    text = re.sub(r'\s{2,}', ' __WB__ ', text)
    pattern = re.compile(r'\b([A-Za-z0-9])\s+(?=[A-Za-z0-9]\b)')
    prev = ""
    while prev != text:
        prev = text
        text = pattern.sub(r'\1', text)
    text = text.replace('__WB__', ' ')
    return text


def slugify(text: str, max_length: int = 35) -> str:
    """Convert heading text into a clean snake_case filename slug, handling HTML entities and spaced letters."""
    text = html.unescape(text)
    text = collapse_spaced_words(text)
    text = re.sub(r'[^\w\s-]', '', text)
    text = re.sub(r'[-\s]+', '_', text).strip('_').lower()
    text = re.sub(r'[^a-z0-9_]', '', text)
    if not text:
        return "section"
    return text[:max_length].rstrip('_')


def parse_page_range(range_str: Optional[str]) -> Tuple[int, int]:
    """Parse strings like '1-10', '5', or 'all' into a (start, end) tuple. Raises ValueError on malformed syntax."""
    if not range_str or range_str.strip().lower() in ("all", "*", ""):
        return (1, 9223372036854775807)

    clean = range_str.strip()
    if "-" in clean:
        parts = clean.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid page range format '{range_str}'. Expected format like '1-10'.")
        part0 = parts[0].strip()
        part1 = parts[1].strip()
        if not (part0.isdigit() and part1.isdigit()):
            raise ValueError(f"Invalid non-numeric page range '{range_str}'.")
        start = int(part0)
        end = int(part1)
        if start < 1:
            start = 1
        return (start, max(start, end))

    if clean.isdigit():
        page = int(clean)
        if page < 1:
            page = 1
        return (page, page)

    raise ValueError(f"Invalid page specification '{range_str}'. Expected a number, range (e.g. '1-10'), or 'all'.")


# ---------------------------------------------------------------------------
# Live Terminal Heartbeat Spinner (TTY-Aware)
# ---------------------------------------------------------------------------

class LiveActivityStatus:
    """Background thread displaying animated spinner and elapsed seconds so process never looks frozen."""

    def __init__(self, message: str):
        self.message = message
        self.stop_event = threading.Event()
        self.thread = None
        self.start_time = None
        self.is_tty = sys.stdout.isatty()

    def _spin(self):
        spinner = itertools.cycle(["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"])
        while not self.stop_event.is_set():
            elapsed = int(time.time() - self.start_time)
            mins, secs = divmod(elapsed, 60)
            time_str = f"{mins:02d}:{secs:02d}"
            if self.is_tty:
                sys.stdout.write(f"\r  {next(spinner)} [{time_str} elapsed] {self.message}   ")
                sys.stdout.flush()
            time.sleep(0.15)

        if self.is_tty:
            sys.stdout.write("\r" + " " * 80 + "\r")
            sys.stdout.flush()

    def __enter__(self):
        self.start_time = time.time()
        self.stop_event.clear()
        if not self.is_tty:
            print(f"  ▶ {self.message}...")
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        return self

    def update_message(self, message: str):
        self.message = message

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_event.set()
        if self.thread:
            self.thread.join()


# ---------------------------------------------------------------------------
# Local Vision LLM Query (Qwen2.5-VL / DeepSeek via OpenAI API)
# ---------------------------------------------------------------------------

def query_local_vlm(image_path: Path, url: str, model: str, max_words: int = 5) -> str:
    """Send cropped image to local LLM / VLM endpoint for a concise description with diagnostic error reporting."""
    try:
        with open(image_path, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")

        prompt = (
            f"Provide a concise description of this RPG art, map, or diagram in {max_words} words or less. "
            f"Output ONLY the {max_words} words without preamble or quotes."
        )

        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_data}"}}
                    ]
                }
            ],
            "max_tokens": max_words * 4,
            "temperature": 0.1
        }

        endpoint = url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint = f"{endpoint}/chat/completions"

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            caption = data["choices"][0]["message"]["content"].strip()
            caption = re.sub(r'["\[\]\n\r]', '', caption).strip()
            words = caption.split()
            if len(words) > max_words:
                caption = " ".join(words[:max_words])
            return caption
    except Exception as e:
        print(f"\n  ⚠️ Local VLM warning ({e}). Falling back to standard alt-text.", file=sys.stderr)
        return "RPG Illustration"


# ---------------------------------------------------------------------------
# Converter & Pipeline Options Builder
# ---------------------------------------------------------------------------

def build_converter(args: argparse.Namespace) -> DocumentConverter:
    """Construct DocumentConverter with either Modular Pipeline or Granite Docling VLM (258M or v2 500M)."""
    if args.pipeline in VLM_PIPELINES:
        vlm_opts = VlmPipelineOptions()

        use_mlx = args.device in ("mps", "auto") and is_mlx_available()

        if args.pipeline == "granite-v2":
            # Granite Docling v2 500M (DocLang) via Docling's preset; MLX on Apple Silicon, Transformers otherwise
            vlm_opts.vlm_options = VlmConvertOptions.from_preset(
                "granite_docling_v2_500m",
                engine_options=MlxVlmEngineOptions() if use_mlx else TransformersVlmEngineOptions(),
            )
        elif use_mlx:
            vlm_opts.vlm_options = vlm_model_specs.GRANITEDOCLING_MLX
        else:
            vlm_opts.vlm_options = vlm_model_specs.GRANITEDOCLING_TRANSFORMERS

        # Clean cross-platform accelerator device handling
        vlm_opts.accelerator_options = AcceleratorOptions(
            device=args.device,
            num_threads=args.threads
        )
        vlm_opts.generate_picture_images = not args.no_images
        vlm_opts.images_scale = args.scale

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=VlmPipeline,
                    pipeline_options=vlm_opts,
                )
            }
        )

    # Standard Modular Pipeline
    opts = PdfPipelineOptions()

    opts.generate_picture_images = not args.no_images
    opts.images_scale = args.scale

    if not args.no_images and args.vlm == "smolvlm":
        opts.do_picture_description = True
        opts.picture_description_options.prompt = f"Describe this RPG art or map in {args.vlm_words} words or less."
    else:
        opts.do_picture_description = False

    if args.ocr == "none":
        opts.do_ocr = False
    elif args.ocr == "docling":
        opts.do_ocr = True
        opts.ocr_options = RapidOcrOptions(
            scale=args.ocr_scale,
            mode=OcrMode.FULL_PAGE if args.force_ocr else OcrMode.DEFAULT
        )
    elif args.ocr == "apple":
        opts.do_ocr = True
        opts.ocr_options = OcrMacOptions(
            scale=args.ocr_scale,
            mode=OcrMode.FULL_PAGE if args.force_ocr else OcrMode.DEFAULT
        )
    elif args.ocr == "easyocr":
        opts.do_ocr = True
        opts.ocr_options = EasyOcrOptions(
            lang=["en"],
            scale=args.ocr_scale,
            mode=OcrMode.FULL_PAGE if args.force_ocr else OcrMode.DEFAULT
        )
    elif args.ocr == "tesseract":
        opts.do_ocr = True
        opts.ocr_options = TesseractOcrOptions(
            lang=["eng"],
            mode=OcrMode.FULL_PAGE if args.force_ocr else OcrMode.DEFAULT
        )

    if args.table_mode == "none":
        opts.do_table_structure = False
    else:
        opts.do_table_structure = True
        table_mode = TableFormerMode.ACCURATE if args.table_mode == "accurate" else TableFormerMode.FAST
        opts.table_structure_options = TableStructureOptions(mode=table_mode)
    opts.generate_table_images = args.table_images

    # Always enable the heading-hierarchy stage in the pipeline; it is switched on or off per
    # document (auto / --headings / --no-headings) by set_heading_inference_active(), so mixed
    # batches do not rebuild the pipeline.
    opts.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)
    install_heading_mode_switch()

    opts.accelerator_options = AcceleratorOptions(
        device=args.device,
        num_threads=args.threads
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=StandardPdfPipeline,
                pipeline_options=opts
            )
        }
    )


# ---------------------------------------------------------------------------
# Interactive Setup Wizard
# ---------------------------------------------------------------------------

def run_interactive_wizard(args: argparse.Namespace) -> argparse.Namespace:
    """Walk user through interactive configuration prompts with preset support and validation."""
    print("=" * 60)
    print("             RPG2MD - Interactive Setup Wizard              ")
    print("=" * 60)

    presets_dir = get_presets_dir()
    available_presets = list_presets(presets_dir)

    # 1. Wizard Mode
    mode_options = [
        "Standard Setup (Essential settings)",
        "Advanced Setup (More granular control)"
    ]
    if available_presets:
        mode_options.append("Load a Saved Preset (from ./presets/)")

    mode_choice = prompt_choice_custom(
        "Select Wizard Mode:",
        mode_options,
        default_idx=1,
        prompt_label="Choice [DEFAULT=1]: "
    )

    # Handle Preset Loading
    if mode_choice == 3 and available_presets:
        p_choice = prompt_choice_custom(
            "Select Preset to Load:",
            [p.stem for p in available_presets],
            default_idx=1,
            prompt_label="Choice [DEFAULT=1]: "
        )
        chosen_preset = available_presets[p_choice - 1]
        args = load_preset_file(chosen_preset, args)
        print(f"\n✔ Loaded preset '{chosen_preset.stem}' successfully!")

        print("\n------------------------------------------------------------")
        print("-- Final Confirmation")
        print("------------------------------------------------------------\n")
        args.overwrite = prompt_yn("Overwrite existing files in _output/?", default_yes=False)

        print("\n" + "=" * 60)
        print("Configuration complete! Starting conversion...")
        print("=" * 60 + "\n")
        return args

    is_advanced = (mode_choice == 2)

    # 2. Pipeline Engine
    pipeline_choice = prompt_choice_custom(
        "Select Pipeline Engine:",
        [
            "Modular Pipeline (Fastest vector text + OCR; best for modern PDFs)",
            "VLM Passover (End-to-end neural vision; best for complex/legacy/scans)",
            "VLM Passover v2 (Granite Docling v2 500M; higher accuracy, MLX on Apple Silicon)"
        ],
        default_idx=1,
        prompt_label="Choice [DEFAULT=1]: "
    )
    args.pipeline = {1: "modular", 2: "granite", 3: "granite-v2"}[pipeline_choice]

    # 3. Image Resolution Scale
    scale_choice = prompt_choice_custom(
        "Image Resolution Scale:",
        [
            "3.0x Higher Resolution",
            "2.0x Standard Resolution",
            "1.0x Lower-Resolution",
            "Custom Scale Factor",
            "Discard all images"
        ],
        default_idx=1,
        prompt_label="Choice [DEFAULT=1]: "
    )
    if scale_choice == 1:
        args.scale = 3.0
        args.no_images = False
    elif scale_choice == 2:
        args.scale = 2.0
        args.no_images = False
    elif scale_choice == 3:
        args.scale = 1.0
        args.no_images = False
    elif scale_choice == 4:
        args.scale = prompt_float("Enter Custom Scale Factor", 3.0, prompt_prefix="   ↳")
        args.no_images = False
    elif scale_choice == 5:
        args.no_images = True

    # 4. Vision AI for Image Descriptions (Alt-Text)
    if not args.no_images:
        if args.pipeline == "modular":
            vlm_choice = prompt_choice_custom(
                "Vision AI for Image Descriptions (Alt-Text):",
                [
                    "SmolVLM-256M (Fastest built-in model)",
                    "Local LLM via Endpoint (e.g. Qwen2.5-VL)",
                    "None: Standard `![Image](link)`"
                ],
                default_idx=1,
                prompt_label="Choice [DEFAULT=1]: "
            )
            if vlm_choice == 1:
                args.vlm = "smolvlm"
                args.vlm_words = 5
            elif vlm_choice == 2:
                args.vlm = "local"
                args.vlm_url = prompt_text("Local VLM Endpoint URL (e.g. http://127.0.0.1:8888/v1)", args.vlm_url, prompt_prefix="       ↳")
                args.vlm_model = prompt_text("Local Model ID (e.g. Qwen2.5-VL-7B-Instruct-GGUF)", args.vlm_model, prompt_prefix="       ↳")
                args.vlm_words = prompt_int("Max Words per Alt-Text", 5, prompt_prefix="       ↳")
            elif vlm_choice == 3:
                args.vlm = "none"
        else:
            # Granite VLM handles layout and extraction natively
            vlm_choice = prompt_choice_custom(
                "Vision AI for Image Descriptions (Alt-Text):  (VLM Passover)",
                [
                    "None: Standard `![Image](link)`",
                    "Local LLM via Endpoint (e.g. Qwen2.5-VL)"
                ],
                default_idx=1,
                prompt_label="Choice [DEFAULT=1]: "
            )
            if vlm_choice == 1:
                args.vlm = "none"
            elif vlm_choice == 2:
                args.vlm = "local"
                args.vlm_url = prompt_text("Local VLM Endpoint URL (e.g. http://127.0.0.1:8888/v1)", args.vlm_url, prompt_prefix="       ↳")
                args.vlm_model = prompt_text("Local Model ID (e.g. Qwen2.5-VL-7B-Instruct-GGUF)", args.vlm_model, prompt_prefix="       ↳")
                args.vlm_words = prompt_int("Max Words per Alt-Text", 5, prompt_prefix="       ↳")
    else:
        args.vlm = "none"

    # 5. OCR Engine (Shown for Modular Pipeline)
    if args.pipeline == "modular":
        ocr_choice = prompt_choice_custom(
            "OCR Engine:  (Shown for Standard Pipeline)",
            [
                "None (Digital text; fastest, most accurate for modern PDFs)",
                "Docling Default (Built-in RapidOCR; good for majority of PDFs)",
                "Apple Vision Framework (Neural Engine; better OCR accuracy)",
                "EasyOCR (Built-in PyTorch; best for legacy PDFs/scans)",
                "Tesseract OCR (Open source OCR engine)"
            ],
            default_idx=1,
            prompt_label="Choice [DEFAULT=1]: "
        )
        ocr_map = {1: "none", 2: "docling", 3: "apple", 4: "easyocr", 5: "tesseract"}
        args.ocr = ocr_map[ocr_choice]
    else:
        args.ocr = "none"

    # 6. Advanced Settings
    if is_advanced:
        print("\n------------------------------------------------------------")
        print("-- Advanced Settings (Only shown if [2] Advanced was chosen)")
        print("------------------------------------------------------------\n")

        current_headings = normalize_headings_setting(getattr(args, "no_headings", HEADINGS_AUTO))
        headings_default_idx = {HEADINGS_AUTO: 1, False: 2, True: 3}[current_headings]
        headings_choice = prompt_choice_custom(
            "Heading Levels (heading hierarchy):",
            [
                "Auto (levels from PDF bookmarks, else heading numbering, else font sizes)",
                "Always on (Docling's own inference: bookmarks, numbering and font style)",
                "Always off (flat ## headings)"
            ],
            default_idx=headings_default_idx,
            prompt_label=f"Choice [DEFAULT={headings_default_idx}]: "
        )
        args.no_headings = {1: HEADINGS_AUTO, 2: False, 3: True}[headings_choice]

        if not args.no_images:
            naming_choice = prompt_choice_custom(
                "Image Naming Scheme:",
                [
                    '"img_001.png"',
                    '"<YourPrefix>_001.png"',
                    '"<PreviousHeading>_001.png"'
                ],
                default_idx=1,
                prompt_label="Choice [DEFAULT=1]: "
            )
            if naming_choice == 1:
                args.naming_scheme = "sequential"
                args.custom_prefix = "img"
            elif naming_choice == 2:
                args.naming_scheme = "custom"
                args.custom_prefix = prompt_text("Enter Custom Prefix", "img", prompt_prefix="   ↳")
            elif naming_choice == 3:
                args.naming_scheme = "heading"

        args.table_images = prompt_yn("Save snapshot images of tables as assets?", default_yes=False)

        if args.pipeline == "modular" and args.ocr != "none":
            args.force_ocr = prompt_yn("Force full-page OCR across all pages?", default_yes=False)

        while True:
            page_range_input = prompt_text("Page Range (e.g. '1-10', '5', or Enter for All)", "all")
            try:
                parse_page_range(page_range_input)
                args.pages = page_range_input if page_range_input.lower() != "all" else None
                break
            except ValueError as e:
                print(f"  ⚠️ {e} Please try again.")

        if args.pipeline == "modular":
            table_choice = prompt_choice_custom(
                "Table Recognition Mode:  (Standard Pipeline)",
                [
                    "Accurate (IBM TableFormer; best for complex tables)",
                    "Fast (Grid matching)",
                    "None (Treat tables as text)"
                ],
                default_idx=1,
                prompt_label="Choice [DEFAULT=1]: "
            )
            args.table_mode = {1: "accurate", 2: "fast", 3: "none"}[table_choice]

        device_choice = prompt_choice_custom(
            "Compute Accelerator Device:",
            [
                "Auto (Detect Best Available)",
                "Apple Silicon MPS (Metal Performance Shaders)",
                "CPU"
            ],
            default_idx=1,
            prompt_label="Choice [DEFAULT=1]: "
        )
        args.device = {1: "auto", 2: "mps", 3: "cpu"}[device_choice]

        optimal_threads = get_optimal_threads()
        args.threads = prompt_int("Worker CPU Threads", optimal_threads, prompt_prefix=f"[Auto Detected={optimal_threads}]")

    # 7. Save Settings as Preset Option
    save_preset_choice = prompt_yn("\nSave these settings as a reusable preset?", default_yes=False)
    if save_preset_choice:
        preset_name = prompt_text("Enter Preset Name", "my_preset", prompt_prefix="   ↳")
        preset_desc = prompt_text("Enter Optional Description", "", prompt_prefix="   ↳")
        saved_path = save_preset(preset_name, args, presets_dir, description=preset_desc)
        print(f"  ✔ Preset saved as 'presets/{saved_path.name}'")

    # 8. Final Confirmation: Overwrite
    print("\n------------------------------------------------------------")
    print("-- Final Confirmation")
    print("------------------------------------------------------------\n")
    args.overwrite = prompt_yn("Overwrite existing files in _output/?", default_yes=False)

    print("\n" + "=" * 60)
    print("Configuration complete! Starting conversion...")
    print("=" * 60 + "\n")
    return args


# ---------------------------------------------------------------------------
# Post-Processing: Per-Document Asset Isolation & Heading-Based Naming
# ---------------------------------------------------------------------------

def postprocess_assets_and_links(
    md_path: Path,
    raw_assets_dir: Path,
    target_assets_dir: Path,
    naming_scheme: str,
    custom_prefix: str,
    vlm_mode: str,
    vlm_url: str,
    vlm_model: str,
    vlm_words: int
) -> int:
    """Isolate assets into _output/<DocName>/_assets/ and normalize links in markdown."""
    if not md_path.exists():
        return 0

    content = md_path.read_text(encoding="utf-8")
    target_assets_dir.mkdir(parents=True, exist_ok=True)

    # Collect all image formats generated by Docling
    supported_extensions = ("*.png", "*.jpg", "*.jpeg", "*.webp")
    raw_images = []
    for ext in supported_extensions:
        raw_images.extend(raw_assets_dir.glob(ext))
    raw_images.sort()

    if not raw_images:
        return 0

    raw_images_by_name = {img.name: img for img in raw_images}

    image_counter = 1
    heading_counters: Dict[str, int] = {}
    current_heading = "cover"

    lines = content.splitlines()
    raw_to_new_name: Dict[str, Tuple[str, str]] = {}

    for line in lines:
        heading_match = re.match(r'^(#{1,6})\s+(.+)$', line.strip())
        if heading_match:
            current_heading = slugify(heading_match.group(2))

        img_matches = re.finditer(r'!\[(.*?)\]\(([^)]+)\)', line)
        for img_match in img_matches:
            # Match on exact basename to avoid partial matches (e.g. 'img_1.png' vs 'raw_img_10.png')
            target_name = Path(img_match.group(2)).name
            raw_img = raw_images_by_name.get(target_name)
            if raw_img is not None:
                raw_name = raw_img.name
                if raw_name not in raw_to_new_name:
                    if naming_scheme == "heading":
                        heading_counters[current_heading] = heading_counters.get(current_heading, 0) + 1
                        count_val = heading_counters[current_heading]
                        clean_name = f"{current_heading}_{count_val:03d}{raw_img.suffix}"
                    elif naming_scheme == "custom":
                        clean_name = f"{custom_prefix}_{image_counter:03d}{raw_img.suffix}"
                    else:
                        clean_name = f"img_{image_counter:03d}{raw_img.suffix}"

                    rel_link = f"_assets/{clean_name}"
                    raw_to_new_name[raw_name] = (clean_name, rel_link)
                    image_counter += 1

    for idx, raw_img in enumerate(raw_images, 1):
        if raw_img.name in raw_to_new_name:
            clean_name, rel_link = raw_to_new_name[raw_img.name]
        else:
            clean_name = f"img_{image_counter:03d}{raw_img.suffix}"
            rel_link = f"_assets/{clean_name}"
            image_counter += 1

        dest_img_path = target_assets_dir / clean_name
        if raw_img != dest_img_path:
            raw_img.replace(dest_img_path)

        if vlm_mode == "local":
            if sys.stdout.isatty():
                sys.stdout.write(f"\r  ↳ [Image {idx}/{len(raw_images)}] Generating VLM alt-text for '{clean_name}'...   ")
                sys.stdout.flush()
            alt_text = query_local_vlm(dest_img_path, vlm_url, vlm_model, vlm_words)
        else:
            alt_text = "RPG Illustration"

        old_ref_pattern = re.escape(raw_img.name)
        def _replace_alt(m):
            existing = (m.group(1) or "").strip()
            # Local VLM always supplies fresh alt-text; otherwise preserve any
            # existing caption (e.g. Docling/SmolVLM descriptions) and only
            # fall back to generic text when the caption is empty.
            new_alt = alt_text if vlm_mode == "local" else (existing or alt_text)
            return f'![{new_alt}]({rel_link})'
        content = re.sub(
            rf'!\[(.*?)\]\([^)]*{old_ref_pattern}\)',
            _replace_alt,
            content
        )

    if vlm_mode == "local" and sys.stdout.isatty():
        sys.stdout.write("\r" + " " * 80 + "\r")
        sys.stdout.flush()

    md_path.write_text(content, encoding="utf-8")
    return len(raw_images)


# ---------------------------------------------------------------------------
# Heading Mode: Auto (Bookmarks > Numbering > Font Size), On, Off
# ---------------------------------------------------------------------------

# Preset / args value for args.no_headings:
#   "auto" -> PDF bookmarks, else heading numbering, else font sizes; warns when still flat (the default)
#   False  -> heading levels forced on  (--headings)
#   True   -> heading levels forced off (--no-headings)
HEADINGS_AUTO = "auto"

def normalize_headings_setting(value: Any) -> Any:
    """Normalize a preset/args no_headings value to "auto", True (off) or False (on)."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v == HEADINGS_AUTO:
            return HEADINGS_AUTO
        if v in ("true", "off", "no", "1"):
            return True
        if v in ("false", "on", "yes", "0"):
            return False
        return HEADINGS_AUTO
    if value is None:
        return HEADINGS_AUTO
    return bool(value)


def pdf_has_bookmarks(pdf_path: Path) -> bool:
    """Return True if the PDF has a non-empty bookmark outline (checked with pypdfium2)."""
    try:
        import pypdfium2
        doc = pypdfium2.PdfDocument(str(pdf_path))
        try:
            return any(True for _ in doc.get_toc())
        finally:
            doc.close()
    except Exception:
        return False


# How headings get their levels for one document ("heading mode"):
#   "off"       -> flat ## headings, Docling's inference stage is skipped
#   "forced"    -> --headings / preset false: all of Docling's signals (bookmarks, numbering, font style)
#   "bookmarks" -> auto, PDF has bookmarks: Docling's bookmark-driven inference
#   "fallback"  -> auto, no bookmarks: heading numbering if enough headings are numbered,
#                  otherwise font-based inference (Docling's style signal)
HEADING_MODE_OFF = "off"
HEADING_MODE_FORCED = "forced"
HEADING_MODE_BOOKMARKS = "bookmarks"
HEADING_MODE_FALLBACK = "fallback"

# Heading numbering is trusted only when at least NUMBERING_MIN_COUNT headings carry a number
# and they are at least NUMBERING_MIN_SHARE of all headings, and the numbers use at least two
# different depths (a flat list of "1.", "2.", "3." says nothing about hierarchy).
NUMBERING_MIN_COUNT = 5
NUMBERING_MIN_SHARE = 0.6
# A result with at least this many headings that all share one level counts as flat.
FLAT_WARN_MIN_HEADINGS = 5

# "3", "3.2", "3.2.1" (optional trailing dot), then whitespace, then a capital letter, digit-free
# word start or an opening bracket/quote. Parts have at most 3 digits, so years ("2024 Rules"),
# dice ("1d6") and dates ("12.05.2024") never match, and a lower-case continuation
# ("10 ft. radius") is rejected too.
_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3})*)\.?\s+(?=[A-Z(\[\"'\u2018\u201c])")
# "Chapter 3", "Appendix A", "Appendix B.2": depth = number of dotted parts.
_CHAPTER_HEADING_RE = re.compile(
    r"^\s*(?:chapter|appendix)\s+(?:\d{1,3}|[A-Z]|[IVXLC]{1,6})((?:\.\d{1,3})*)(?=[\s.:\-\u2013\u2014]|$)",
    re.IGNORECASE,
)

_heading_mode = HEADING_MODE_OFF
_heading_report: Dict[str, Any] = {}


def heading_number_parts(text: str) -> Optional[Tuple[int, ...]]:
    """Return the numeric parts of a leading heading number ("3.2.1" -> (3, 2, 1)), or None."""
    m = _NUMBERED_HEADING_RE.match(text or "")
    if m:
        return tuple(int(part) for part in m.group(1).split("."))
    return None


def heading_number_depth(text: str) -> Optional[int]:
    """Return the numbering depth of a heading text ("3" -> 1, "3.2" -> 2, "Chapter 3" -> 1), or None."""
    parts = heading_number_parts(text)
    if parts is not None:
        return len(parts)
    c = _CHAPTER_HEADING_RE.match(text or "")
    if c:
        return c.group(1).count(".") + 1
    return None


def consistent_numbering_indices(texts: List[str]) -> set:
    """Indices of headings whose numbers form one increasing sequence in document order.

    Real section numbers only go up as the document goes on ("1", "1.1", "1.2", "2", "2.1" ...).
    A numbered list that Docling mislabeled as headings restarts at 1 and falls out of that order,
    so the longest strictly increasing run of numbers is kept and the rest are not trusted.
    "Chapter 3" / "Appendix A" headings carry no comparable number, so they are always kept.
    """
    keep = {i for i, t in enumerate(texts) if heading_number_parts(t) is None and heading_number_depth(t) is not None}
    numbered = [(i, heading_number_parts(t)) for i, t in enumerate(texts) if heading_number_parts(t) is not None]
    # Longest strictly increasing subsequence (n is the number of headings, so O(n^2) is fine)
    best = [1] * len(numbered)
    prev = [-1] * len(numbered)
    for j in range(len(numbered)):
        for k in range(j):
            if numbered[k][1] < numbered[j][1] and best[k] + 1 > best[j]:
                best[j] = best[k] + 1
                prev[j] = k
    if numbered:
        j = max(range(len(numbered)), key=lambda x: best[x])
        while j != -1:
            keep.add(numbered[j][0])
            j = prev[j]
    return keep


def numbering_is_usable(depths: List[Optional[int]]) -> bool:
    """Decide whether enough headings are numbered (and at different depths) to trust the numbers."""
    numbered = [d for d in depths if d is not None]
    if not depths or len(numbered) < NUMBERING_MIN_COUNT:
        return False
    if len(numbered) / len(depths) < NUMBERING_MIN_SHARE:
        return False
    return len(set(numbered)) >= 2


def assign_levels_from_numbering(doc: DoclingDocument) -> Optional[Dict[str, Any]]:
    """Set SectionHeaderItem levels from heading numbering when enough headings are numbered.

    Only items Docling already labeled as section headers are looked at (never list items or
    table rows). A number only counts when it fits the increasing order of the other numbers
    (see consistent_numbering_indices). Numbered headings get level = numbering depth (1..6).
    Unnumbered headings among them take the level their (font-based) level maps to on the
    numbered headings, or, when that font level has no numbered counterpart, the level of the
    previous heading. Returns a report dict, or None (and changes nothing) when numbering is
    not usable.
    """
    headings = [item for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    texts = [h.text for h in headings]
    trusted = consistent_numbering_indices(texts)
    depths = [heading_number_depth(t) if i in trusted else None for i, t in enumerate(texts)]
    if not numbering_is_usable(depths):
        return None

    # Font level (as inferred before) -> most common numbering depth among numbered headings
    by_font_level: Dict[int, Dict[int, int]] = {}
    for h, d in zip(headings, depths):
        if d is not None:
            counts = by_font_level.setdefault(h.level, {})
            counts[d] = counts.get(d, 0) + 1
    font_to_depth = {
        lvl: sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for lvl, counts in by_font_level.items()
    }

    new_levels: List[int] = []
    unnumbered_mapped = 0
    unnumbered_nearest = 0
    for h, d in zip(headings, depths):
        if d is not None:
            new_levels.append(min(d, 6))
        elif h.level in font_to_depth:
            new_levels.append(min(font_to_depth[h.level], 6))
            unnumbered_mapped += 1
        else:
            new_levels.append(new_levels[-1] if new_levels else 1)
            unnumbered_nearest += 1
    for h, lvl in zip(headings, new_levels):
        h.level = lvl

    return {
        "numbered": sum(1 for d in depths if d is not None),
        "total": len(headings),
        "unnumbered_font_mapped": unnumbered_mapped,
        "unnumbered_nearest": unnumbered_nearest,
    }


def heading_level_stats(doc: DoclingDocument) -> Tuple[int, set]:
    """Return (number of section headings, set of their levels)."""
    levels = [item.level for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    return len(levels), set(levels)


def is_flat_heading_result(doc: DoclingDocument) -> bool:
    """True if there are at least FLAT_WARN_MIN_HEADINGS section headings and they all share one level."""
    count, levels = heading_level_stats(doc)
    return count >= FLAT_WARN_MIN_HEADINGS and len(levels) == 1


def resolve_heading_mode(setting: Any, pdf_path: Path) -> Tuple[str, str]:
    """Decide how to set heading levels for one PDF.

    Returns (mode, one-line console note). Explicit on/off always wins; "auto" uses the PDF's
    bookmarks when it has some, otherwise falls back to heading numbering and then font sizes
    (decided after the headings are known, see _patched_heading_hierarchy_call).
    """
    setting = normalize_headings_setting(setting)
    if setting is False:
        return HEADING_MODE_FORCED, "Heading levels forced on (--headings or preset)"
    if setting is True:
        return HEADING_MODE_OFF, "Heading levels forced off (--no-headings or preset): flat ## headings"
    if pdf_has_bookmarks(pdf_path):
        return HEADING_MODE_BOOKMARKS, "Bookmarks found: using heading levels"
    return HEADING_MODE_FALLBACK, "No bookmarks found: trying heading numbering, then font sizes"


def _patched_heading_hierarchy_call(self, conv_res):
    """HeadingHierarchyModel.__call__ that honours the per-document heading mode."""
    if _heading_mode == HEADING_MODE_OFF:
        conv_res._pdf_outline = None
        return conv_res.document
    if _heading_mode != HEADING_MODE_FALLBACK:
        return _original_heading_hierarchy_call(self, conv_res)

    # No bookmarks: run Docling's font-style inference only (its bookmark and numbering signals
    # off), then let our numbering rule override the levels if enough headings are numbered.
    saved_options = self.options
    self.options = saved_options.model_copy(update={"use_bookmarks": False, "use_numbering": False})
    try:
        document = _original_heading_hierarchy_call(self, conv_res)
    finally:
        self.options = saved_options
    report = assign_levels_from_numbering(document)
    if report is not None:
        _heading_report.update(method="numbering", **report)
    else:
        _heading_report.update(method="font")
    return document


_original_heading_hierarchy_call = None


def install_heading_mode_switch() -> None:
    """Patch Docling's heading-hierarchy stage so it can be switched per document."""
    global _original_heading_hierarchy_call
    from docling.models.stages.heading_hierarchy.heading_hierarchy_model import HeadingHierarchyModel

    if _original_heading_hierarchy_call is None:
        _original_heading_hierarchy_call = HeadingHierarchyModel.__call__
        HeadingHierarchyModel.__call__ = _patched_heading_hierarchy_call


def set_heading_mode(mode: str) -> None:
    """Set the heading mode for the next conversion and clear the previous report."""
    global _heading_mode
    _heading_mode = mode
    _heading_report.clear()


def normalize_heading_levels(doc: DoclingDocument) -> int:
    """Shift section headings up so the shallowest one in the document is level 1.

    Relative gaps are kept (levels 3, 5, 6 become 1, 3, 4) rather than closed, so the
    difference between two heading levels still reflects how the PDF distinguished them.
    Only SectionHeaderItems are changed; a TitleItem is already written as '#'.
    Returns the number of levels shifted (0 when the shallowest heading is already level 1).
    """
    headings = [item for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    if not headings:
        return 0
    shift = min(h.level for h in headings) - 1
    if shift <= 0:
        return 0
    for h in headings:
        h.level = h.level - shift
    return shift


def describe_heading_result(doc: DoclingDocument, mode: str) -> Tuple[bool, List[str]]:
    """Decide how to write the headings and which console notes to print after conversion.

    Returns (write_true_levels, notes). In auto modes a flat result (all headings on one level)
    is written as flat ## headings and comes with a warning that suggests the explicit flags.
    """
    notes: List[str] = []
    if mode == HEADING_MODE_OFF:
        return False, notes
    if mode == HEADING_MODE_FORCED:
        shift = normalize_heading_levels(doc)
        if shift:
            notes.append(f"Heading levels shifted up by {shift} so the top heading is #")
        return True, notes

    if mode == HEADING_MODE_FALLBACK:
        if _heading_report.get("method") == "numbering":
            notes.append(
                f"Heading numbering found ({_heading_report['numbered']} of {_heading_report['total']} "
                "headings numbered): using heading levels from numbers"
            )
        else:
            notes.append("No usable heading numbering: using font-size heading levels")

    if is_flat_heading_result(doc):
        count, _ = heading_level_stats(doc)
        notes.append(
            f"⚠️  Heading levels came out flat ({count} headings, all on one level), so flat ## headings are "
            "written. Try --headings to force Docling's full inference (bookmarks, numbering, font styles), "
            "or --no-headings to keep flat ## headings and silence this warning."
        )
        return False, notes
    shift = normalize_heading_levels(doc)
    if shift:
        notes.append(f"Heading levels shifted up by {shift} so the top heading is #")
    return True, notes


# ---------------------------------------------------------------------------
# Markdown Text Cleanup (HTML Entities, Soft Hyphens)
# ---------------------------------------------------------------------------

# Fenced code blocks (``` or ~~~) and inline code spans (`...`, ``...``).
_MD_CODE_RE = re.compile(
    r"(?ms)^(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^(?P=fence)[ \t]*$"
    r"|(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`)"
)
_HTML_ENTITY_RE = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[a-zA-Z][a-zA-Z0-9]{1,31});")
# Entities that stand for a pipe; decoding them inside a table row would break the table.
_PIPE_ENTITY_NAMES = {"verbar", "vert", "VerticalLine", "mid"}
# Discretionary (soft) hyphen: marks a hyphenation point, never part of the word.
_SOFT_HYPHEN = "\u00ad"


def _decode_entity(entity: str, in_table_row: bool) -> str:
    body = entity[1:-1]
    if in_table_row:
        if body.lower() in ("#124", "#x7c") or body in _PIPE_ENTITY_NAMES:
            return entity
    if not body.startswith("#") and body not in html.entities.html5:
        return entity  # not a real named entity (html.unescape would decode a prefix like "&not")
    decoded = html.unescape(entity)
    if decoded == entity:
        return entity
    if in_table_row and "|" in decoded:
        return entity
    return decoded


def _clean_markdown_segment(segment: str) -> str:
    out_lines = []
    for line in segment.split("\n"):
        in_table_row = line.lstrip().startswith("|")
        line = _HTML_ENTITY_RE.sub(lambda m: _decode_entity(m.group(0), in_table_row), line)
        out_lines.append(line)
    return "\n".join(out_lines)


def cleanup_markdown_text(content: str) -> str:
    """Clean Docling's Markdown text outside code blocks and inline code.

    - Decodes HTML entities that Docling's Markdown serializer escapes into text
      ("D&amp;D" -> "D&D", "(&lt;30%" -> "(<30%"). Entities for a pipe ("&#124;") are kept
      inside table rows so the table stays valid.
    - Removes soft hyphens (U+00AD) left at line breaks, together with a stray space after
      them ("breakwa<U+00AD> ters" -> "breakwaters").
    """
    parts = []
    pos = 0
    for m in _MD_CODE_RE.finditer(content):
        parts.append(_clean_markdown_segment(content[pos:m.start()]))
        parts.append(m.group(0))
        pos = m.end()
    parts.append(_clean_markdown_segment(content[pos:]))
    content = "".join(parts)

    # Soft hyphens outside code: drop the soft hyphen and horizontal whitespace right after it.
    cleaned = []
    pos = 0
    for m in _MD_CODE_RE.finditer(content):
        cleaned.append(re.sub(_SOFT_HYPHEN + r"[ \t]*", "", content[pos:m.start()]))
        cleaned.append(m.group(0))
        pos = m.end()
    cleaned.append(re.sub(_SOFT_HYPHEN + r"[ \t]*", "", content[pos:]))
    return "".join(cleaned)


# ---------------------------------------------------------------------------
# Main Conversion Workflow
# ---------------------------------------------------------------------------

class TrueLevelMarkdownTextSerializer(MarkdownTextSerializer):
    """Markdown text serializer that writes section headings at Docling's own level.

    Docling's default Markdown serializer writes ``min(level + 1, 6)`` hashes for a
    SectionHeaderItem (reserving ``#`` for a document title), so inferred levels come out one
    level too deep and levels 5 and 6 both become ``######``. This subclass writes
    ``level`` hashes (clamped to 1..6). A TitleItem stays ``#``.
    """

    def _format_heading(
        self,
        text: str,
        item: TitleItem | SectionHeaderItem,
        in_table_cell: bool = False,
    ) -> str:
        if in_table_cell:
            return text
        num_hashes = 1 if isinstance(item, TitleItem) else max(1, min(item.level, 6))
        return f"{num_hashes * '#'} {text}"


def save_markdown_true_heading_levels(
    doc: DoclingDocument,
    filename: Path,
    artifacts_dir: Path,
    image_mode: ImageRefMode,
) -> None:
    """Save a DoclingDocument as Markdown with headings at Docling's true level.

    Mirrors DoclingDocument.save_as_markdown() (same artifact handling and Markdown
    parameters), but serializes with TrueLevelMarkdownTextSerializer.
    """
    filename = Path(filename)
    artifacts_dir, reference_path = doc._get_output_paths(filename, artifacts_dir)

    if image_mode == ImageRefMode.REFERENCED:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    new_doc = doc._make_copy_with_refmode(artifacts_dir, image_mode, None, reference_path=reference_path)

    serializer = MarkdownDocSerializer(
        doc=new_doc,
        text_serializer=TrueLevelMarkdownTextSerializer(),
        params=MarkdownParams(image_mode=image_mode),
    )
    filename.write_text(serializer.serialize().text, encoding="utf-8")


def convert_single_pdf(
    pdf_path: Path,
    output_dir: Path,
    converter: DocumentConverter,
    args: argparse.Namespace
) -> bool:
    """Convert one PDF document into a self-contained project folder with Markdown and _assets/."""
    doc_stem = pdf_path.stem
    doc_project_dir = output_dir / doc_stem
    out_md = doc_project_dir / f"{doc_stem}.md"

    if out_md.exists() and not args.overwrite:
        print(f"  ⏭  Skipping '{pdf_path.name}' (already converted. Use --overwrite to re-process).")
        return True

    total_pages = get_pdf_page_count(pdf_path)
    page_info = f" ({total_pages} pages)" if total_pages > 0 else ""
    print(f"\n▶ Processing: {pdf_path.name}{page_info}")
    start_time = time.time()

    doc_project_dir.mkdir(parents=True, exist_ok=True)
    target_assets = doc_project_dir / "_assets"
    target_assets.mkdir(parents=True, exist_ok=True)

    # Clean out stale assets when overwriting
    if args.overwrite and target_assets.exists():
        for old_file in target_assets.glob("*"):
            if old_file.is_file():
                old_file.unlink()

    temp_raw_assets = output_dir / f"_temp_assets_{doc_stem}"
    temp_raw_assets.mkdir(parents=True, exist_ok=True)

    try:
        page_range = parse_page_range(getattr(args, "pages", None))
    except ValueError as e:
        print(f"  ❌ Error parsing page range: {e}", file=sys.stderr)
        return False

    pipeline_label = get_pipeline_label(args.pipeline)

    heading_mode, heading_note = resolve_heading_mode(
        getattr(args, "no_headings", HEADINGS_AUTO), pdf_path
    )
    set_heading_mode(heading_mode)
    print(f"  🔖 {heading_note}")

    try:
        with LiveActivityStatus(f"Converting with {pipeline_label} (Neural Layout & Tables)..."):
            result = converter.convert(str(pdf_path), page_range=page_range)
            doc = result.document
            use_heading_levels, heading_notes = describe_heading_result(doc, heading_mode)

            if not use_heading_levels:
                # Flat ## headings (Docling's own Markdown export, as in 1.3.x)
                doc.save_as_markdown(
                    filename=out_md,
                    artifacts_dir=temp_raw_assets,
                    image_mode=ImageRefMode.REFERENCED if not args.no_images else ImageRefMode.PLACEHOLDER
                )
            else:
                # Heading levels on: write each heading at Docling's true level
                save_markdown_true_heading_levels(
                    doc=doc,
                    filename=out_md,
                    artifacts_dir=temp_raw_assets,
                    image_mode=ImageRefMode.REFERENCED if not args.no_images else ImageRefMode.PLACEHOLDER,
                )

        for note in heading_notes:
            print(f"  🔖 {note}")

        img_count = 0
        if not args.no_images:
            img_count = postprocess_assets_and_links(
                md_path=out_md,
                raw_assets_dir=temp_raw_assets,
                target_assets_dir=target_assets,
                naming_scheme=getattr(args, "naming_scheme", "sequential"),
                custom_prefix=getattr(args, "custom_prefix", "img"),
                vlm_mode=args.vlm,
                vlm_url=args.vlm_url,
                vlm_model=args.vlm_model,
                vlm_words=args.vlm_words
            )

        # Text cleanup: decode leaked HTML entities and drop leftover soft hyphens
        if out_md.exists():
            md_content = out_md.read_text(encoding="utf-8")
            cleaned_content = cleanup_markdown_text(md_content)
            if cleaned_content != md_content:
                out_md.write_text(cleaned_content, encoding="utf-8")

        if temp_raw_assets.exists():
            for f in temp_raw_assets.glob("*"):
                f.unlink()
            temp_raw_assets.rmdir()

        elapsed = time.time() - start_time
        processed_page_count = doc.num_pages() if hasattr(doc, "num_pages") else (total_pages or "N/A")
        print(f"  ✔ Finished '{pdf_path.name}' in {elapsed:.1f}s | Pages: {processed_page_count} | Images: {img_count}")
        print(f"  📁 Project  : {doc_project_dir.relative_to(BASE_DIR) if doc_project_dir.is_relative_to(BASE_DIR) else doc_project_dir}/")
        print(f"  📄 Markdown : {out_md.relative_to(BASE_DIR) if out_md.is_relative_to(BASE_DIR) else out_md}")
        print(f"  🖼️  Assets   : {target_assets.relative_to(BASE_DIR) if target_assets.is_relative_to(BASE_DIR) else target_assets}/")
        return True

    except Exception as e:
        print(f"  ❌ Error converting '{pdf_path.name}': {e}", file=sys.stderr)
        if temp_raw_assets.exists():
            import shutil
            shutil.rmtree(temp_raw_assets, ignore_errors=True)
        return False


def main():
    optimal_threads = get_optimal_threads()

    parser = argparse.ArgumentParser(
        description=f"RPG2MD v{__version__} - Convert RPG PDFs from _input to GitHub-flavored Markdown in _output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # General & Wizard
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch interactive numbered setup wizard")
    parser.add_argument("--preset", type=str, default=None, help="Load conversion settings from a named preset in presets/")
    parser.add_argument("--download-models", action="store_true", help="Download all built-in AI models to local cache and exit")
    parser.add_argument("--file", type=str, default=None, help="Convert a single specific PDF in _input/")
    parser.add_argument("--pages", type=str, default=None, help="Page range to convert (e.g. '1-10', '5', or 'all')")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .md files and asset folders")

    # Pipeline Engine
    parser.add_argument("--pipeline", choices=["modular", "granite", "granite-v2", "vlm"], default="modular", help="Conversion pipeline engine")

    # Image & Asset Settings
    parser.add_argument("--scale", type=float, default=3.0, help="Image extraction resolution scale (3.0 = High-Res)")
    parser.add_argument("--no-images", action="store_true", help="Disable image and map extraction")
    parser.add_argument("--naming-scheme", choices=["sequential", "custom", "heading"], default="sequential", help="Image naming scheme")
    parser.add_argument("--custom-prefix", type=str, default="img", help="Custom prefix if naming-scheme is custom")

    # Vision AI (Alt-Text)
    parser.add_argument("--vlm", choices=["smolvlm", "local", "none"], default="smolvlm", help="Vision AI model for alt-text")
    parser.add_argument("--vlm-url", type=str, default="http://127.0.0.1:8888/v1", help="Local VLM OpenAI-compatible API URL")
    parser.add_argument("--vlm-model", type=str, default="Qwen2.5-VL-7B-Instruct-GGUF", help="Model name for local VLM")
    parser.add_argument("--vlm-words", type=int, default=5, help="Max words for AI image description")

    # OCR Engines (Modular Pipeline)
    parser.add_argument("--ocr", choices=["none", "docling", "apple", "easyocr", "tesseract"], default="none", help="OCR backend engine")
    parser.add_argument("--ocr-scale", type=float, default=3.0, help="Raster upscaling factor before OCR")
    parser.add_argument("--force-ocr", action="store_true", help="Force full-page OCR across all pages")

    # Tables & Structure
    parser.add_argument("--table-mode", choices=["accurate", "fast", "none"], default="accurate", help="Table structure mode")
    parser.add_argument("--table-images", action="store_true", help="Save visual snapshot images of tables")
    parser.add_argument("--headings", dest="no_headings", action="store_const", const=False, default=argparse.SUPPRESS, help="Force Docling's heading hierarchy inference on, with headings written at Docling's true level (#, ##, ###, ...). Overrides the automatic heading-level detection")
    parser.add_argument("--no-headings", dest="no_headings", action="store_const", const=True, default=HEADINGS_AUTO, help="Force heading hierarchy inference off (flat ## headings). Overrides the automatic heading-level detection. Without either flag, heading levels are automatic: PDF bookmarks first, then heading numbering (3, 3.2, 3.2.1), then font sizes; a console warning appears if the result is still flat")

    # Performance
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto", help="Compute accelerator device")
    parser.add_argument("--threads", type=int, default=optimal_threads, help="Number of CPU worker threads")

    # Offline download flag handler
    if "--download-models" in sys.argv:
        download_all_builtin_models()
        sys.exit(0)

    # Preset pre-loading handler
    raw_args = sys.argv[1:]
    if "--preset" in raw_args:
        try:
            p_idx = raw_args.index("--preset")
            if p_idx + 1 < len(raw_args):
                p_name = raw_args[p_idx + 1]
                p_file = get_presets_dir() / (f"{p_name}.json" if not p_name.endswith(".json") else p_name)
                temp_ns = argparse.Namespace()
                temp_ns = load_preset_file(p_file, temp_ns)
                parser.set_defaults(**vars(temp_ns))
        except Exception as e:
            print(f"Warning: Could not pre-load preset: {e}", file=sys.stderr)

    # Wizard-First UX: If no arguments were passed, automatically launch the interactive wizard
    if len(sys.argv) == 1:
        args = parser.parse_args(["-i"])
    else:
        args = parser.parse_args()

    # Validate page range argument if provided via CLI
    if args.pages:
        try:
            parse_page_range(args.pages)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    # Launch wizard if requested
    if args.interactive:
        args = run_interactive_wizard(args)

    input_dir = BASE_DIR / "_input"
    output_dir = BASE_DIR / "_output"

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    converter = None

    while True:
        if args.file:
            target_file = input_dir / args.file if not Path(args.file).is_absolute() else Path(args.file)
            if not target_file.exists():
                print(f"Error: Specified file not found: {target_file}", file=sys.stderr)
                sys.exit(1)
            pdf_files = [target_file]
        else:
            pdf_files = sorted(list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF")))

        if not pdf_files:
            print(f"No PDF files found in '{input_dir.name}/'. Place PDFs there and re-run.")
            if not sys.stdin.isatty():
                sys.exit(0)
            retry_scan = prompt_yn("No PDFs found in _input/. Check again?", default_yes=True)
            if not retry_scan:
                sys.exit(0)
            continue

        range_display = args.pages if args.pages else "All Pages"
        pipeline_label = get_pipeline_label(args.pipeline)

        print("=" * 60)
        print(f"      RPG2MD v{__version__} - PDF to Markdown Batch Converter     ")
        print("=" * 60)
        print(f"📁 Input Directory  : {input_dir.name}/ ({len(pdf_files)} PDF{'s' if len(pdf_files) > 1 else ''} found)")
        print(f"📁 Output Directory : {output_dir.name}/")
        print(f"⚙️  Pipeline Engine  : {pipeline_label}")
        print(f"📄 Page Range       : {range_display}")
        print(f"🖼️  Image Scale      : {'None (Discarded)' if args.no_images else f'{args.scale}x'}")
        print(f"🏷️  Naming Scheme    : {args.naming_scheme}")
        print(f"🤖 Vision AI        : {args.vlm.upper()} ({args.vlm_words} words max alt-text)")
        if args.pipeline == "modular":
            print(f"🔍 OCR Engine       : {args.ocr.upper()} {'[Force Full Page]' if args.force_ocr else ''}")
        print("=" * 60)

        # Preflight check for selected built-in models
        ensure_models_ready(args)

        if converter is None:
            converter = build_converter(args)

        success_count = 0
        total_start = time.time()

        for pdf_path in pdf_files:
            if convert_single_pdf(pdf_path, output_dir, converter, args):
                success_count += 1

        total_elapsed = time.time() - total_start
        print("\n" + "=" * 60)
        print(f"🎉 All done! Successfully converted {success_count}/{len(pdf_files)} document(s) in {total_elapsed:.1f}s.")
        print("=" * 60)

        # Non-interactive / piped environments exit immediately
        if not sys.stdin.isatty():
            break

        print()
        run_another = prompt_yn("Do you wish to run another conversion?", default_yes=False)
        if not run_another:
            break

        use_same = prompt_yn("Use the same settings?", default_yes=True)
        if not use_same:
            # Re-run interactive wizard with fresh settings
            args = parser.parse_args(["-i"])
            args = run_interactive_wizard(args)
            converter = build_converter(args)
        else:
            # Reset specific file filter so subsequent runs re-scan _input/
            args.file = None


if __name__ == "__main__":
    main()
