#!/usr/bin/env python3
"""
rpg2md.py - RPG PDF to GitHub-Flavored Markdown Converter
Powered by Docling, IBM Granite Docling v2 (500M and 2B) and SmolVLM.

Converts tabletop RPG PDFs in `_input/` to clean Markdown in `_output/<DocName>/`,
extracting high-res images into `_output/<DocName>/_assets/` with AI captions as alt-text.
Each PDF is checked first: modern (digital) PDFs go through Docling's layout and table models,
scanned PDFs through Granite Docling v2.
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
import platform
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

__version__ = "2.0.0"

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

# Friendly exit if RPG2MD is started outside its virtual environment
try:
    import docling  # noqa: F401
except ModuleNotFoundError:
    if os.name == "nt":
        _activate, _venv_py = r".venv\Scripts\activate", r".\.venv\Scripts\python rpg2md.py"
    else:
        _activate, _venv_py = "source .venv/bin/activate", "./.venv/bin/python rpg2md.py"
    if (BASE_DIR / ".venv").is_dir():
        print(
            "RPG2MD can't find Docling because its virtual environment isn't active.\n"
            f"Run this first (once per terminal window):  {_activate}\n"
            f"Or start RPG2MD with:  {_venv_py}"
        )
    else:
        print(
            "RPG2MD can't find Docling. Follow the Installation steps in README.md\n"
            "to create the virtual environment and install the requirements."
        )
    sys.exit(1)

# Docling Imports
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorOptions,
    HeadingHierarchyOptions,
    PdfPipelineOptions,
    TableFormerMode,
    TableStructureOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.datamodel.vlm_engine_options import MlxVlmEngineOptions, TransformersVlmEngineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling.pipeline.vlm_pipeline import VlmPipeline
from docling_core.types.doc import DocItemLabel, ImageRefMode
from docling_core.types.doc.document import (
    CodeItem,
    DoclingDocument,
    ListItem,
    RichTableCell,
    SectionHeaderItem,
    TitleItem,
)
from docling_core.transforms.serializer.base import SerializationResult  # noqa: F401
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer,
    MarkdownParams,
    MarkdownPictureSerializer,
    MarkdownTextSerializer,
)


# ---------------------------------------------------------------------------
# Hardware & Environment Detection
# ---------------------------------------------------------------------------

def get_optimal_threads() -> int:
    """Detect available CPU cores and calculate optimal worker threads."""
    cores = os.cpu_count() or 4
    return max(1, cores - 2) if cores > 4 else cores


# Conversion pipelines:
#   "modular"       -> Digital PDFs: Docling layout + TableFormer (reads the PDF's own text)
#   "granite-v2"    -> Scanned PDFs, Standard: Granite Docling v2 500M
#   "granite-v2-2b" -> Scanned PDFs, Rough scan: Granite Docling v2 2B
#   "auto"          -> pick per PDF from the detected PDF type (the default)
PIPELINE_AUTO = "auto"
PIPELINE_CHOICES = (PIPELINE_AUTO, "modular", "granite-v2", "granite-v2-2b")
VLM_PIPELINES = ("granite-v2", "granite-v2-2b")
VLM_PRESETS = {"granite-v2": "granite_docling_v2_500m", "granite-v2-2b": "granite_docling_v2_2b"}
GRANITE_V2_REPO = "ibm-granite/granite-docling-v2-500m"
GRANITE_V2_2B_REPO = "ibm-granite/granite-docling-v2-2b"

# Detected PDF types
PDF_DIGITAL = "digital"
PDF_SCANNED = "scanned"

# Scan quality setting for scanned PDFs (wizard / presets)
SCAN_STANDARD = "standard"
SCAN_ROUGH = "rough"


def get_pipeline_label(pipeline: str) -> str:
    """Human-readable label for the selected pipeline engine."""
    if pipeline == "granite-v2":
        return "Granite Docling v2 (500M)"
    if pipeline == "granite-v2-2b":
        return "Granite Docling v2 (2B)"
    return "Docling Layout & Tables"


def get_type_label(pipeline: str) -> str:
    """PDF type label shown to the user for the pipeline a PDF runs through."""
    if pipeline == "granite-v2":
        return "Scanned"
    if pipeline == "granite-v2-2b":
        return "Rough scan"
    return "Digital"


def pipeline_for(pdf_type: str, scan_quality: str = SCAN_STANDARD) -> str:
    """Map a detected PDF type (and the scan setting) to a pipeline."""
    if pdf_type == PDF_SCANNED:
        return "granite-v2-2b" if scan_quality == SCAN_ROUGH else "granite-v2"
    return "modular"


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


HW_MLX = "mlx"
HW_APPLE = "apple"
HW_CUDA = "cuda"
HW_CPU = "cpu"


def detect_hardware() -> Tuple[str, str]:
    """Return (kind, label) for the best compute hardware found: MLX, Apple GPU, CUDA GPU or CPU only."""
    is_apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    if is_apple_silicon and is_mlx_available():
        return HW_MLX, "Apple Silicon with MLX"
    try:
        import torch
        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "NVIDIA GPU"
            return HW_CUDA, f"CUDA GPU ({name})"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return HW_APPLE, "Apple Silicon GPU (MLX not installed, using PyTorch)"
    except Exception:
        pass
    return HW_CPU, "CPU only (no GPU found, scanned PDFs will be slow)"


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
# PDF Type Detection (Digital vs Scanned)
# ---------------------------------------------------------------------------

# A page counts as a scan when images cover at least this share of the page...
SCAN_IMAGE_COVERAGE = 0.80
# ...and it has no visible text (no text at all, or only an invisible OCR text layer).
# The PDF counts as scanned when at least this share of its checked (non-blank) pages are scans.
SCAN_PAGE_SHARE = 0.5
# At most this many pages are checked, spread evenly through the PDF.
DETECT_MAX_PAGES = 30

# PDF text render modes that draw nothing on the page: 3 = invisible, 7 = clip only.
# OCR tools write their text layer this way over the scanned page image.
_INVISIBLE_RENDER_MODES = (3, 7)


def classify_page_objects(page_area: float, image_areas: List[float], text_modes: List[int]) -> str:
    """Classify one page from its image areas and the render modes of its text objects.

    Returns "blank" (nothing on the page), "scan" (images cover the page and there is no visible
    text: image-only, or images under an invisible OCR text layer) or "digital".
    """
    if not image_areas and not text_modes:
        return "blank"
    coverage = min(1.0, sum(image_areas) / page_area) if page_area > 0 else 0.0
    visible_text = sum(1 for m in text_modes if m not in _INVISIBLE_RENDER_MODES)
    if coverage >= SCAN_IMAGE_COVERAGE and visible_text == 0:
        return "scan"
    return "digital"


def classify_pdf_pages(page_kinds: List[str]) -> str:
    """Decide the PDF type from its page classifications (see classify_page_objects)."""
    counted = [k for k in page_kinds if k != "blank"]
    if not counted:
        return PDF_DIGITAL
    scans = sum(1 for k in counted if k == "scan")
    return PDF_SCANNED if scans / len(counted) >= SCAN_PAGE_SHARE else PDF_DIGITAL


def _sample_page_indices(total: int, max_pages: int = DETECT_MAX_PAGES) -> List[int]:
    if total <= max_pages:
        return list(range(total))
    step = total / max_pages
    return sorted({int(i * step) for i in range(max_pages)})


def _page_object_summary(page: Any) -> Tuple[float, List[float], List[int]]:
    """Return (page area, image areas, text render modes) for one pypdfium2 page (raw PDFium calls)."""
    import pypdfium2.raw as pdfium_c
    import ctypes

    width, height = page.get_size()
    page_area = float(width) * float(height)
    image_areas: List[float] = []
    text_modes: List[int] = []

    def bounds(obj) -> Tuple[float, float, float, float]:
        left, bottom, right, top = (ctypes.c_float() for _ in range(4))
        ok = pdfium_c.FPDFPageObj_GetBounds(obj, left, bottom, right, top)
        if not ok:
            return (0.0, 0.0, 0.0, 0.0)
        return (left.value, bottom.value, right.value, top.value)

    def clipped_area(b: Tuple[float, float, float, float]) -> float:
        l, bt, r, t = b
        l, r = max(0.0, min(l, r)), min(float(width), max(l, r))
        bt, t = max(0.0, min(bt, t)), min(float(height), max(bt, t))
        return max(0.0, r - l) * max(0.0, t - bt)

    def walk(obj, outer_bounds=None, depth=0):
        kind = pdfium_c.FPDFPageObj_GetType(obj)
        if kind == pdfium_c.FPDF_PAGEOBJ_TEXT:
            text_modes.append(int(pdfium_c.FPDFTextObj_GetTextRenderMode(obj)))
        elif kind == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            # Inside a form XObject the child bounds are in form space, so use the form's bounds
            image_areas.append(clipped_area(outer_bounds or bounds(obj)))
        elif kind == pdfium_c.FPDF_PAGEOBJ_FORM and depth < 8:
            form_bounds = outer_bounds or bounds(obj)
            for i in range(pdfium_c.FPDFFormObj_CountObjects(obj)):
                walk(pdfium_c.FPDFFormObj_GetObject(obj, i), form_bounds, depth + 1)

    for i in range(pdfium_c.FPDFPage_CountObjects(page.raw)):
        walk(pdfium_c.FPDFPage_GetObject(page.raw, i))
    return page_area, image_areas, text_modes


def detect_pdf_type(pdf_path: Path) -> str:
    """Detect whether a PDF is digital or scanned.

    A PDF counts as scanned when most of its pages are page-sized images with no visible text:
    image-only pages, or pages with an invisible OCR text layer (text render mode 3) over the
    page image. Everything else counts as digital. If the PDF can't be read, digital is assumed.
    """
    try:
        import pypdfium2
        doc = pypdfium2.PdfDocument(str(pdf_path))
    except Exception:
        return PDF_DIGITAL
    try:
        kinds = []
        for idx in _sample_page_indices(len(doc)):
            page = doc[idx]
            try:
                kinds.append(classify_page_objects(*_page_object_summary(page)))
            finally:
                page.close()
        return classify_pdf_pages(kinds)
    except Exception:
        return PDF_DIGITAL
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Models: First-Run Screen, Cache Checks & Downloads
# ---------------------------------------------------------------------------

# Only weights, configs and tokenizers are fetched (some repos also hold large ONNX exports).
_HF_ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.py"]

FIRST_RUN_MARKER = BASE_DIR / ".first_run_done"


def get_model_catalog() -> List[Dict[str, Any]]:
    """The models RPG2MD uses: key, display name, Hugging Face downloads, and whether it is required.

    Each download is (repo_id, revision, weight file that proves it is downloaded, allow_patterns).
    SmolVLM uses the MLX build on Apple Silicon with MLX, the standard build elsewhere.
    """
    smolvlm_repo = "moot20/SmolVLM-256M-Instruct-MLX" if is_mlx_available() else "HuggingFaceTB/SmolVLM-256M-Instruct"
    return [
        {
            "key": "layout",
            "name": "Docling Layout & Tables",
            "required": True,
            "downloads": [
                ("docling-project/docling-layout-heron", None, "model.safetensors", None),
                ("docling-project/docling-models", "v2.3.0",
                 "model_artifacts/tableformer/accurate/tableformer_accurate.safetensors", None),
            ],
        },
        {
            "key": "granite-v2",
            "name": "Granite Docling v2 (500M)",
            "required": True,
            "downloads": [(GRANITE_V2_REPO, None, "model.safetensors", _HF_ALLOW_PATTERNS)],
        },
        {
            "key": "smolvlm",
            "name": "SmolVLM (256M)",
            "required": True,
            "downloads": [(smolvlm_repo, None, "model.safetensors", _HF_ALLOW_PATTERNS)],
        },
        {
            "key": "granite-v2-2b",
            "name": "Granite Docling v2 (2B)",
            "required": False,
            "downloads": [(GRANITE_V2_2B_REPO, None, "model.safetensors", _HF_ALLOW_PATTERNS)],
        },
    ]


def get_model(key: str) -> Dict[str, Any]:
    return next(m for m in get_model_catalog() if m["key"] == key)


def _hf_cache_dir() -> Path:
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


def is_hf_file_cached(repo_id: str, filename: str) -> bool:
    """True when a snapshot of the repo in the Hugging Face cache holds the given file (symlinks resolved)."""
    snapshots_dir = _hf_cache_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots_dir.exists():
        return False
    return any((snap / filename).exists() for snap in snapshots_dir.iterdir() if snap.is_dir())


def is_hf_file_cached_at(repo_id: str, filename: str, revision: Optional[str]) -> bool:
    """Like is_hf_file_cached, but for a pinned revision (tag) the cache must also know that tag,
    so the model can be found offline."""
    if revision is None:
        return is_hf_file_cached(repo_id, filename)
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(repo_id, filename, revision=revision)
        return isinstance(path, str) and Path(path).exists()
    except Exception:
        return False


def is_model_installed(model: Dict[str, Any]) -> bool:
    return all(is_hf_file_cached_at(repo, weight, rev) for repo, rev, weight, _pat in model["downloads"])


_original_download_hf_model = None


def install_model_download_filter() -> None:
    """Make Docling fetch only the files RPG2MD needs for its catalog models.

    Docling's VLM engines download a whole Hugging Face repo when they load a model. The
    standard SmolVLM repo also holds about 3 GB of ONNX copies that are never used, so for
    catalog models with a file filter Docling's download goes through the same filter as
    RPG2MD's own downloads (weights, configs and tokenizers only).
    """
    global _original_download_hf_model
    from docling.models.utils import hf_model_download

    if _original_download_hf_model is not None:
        return
    _original_download_hf_model = hf_model_download.download_hf_model
    patterns_by_repo = {}
    for model in get_model_catalog() + [{"downloads": [("HuggingFaceTB/SmolVLM-256M-Instruct", None, "", _HF_ALLOW_PATTERNS)]}]:
        for repo, _rev, _weight, patterns in model["downloads"]:
            if patterns:
                patterns_by_repo[repo] = patterns

    def filtered_download_hf_model(repo_id, local_dir=None, force=False, progress=False, revision=None, trust_remote_code=False):
        patterns = patterns_by_repo.get(repo_id)
        if patterns is None or local_dir is not None:
            return _original_download_hf_model(
                repo_id=repo_id, local_dir=local_dir, force=force, progress=progress,
                revision=revision, trust_remote_code=trust_remote_code,
            )
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=patterns, force_download=force))

    hf_model_download.download_hf_model = filtered_download_hf_model


def download_model(model: Dict[str, Any]) -> bool:
    """Download one catalog model into the Hugging Face cache (skips files already there)."""
    if is_model_installed(model):
        print(f"  ✔ {model['name']}: Installed")
        return True
    print(f"  ⬇ Downloading {model['name']}...")
    try:
        from huggingface_hub import snapshot_download
        for repo, rev, _weight, patterns in model["downloads"]:
            snapshot_download(repo_id=repo, revision=rev, allow_patterns=patterns)
        print(f"  ✔ {model['name']}: Installed")
        return True
    except Exception as e:
        print(f"  ⚠️ Could not download {model['name']}: {e}", file=sys.stderr)
        return False


def render_model_screen(show_status: bool = False) -> str:
    """The first-run model screen text. With show_status, each model is marked Installed / Not downloaded."""
    def status(key: str) -> str:
        if not show_status:
            return ""
        return "  [Installed]" if is_model_installed(get_model(key)) else "  [Not downloaded]"

    return (
        "Before your first conversion, RPG2MD needs a few small AI models. They download once, are saved "
        "on this computer, and everything runs offline after that. Nothing about your PDFs is ever uploaded.\n"
        "\n"
        "Required\n"
        f"  • Docling Layout & Tables: approx. 500 MB{status('layout')}\n"
        "      For modern PDFs. Converts the headings, text, images, and tables on each page.\n"
        "\n"
        f"  • Granite Docling v2 (500M): approx. 1.2 GB{status('granite-v2')}\n"
        "      For older PDFs. Scans the books for headings, text, images, and tables on each page.\n"
        "\n"
        f"  • SmolVLM (256M): approx. 550 MB{status('smolvlm')}\n"
        "      For image captions. Writes a basic caption for each image.\n"
        "\n"
        "Optional\n"
        f"  • Granite Docling v2 (2B): up to 6 GB{status('granite-v2-2b')}\n"
        "      Slower but more accurate on rough, faded or crooked\n"
        "      scans. Downloaded only if you choose \"Rough scan.\"\n"
        "\n"
        "  [1] Download required now (recommended)\n"
        "  [2] Download required + optional now\n"
        "  [3] Download each model when needed\n"
        "  [4] Quit\n"
    )


def run_model_screen(show_status: bool = False) -> int:
    """Show the model screen, act on the choice and return it (1-4).

    On end of input (no answer possible, e.g. an AI assistant or script with no stdin) it acts as
    [3] Download each model when needed. The first-run marker is written for choices 1-3.
    """
    print()
    print(render_model_screen(show_status=show_status))
    choice = 3
    while True:
        try:
            raw = input("Choice [DEFAULT=1]: ").strip()
        except EOFError:
            print("\n  (No answer given: models will download when needed.)")
            return 3
        if not raw:
            choice = 1
            break
        if raw.isdigit() and 1 <= int(raw) <= 4:
            choice = int(raw)
            break
        print("Invalid selection. Please enter a number between 1 and 4.")

    if choice == 4:
        return 4
    if choice in (1, 2):
        print()
        for model in get_model_catalog():
            if model["required"] or choice == 2:
                download_model(model)
    try:
        FIRST_RUN_MARKER.write_text(f"RPG2MD {__version__}\n", encoding="utf-8")
    except OSError:
        pass
    if choice == 3:
        print("\n  ✔ OK. Each model will download the first time it is needed.")
    return choice


def missing_required_models() -> List[str]:
    return [m["name"] for m in get_model_catalog() if m["required"] and not is_model_installed(m)]


def models_needed(pipelines: List[str], captions_builtin: bool) -> List[Dict[str, Any]]:
    """Catalog models needed for the given pipelines and caption choice."""
    keys = []
    for p in pipelines:
        key = "layout" if p == "modular" else p
        if key not in keys:
            keys.append(key)
    if captions_builtin:
        keys.append("smolvlm")
    return [get_model(k) for k in keys]


def ensure_models_ready(pipelines: List[str], captions_builtin: bool) -> None:
    """Download any model the coming conversion needs that is not on this computer yet."""
    for model in models_needed(pipelines, captions_builtin):
        if not is_model_installed(model):
            download_model(model)


# ---------------------------------------------------------------------------
# Preset Management
# ---------------------------------------------------------------------------

# Settings a preset stores (RPG2MD 2.0). Keys from older presets that are not here
# (ocr, scale, naming_scheme, device, ...) are ignored with a note.
PRESET_KEYS = ("vlm", "vlm_url", "vlm_model", "vlm_words", "no_images", "no_headings", "scan_quality", "pipeline")


def get_presets_dir() -> Path:
    """Get the presets directory path, creating it if needed."""
    presets_dir = BASE_DIR / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    return presets_dir


def list_presets(presets_dir: Path) -> List[Path]:
    """List all available .json presets in the presets directory."""
    return sorted(list(presets_dir.glob("*.json")))


def read_preset_description(preset_path: Path) -> str:
    try:
        return str(json.loads(preset_path.read_text(encoding="utf-8")).get("description", "") or "")
    except Exception:
        return ""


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
        "vlm": getattr(args, "vlm", "smolvlm"),
        "vlm_url": getattr(args, "vlm_url", None),
        "vlm_model": getattr(args, "vlm_model", None),
        "vlm_words": getattr(args, "vlm_words", 5),
        "no_images": getattr(args, "no_images", False),
        "no_headings": normalize_headings_setting(getattr(args, "no_headings", HEADINGS_AUTO)),
        "scan_quality": getattr(args, "scan_quality", SCAN_STANDARD),
        "pipeline": getattr(args, "pipeline", PIPELINE_AUTO) if getattr(args, "pipeline", PIPELINE_AUTO) in PIPELINE_CHOICES else PIPELINE_AUTO,
    }

    preset_file.write_text(json.dumps(preset_data, indent=2), encoding="utf-8")
    return preset_file


def load_preset_file(preset_path: Path, args: Any, quiet: bool = False) -> Any:
    """Load a JSON preset file into the arguments namespace.

    Only the settings RPG2MD 2.0 still uses are applied; older keys (ocr, scale,
    naming_scheme, ...) are ignored, with a one-line note. Missing pipeline defaults to auto.
    """
    if not preset_path.exists():
        print(f"Error: Preset file '{preset_path.name}' not found.", file=sys.stderr)
        return args

    try:
        data = json.loads(preset_path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Error reading preset '{preset_path.name}': {e}", file=sys.stderr)
        return args

    ignored = []
    for k, v in data.items():
        if k in ("name", "description"):
            continue
        if k not in PRESET_KEYS:
            ignored.append(k)
            continue
        if k == "no_headings":
            v = normalize_headings_setting(v)
        if k == "vlm" and v not in ("smolvlm", "local", "none"):
            v = "smolvlm"
        if k == "scan_quality" and v not in (SCAN_STANDARD, SCAN_ROUGH):
            v = SCAN_STANDARD
        if k == "pipeline" and v not in PIPELINE_CHOICES:
            v = PIPELINE_AUTO
        setattr(args, k, v)
    if getattr(args, "pipeline", None) not in PIPELINE_CHOICES:
        args.pipeline = PIPELINE_AUTO
    if ignored and not quiet:
        print(
            f"  ℹ️  Preset '{preset_path.stem}' has settings RPG2MD {__version__} no longer uses "
            f"({', '.join(ignored)}); they were ignored."
        )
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


def format_conversion_progress(
    completed: int,
    total: int,
    message: str,
    elapsed_s: float,
    tty: bool = True,
) -> str:
    """One progress line: a bar on a TTY, a plain page count when output is redirected."""
    mins, secs = divmod(int(elapsed_s), 60)
    time_str = f"{mins:02d}:{secs:02d}"
    counts = f"{completed}/{total} pages" if total else "pages pending"
    if tty:
        width = 20
        filled = int(width * completed / total) if total else 0
        filled = max(0, min(width, filled))
        bar = "█" * filled + "░" * (width - filled)
        return f"  [{bar}]  {counts}  {message}  {time_str}"
    return f"  ▶ {message}: {counts} ({time_str})"


class ConversionProgress:
    """Page-level conversion progress. TTY rewrites one line; non-TTY prints plain lines."""

    def __init__(self, message: str):
        self.message = message
        self.completed = 0
        self.total = 0
        self.start_time = time.time()
        self.is_tty = sys.stdout.isatty()
        self.stop_event = threading.Event()
        self.thread = None
        self._lock = threading.Lock()
        self._last_plain = None
        self._closed = False

    def _elapsed(self) -> float:
        return time.time() - self.start_time

    def _render_tty(self) -> None:
        line = format_conversion_progress(
            self.completed, self.total, self.message, self._elapsed(), tty=True
        )
        sys.stdout.write("\r" + line[:120].ljust(120))
        sys.stdout.flush()

    def _render_plain(self, force: bool = False) -> None:
        if not self.total and not force:
            key = ("start", self.message)
        else:
            key = (self.completed, self.total, self.message)
        if key == self._last_plain:
            return
        # On long books, print every page only for short runs; otherwise every 10 pages and the last page.
        if (
            not force
            and self.total > 20
            and self.completed not in (0, 1, self.total)
            and self.completed % 10 != 0
        ):
            return
        self._last_plain = key
        print(format_conversion_progress(
            self.completed, self.total, self.message, self._elapsed(), tty=False
        ))

    def _spin(self) -> None:
        while not self.stop_event.wait(0.2):
            if self.is_tty:
                with self._lock:
                    self._render_tty()

    def _refresh(self, force_plain: bool = False) -> None:
        if self._closed:
            return
        if self.is_tty:
            self._render_tty()
        else:
            self._render_plain(force=force_plain)

    def set_pages(self, completed: int, total: int) -> None:
        with self._lock:
            self.completed = max(0, completed)
            self.total = max(0, total)
            self._refresh()

    def update_message(self, message: str) -> None:
        with self._lock:
            if message == self.message:
                return
            self.message = message
            self._refresh(force_plain=True)

    def on_docling_progress(self, event: Any) -> None:
        if isinstance(event, dict):
            kind = event.get("kind")
            completed_pages = event.get("completed_pages")
            total_pages = event.get("total_pages")
            label = event.get("label")
            completed_items = event.get("completed_items")
            total_items = event.get("total_items")
            phase = event.get("phase")
            class_name = ""
        else:
            kind = getattr(getattr(event, "kind", None), "value", getattr(event, "kind", None))
            completed_pages = getattr(event, "completed_pages", None)
            total_pages = getattr(event, "total_pages", None)
            label = getattr(event, "label", None)
            completed_items = getattr(event, "completed_items", None)
            total_items = getattr(event, "total_items", None)
            phase = getattr(getattr(event, "phase", None), "value", getattr(event, "phase", ""))
            class_name = event.__class__.__name__
        if kind == "page_completed" or class_name == "PageCompletedProgress":
            self.set_pages(int(completed_pages), int(total_pages))
        elif kind == "enrichment_progress" or class_name == "EnrichmentProgress":
            self.update_message(f"{label or 'finishing conversion'}: {completed_items}/{total_items}")
        elif kind == "phase_started" or class_name == "PhaseStartedProgress":
            if phase in ("assemble", "enrich") and self.total and self.completed >= self.total:
                self.update_message(self.message)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        if self.is_tty:
            sys.stdout.write("\r" + " " * 120 + "\r")
            sys.stdout.flush()
        elif self.total and self._last_plain != (self.completed or self.total, self.total, self.message):
            print(format_conversion_progress(
                self.completed or self.total, self.total, self.message, self._elapsed(), tty=False
            ))

    def __enter__(self):
        self.start_time = time.time()
        self.stop_event.clear()
        if not self.is_tty:
            print(f"  ▶ {self.message}...")
        else:
            self._render_tty()
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ---------------------------------------------------------------------------
# Image Captions from Your Own AI Server (OpenAI-compatible API)
# ---------------------------------------------------------------------------

SERVER_EXAMPLES = (
    ("http://localhost:11434/v1", "Ollama"),
    ("http://localhost:8000/v1", "oMLX"),
)


def _api_base(url: str) -> str:
    base = url.strip().rstrip("/")
    for suffix in ("/chat/completions", "/models"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def list_server_models(url: str, timeout: float = 5.0) -> List[str]:
    """Ask an OpenAI-compatible server for its models (GET <url>/models). Raises on connection errors."""
    req = urllib.request.Request(f"{_api_base(url)}/models", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data", []) if isinstance(data, dict) else data
    models = []
    for item in items or []:
        model_id = item.get("id") if isinstance(item, dict) else item
        if model_id and model_id not in models:
            models.append(str(model_id))
    return models


def pick_server_model(models: List[str], interactive: bool) -> Optional[str]:
    """Use the only model, or let the user pick one from a numbered list (interactive only)."""
    if not models:
        return None
    if len(models) == 1:
        return models[0]
    if not interactive:
        return None
    choice = prompt_choice_custom("Choose the model to use for captions:", models, default_idx=1)
    return models[choice - 1]


def query_local_vlm(image_path: Path, url: str, model: str, max_words: int = 5) -> str:
    """Send one image to an OpenAI-compatible server for a short caption."""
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

        req = urllib.request.Request(
            f"{_api_base(url)}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            caption = data["choices"][0]["message"]["content"].strip()
            caption = re.sub(r'["\[\]\n\r]', '', caption).strip()
            words = caption.split()
            if len(words) > max_words:
                caption = " ".join(words[:max_words])
            return caption or "RPG Illustration"
    except Exception as e:
        print(f"\n  ⚠️ AI server caption warning ({e}). Using standard alt-text.", file=sys.stderr)
        return "RPG Illustration"


# ---------------------------------------------------------------------------
# Converter & Pipeline Options Builder
# ---------------------------------------------------------------------------

def caption_prompt(words: int) -> str:
    return f"Describe this RPG art or map in {words} words or less."


def build_converter(args: argparse.Namespace, pipeline: str) -> DocumentConverter:
    """Construct a DocumentConverter for one pipeline: "modular", "granite-v2" or "granite-v2-2b"."""
    captions_builtin = not args.no_images and args.vlm == "smolvlm"
    install_model_download_filter()

    if pipeline in VLM_PIPELINES:
        vlm_opts = VlmPipelineOptions()

        use_mlx = args.device in ("mps", "auto") and is_mlx_available()

        # Granite Docling v2 (DocLang) via Docling's preset; MLX on Apple Silicon, Transformers otherwise
        vlm_opts.vlm_options = VlmConvertOptions.from_preset(
            VLM_PRESETS[pipeline],
            engine_options=MlxVlmEngineOptions() if use_mlx else TransformersVlmEngineOptions(),
        )

        vlm_opts.accelerator_options = AcceleratorOptions(
            device=args.device,
            num_threads=args.threads
        )
        vlm_opts.generate_picture_images = not args.no_images
        vlm_opts.images_scale = args.scale

        # Built-in captions (SmolVLM) run as a picture enrichment step after each page
        vlm_opts.do_picture_description = captions_builtin
        if captions_builtin:
            vlm_opts.picture_description_options.prompt = caption_prompt(args.vlm_words)

        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=VlmPipeline,
                    pipeline_options=vlm_opts,
                )
            }
        )

    # Digital PDFs: Docling layout + TableFormer, reading the PDF's own text (no OCR)
    opts = PdfPipelineOptions()

    opts.generate_picture_images = not args.no_images
    opts.images_scale = args.scale
    opts.do_ocr = False

    opts.do_picture_description = captions_builtin
    if captions_builtin:
        opts.picture_description_options.prompt = caption_prompt(args.vlm_words)

    if args.table_mode == "none":
        opts.do_table_structure = False
    else:
        opts.do_table_structure = True
        table_mode = TableFormerMode.ACCURATE if args.table_mode == "accurate" else TableFormerMode.FAST
        opts.table_structure_options = TableStructureOptions(mode=table_mode)
    opts.generate_table_images = args.table_images

    # Always enable the heading-hierarchy stage in the pipeline; it is switched on or off per
    # document (auto / --headings / --no-headings) by set_heading_mode(), so mixed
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

def find_input_pdfs(input_dir: Path, file_arg: Optional[str] = None) -> List[Path]:
    """The PDFs to convert: --file if given, otherwise every PDF in _input/."""
    if file_arg:
        target = input_dir / file_arg if not Path(file_arg).is_absolute() else Path(file_arg)
        return [target]
    return sorted(list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF")))


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


PIPELINE_WIZARD_CHOICES = {
    1: PIPELINE_AUTO,
    2: "modular",
    3: "granite-v2",
    4: "granite-v2-2b",
}
PIPELINE_WIZARD_DEFAULTS = {value: idx for idx, value in PIPELINE_WIZARD_CHOICES.items()}


def ask_pipeline(current: str = PIPELINE_AUTO) -> str:
    """Ask which conversion pipeline to use (Advanced Setup)."""
    default_idx = PIPELINE_WIZARD_DEFAULTS.get(current, 1)
    choice = prompt_choice_custom(
        "Pipeline:",
        [
            "Auto (detect each PDF)",
            "Digital (Docling Layout & Tables)",
            "Granite Docling v2 (500M)",
            "Granite Docling v2 (2B), Rough scan",
        ],
        default_idx=default_idx,
        prompt_label=f"Choice [DEFAULT={default_idx}]: "
    )
    return PIPELINE_WIZARD_CHOICES[choice]


def ask_scan_quality(hardware_kind: str) -> str:
    """Ask Standard vs Rough scan for scanned PDFs (warns before Rough scan on CPU-only computers)."""
    choice = prompt_choice_custom(
        "Scanned PDF detected. Choose a scan setting:",
        [
            "Standard (faster)",
            "Rough scan (slower, more accurate)",
        ],
        default_idx=1,
        prompt_label="Choice [DEFAULT=1]: "
    )
    if choice == 1:
        return SCAN_STANDARD
    if hardware_kind == HW_CPU:
        print("  ⚠️ This computer has no GPU, so Rough scan will be very slow (it can take minutes per page).")
        if not prompt_yn("   ↳ Use Rough scan anyway?", default_yes=False):
            return SCAN_STANDARD
    if not is_model_installed(get_model("granite-v2-2b")):
        print("  ℹ️  Rough scan needs Granite Docling v2 (2B), up to 6 GB. It downloads before the conversion starts.")
    return SCAN_ROUGH


def ask_caption_server(args: argparse.Namespace) -> bool:
    """Ask for the AI server address, check it responds and pick its model. False if the user gives up."""
    print("   ↳ The model must be able to read images (a vision model).")
    print("   ↳ Examples: " + ", ".join(f"{url} ({name})" for url, name in SERVER_EXAMPLES))
    while True:
        url = prompt_text("AI server address", "", prompt_prefix="   ↳")
        if not url:
            if not prompt_yn("   ↳ No address given. Try again?", default_yes=True):
                return False
            continue
        try:
            models = list_server_models(url)
        except Exception as e:
            print(f"  ⚠️ Couldn't reach {url} ({e}).")
            if not prompt_yn("   ↳ Try a different address?", default_yes=True):
                return False
            continue
        if not models:
            print(f"  ⚠️ {url} responded but lists no models.")
            if not prompt_yn("   ↳ Try a different address?", default_yes=True):
                return False
            continue
        model = pick_server_model(models, interactive=True)
        print(f"  ✔ Server responded. Using model: {model}")
        args.vlm_url = url
        args.vlm_model = model
        return True


def print_summary(args: argparse.Namespace, plan: List[Tuple[Path, str]], output_dir: Path) -> None:
    """Print the before-you-start summary: files, detected type, captions, images, output."""
    if args.no_images:
        captions = "Off (images not kept)"
    elif args.vlm == "smolvlm":
        captions = "On (built-in SmolVLM)"
    elif args.vlm == "local":
        captions = f"On (your AI server: {args.vlm_model} at {args.vlm_url})"
    else:
        captions = "Off"
    print("\n------------------------------------------------------------")
    print("-- Ready to Convert")
    print("------------------------------------------------------------")
    for pdf_path, pipeline in plan:
        pdf_type = detect_pdf_type(pdf_path)
        type_label = "Scanned" if pdf_type == PDF_SCANNED else "Digital"
        print(f"  File        : {pdf_path.name}")
        print(f"  Type        : {type_label}")
        chosen = getattr(args, "pipeline", PIPELINE_AUTO)
        if chosen == PIPELINE_AUTO:
            print("  Pipeline    : auto (detect each PDF)")
        else:
            print(f"  Pipeline    : {pipeline} ({get_pipeline_label(pipeline)})")
        print(f"  Output      : {display_path(output_dir / pdf_path.stem)}/")
    print(f"  Captions    : {captions}")
    print(f"  Keep images : {'No' if args.no_images else 'Yes'}")
    if getattr(args, "pages", None):
        print(f"  Pages       : {args.pages}")


def existing_outputs(plan: List[Tuple[Path, str]], output_dir: Path) -> List[Path]:
    return [output_dir / p.stem for p, _ in plan if (output_dir / p.stem).exists()]


def plan_conversions(pdf_files: List[Path], args: argparse.Namespace, detected: Optional[Dict[Path, str]] = None) -> List[Tuple[Path, str]]:
    """Pick the pipeline for each PDF: --pipeline when set, otherwise from the detected PDF type."""
    plan = []
    for pdf in pdf_files:
        if args.pipeline != PIPELINE_AUTO:
            plan.append((pdf, args.pipeline))
            continue
        pdf_type = detected.get(pdf) if detected else None
        if pdf_type is None:
            pdf_type = detect_pdf_type(pdf)
        plan.append((pdf, pipeline_for(pdf_type, getattr(args, "scan_quality", SCAN_STANDARD))))
    return plan


def run_interactive_wizard(args: argparse.Namespace, input_dir: Path, output_dir: Path, hardware_kind: str) -> Tuple[argparse.Namespace, List[Tuple[Path, str]]]:
    """Walk the user through the setup prompts. Returns the settings and the per-PDF plan."""
    print("=" * 60)
    print("             RPG2MD - Interactive Setup Wizard              ")
    print("=" * 60)

    presets_dir = get_presets_dir()
    available_presets = list_presets(presets_dir)
    preset_loaded = False

    # 1. Saved presets (only asked when the user has saved some)
    if available_presets:
        options = ["No, choose settings now"]
        for p in available_presets:
            desc = read_preset_description(p)
            options.append(f"{p.stem}" + (f" - {desc}" if desc else ""))
        p_choice = prompt_choice_custom("Use a saved preset?", options, default_idx=1)
        if p_choice > 1:
            chosen = available_presets[p_choice - 2]
            args = load_preset_file(chosen, args)
            preset_loaded = True
            print(f"\n✔ Loaded preset '{chosen.stem}'.")

    is_advanced = False
    if not preset_loaded:
        mode_choice = prompt_choice_custom(
            "Select Wizard Mode:",
            [
                "Standard Setup (Essential settings)",
                "Advanced Setup (More granular control)"
            ],
            default_idx=1,
            prompt_label="Choice [DEFAULT=1]: "
        )
        is_advanced = (mode_choice == 2)

    # 2. Find the PDFs and detect their type
    pdf_files = find_input_pdfs(input_dir, args.file)
    while not pdf_files:
        print(f"\nNo PDF files found in '{input_dir.name}/'. Place PDFs there first.")
        if not prompt_yn("Check again?", default_yes=True):
            sys.exit(0)
        pdf_files = find_input_pdfs(input_dir, args.file)
    missing = [p for p in pdf_files if not p.exists()]
    if missing:
        print(f"Error: Specified file not found: {missing[0]}", file=sys.stderr)
        sys.exit(1)

    # Advanced Setup: pick the pipeline before detection so a forced choice skips the scan question
    if is_advanced and not preset_loaded:
        args.pipeline = ask_pipeline(getattr(args, "pipeline", PIPELINE_AUTO))

    detected: Dict[Path, str] = {}
    if args.pipeline == PIPELINE_AUTO:
        print(f"\nChecking {len(pdf_files)} PDF{'s' if len(pdf_files) != 1 else ''} in {input_dir.name}/...")
        for pdf in pdf_files:
            detected[pdf] = detect_pdf_type(pdf)
            print(f"  • {pdf.name}: {'Scanned' if detected[pdf] == PDF_SCANNED else 'Digital'}")

    # 3. Scanned PDFs: Standard or Rough scan (Auto only; a chosen pipeline already decides the model)
    if (
        args.pipeline == PIPELINE_AUTO
        and PDF_SCANNED in detected.values()
        and not (preset_loaded and getattr(args, "scan_quality", None))
    ):
        args.scan_quality = ask_scan_quality(hardware_kind)

    if not preset_loaded:
        # 4. Captions
        caption_choice = prompt_choice_custom(
            "Write a caption for each image?",
            [
                "Yes, built-in (SmolVLM-256M)",
                "Use my own AI server (OpenAI-compatible)",
                "No"
            ],
            default_idx=1,
            prompt_label="Choice [DEFAULT=1]: "
        )
        if caption_choice == 1:
            args.vlm = "smolvlm"
        elif caption_choice == 2:
            args.vlm = "local"
            if not ask_caption_server(args):
                print("  ↳ Using built-in captions (SmolVLM-256M) instead.")
                args.vlm = "smolvlm"
        else:
            args.vlm = "none"

        # 5. Advanced Settings
        if is_advanced:
            print("\n------------------------------------------------------------")
            print("-- Advanced Settings")
            print("------------------------------------------------------------")

            args.no_images = not prompt_yn("\nKeep images?", default_yes=True)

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

    # 6. Summary, overwrite (only when output exists), save preset, Enter to start
    plan = plan_conversions(pdf_files, args, detected)
    print_summary(args, plan, output_dir)

    existing = existing_outputs(plan, output_dir)
    if existing:
        names = ", ".join(f"{display_path(p)}/" for p in existing)
        args.overwrite = prompt_yn(f"\nOutput already exists ({names}). Overwrite?", default_yes=False)

    if prompt_yn("\nSave these settings as a preset?", default_yes=False):
        preset_name = prompt_text("Enter Preset Name", "my_preset", prompt_prefix="   ↳")
        preset_desc = prompt_text("Enter Optional Description", "", prompt_prefix="   ↳")
        saved_path = save_preset(preset_name, args, presets_dir, description=preset_desc)
        print(f"  ✔ Preset saved as 'presets/{saved_path.name}'")

    try:
        input("\nPress Enter to start (Ctrl+C to cancel)...")
    except EOFError:
        pass
    print()
    return args, plan


# ---------------------------------------------------------------------------
# Post-Processing: Per-Document Asset Isolation & Image Naming
# ---------------------------------------------------------------------------

def image_number_width(total_images: int) -> int:
    """Digits for the running image number: 3 (001), or more when a book has over 999 images."""
    return max(3, len(str(max(total_images, 1))))


def postprocess_assets_and_links(
    md_path: Path,
    raw_assets_dir: Path,
    target_assets_dir: Path,
    vlm_mode: str,
    vlm_url: Optional[str],
    vlm_model: Optional[str],
    vlm_words: int
) -> int:
    """Move images into _output/<DocName>/_assets/, name them and rewrite the Markdown links.

    Every image name starts with one running number for the whole book, then the heading above
    the image: 001_combat_rules.png, 002_ancient_red_dragon.png. Images before the first heading
    use "img" (001_img.png). Numbers widen past 3 digits when a book has over 999 images.
    """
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
    width = image_number_width(len(raw_images))

    image_counter = 1
    current_heading = "img"

    raw_to_new_name: Dict[str, Tuple[str, str]] = {}

    for line in content.splitlines():
        heading_match = re.match(r'^(#{1,6})\s+(.+)$', line.strip())
        if heading_match:
            current_heading = slugify(heading_match.group(2))

        for img_match in re.finditer(r'!\[(.*?)\]\(([^)]+)\)', line):
            # Match on exact basename to avoid partial matches (e.g. 'img_1.png' vs 'raw_img_10.png')
            raw_img = raw_images_by_name.get(Path(img_match.group(2)).name)
            if raw_img is not None and raw_img.name not in raw_to_new_name:
                clean_name = f"{image_counter:0{width}d}_{current_heading}{raw_img.suffix}"
                raw_to_new_name[raw_img.name] = (clean_name, f"_assets/{clean_name}")
                image_counter += 1

    for idx, raw_img in enumerate(raw_images, 1):
        if raw_img.name in raw_to_new_name:
            clean_name, rel_link = raw_to_new_name[raw_img.name]
        else:
            clean_name = f"{image_counter:0{width}d}_img{raw_img.suffix}"
            rel_link = f"_assets/{clean_name}"
            image_counter += 1

        dest_img_path = target_assets_dir / clean_name
        if raw_img != dest_img_path:
            raw_img.replace(dest_img_path)

        if vlm_mode == "local":
            if sys.stdout.isatty():
                sys.stdout.write(f"\r  ↳ [Image {idx}/{len(raw_images)}] Writing caption for '{clean_name}'...   ")
                sys.stdout.flush()
            alt_text = query_local_vlm(dest_img_path, vlm_url, vlm_model, vlm_words)
        else:
            alt_text = "RPG Illustration"

        old_ref_pattern = re.escape(raw_img.name)
        def _replace_alt(m):
            existing = (m.group(1) or "").strip()
            # Your AI server always supplies a fresh caption; otherwise keep any existing
            # caption (the built-in SmolVLM captions) and only fall back to generic text
            # when the caption is empty.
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


def _parsed_pages_from_conversion(conv_res) -> Dict[int, Any]:
    """Parsed PDF pages still held for the heading-hierarchy stage, keyed by page number."""
    pages = {}
    for page in getattr(conv_res, "pages", []) or []:
        parsed = getattr(page, "parsed_page", None)
        page_no = getattr(page, "page_no", None)
        if parsed is not None and page_no is not None:
            pages[page_no] = parsed
    return pages


def _pdf_path_from_conversion(conv_res) -> Optional[Path]:
    file = getattr(getattr(conv_res, "input", None), "file", None)
    return Path(file) if file else None


def _styles_are_usable(styles: Optional[List[Optional[Any]]]) -> bool:
    if not styles:
        return False
    found = sum(1 for style in styles if style is not None and style.size > 0)
    return found >= max(1, (len(styles) + 1) // 2)


def _refine_converted_heading_levels(document, conv_res, outline) -> None:
    """When bookmarks are missing or flat, rank headings by font size instead of bookmark depth."""
    styles = heading_styles_from_parsed_pages(document, _parsed_pages_from_conversion(conv_res))
    if not _styles_are_usable(styles):
        pdf_path = _pdf_path_from_conversion(conv_res)
        if pdf_path is not None:
            styles = heading_styles_from_pdf(document, pdf_path)
    if refine_heading_levels(document, outline=outline if outline is not None else [], styles=styles):
        _heading_report["refined"] = True


def _patched_heading_hierarchy_call(self, conv_res):
    """HeadingHierarchyModel.__call__ that honours the per-document heading mode."""
    if _heading_mode == HEADING_MODE_OFF:
        conv_res._pdf_outline = None
        return conv_res.document
    outline = getattr(conv_res, "_pdf_outline", None)
    if _heading_mode != HEADING_MODE_FALLBACK:
        document = _original_heading_hierarchy_call(self, conv_res)
        # Auto with bookmarks and --headings share this path. A nested outline stays
        # authoritative; a flat outline is rebuilt from font size, with bookmarks as hints.
        if outline_is_too_shallow(outline):
            _refine_converted_heading_levels(document, conv_res, outline)
        return document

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


# Typical RPG books use at most four Markdown heading depths. A flat bookmark list
# (every entry at the same outline depth) is not a usable hierarchy on its own.
HEADING_OUTPUT_MAX_LEVEL = 4
# Merge heading sizes closer than this fraction of the larger size. 12.3 pt and 14.1 pt
# subsection titles in the same face should share a rank; 33 pt section titles should not.
HEADING_SIZE_TOLERANCE = 0.15
# A bookmarked heading is at least this deep-or-shallower section heading.
BOOKMARK_SECTION_LEVEL = 2


class HeadingVisualStyle:
    """Font size and name of one detected heading, used to rank levels."""

    __slots__ = ("size", "font_name", "bold")

    def __init__(self, size: float, font_name: str = "", bold: Optional[bool] = None):
        self.size = float(size or 0.0)
        self.font_name = font_name or ""
        if bold is None:
            bold, _italic = font_name_style(self.font_name)
        self.bold = bool(bold)


def _outline_entry_level(entry: Any) -> int:
    if isinstance(entry, dict):
        return int(entry.get("level", 0) or 0)
    return int(getattr(entry, "level", 0) or 0)


def _outline_entry_title(entry: Any) -> str:
    if isinstance(entry, dict):
        return str(entry.get("title", "") or "")
    return str(getattr(entry, "title", "") or "")


def _normalize_heading_title(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def outline_is_too_shallow(outline: Optional[List[Any]]) -> bool:
    """True when the PDF outline exists but uses only one depth, so it cannot encode hierarchy."""
    if not outline:
        return False
    levels = {_outline_entry_level(entry) for entry in outline}
    return len(levels) <= 1


def compact_heading_levels(doc: DoclingDocument, max_level: int = HEADING_OUTPUT_MAX_LEVEL) -> None:
    """Close unused heading levels and clamp anything deeper than max_level.

    Levels 1, 5, 6 become 1, 2, 3. After compacting, values above max_level are clamped so
    ordinary output stays in H1-H4.
    """
    headings = [item for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    if not headings:
        return
    used = sorted({h.level for h in headings})
    mapping = {level: index + 1 for index, level in enumerate(used)}
    for heading in headings:
        heading.level = min(mapping[heading.level], max_level)


def _cluster_heading_sizes(sizes: List[float], tolerance: float = HEADING_SIZE_TOLERANCE) -> Dict[float, int]:
    """Map each size to a cluster index, largest cluster first."""
    clusters: Dict[float, int] = {}
    index = 0
    previous: Optional[float] = None
    for size in sorted({s for s in sizes if s > 0}, reverse=True):
        if previous is not None and (previous - size) > tolerance * previous:
            index += 1
        clusters[size] = index
        previous = size
    return clusters


def _rank_heading_styles(styles: List[Optional[HeadingVisualStyle]]) -> List[Optional[int]]:
    """Rank heading styles: larger type first, then bold over regular. Returns 1-based ranks."""
    present = [style for style in styles if style is not None and style.size > 0]
    if not present:
        return [None] * len(styles)
    clusters = _cluster_heading_sizes([style.size for style in present])
    keys = []
    for style in styles:
        if style is None or style.size <= 0:
            keys.append(None)
            continue
        keys.append((clusters[style.size], 0 if style.bold else 1))
    ranked_keys = {key: rank for rank, key in enumerate(sorted({k for k in keys if k is not None}), start=1)}
    return [ranked_keys[key] if key is not None else None for key in keys]


def _bookmarked_heading_indexes(headings: List[SectionHeaderItem], outline: Optional[List[Any]]) -> set:
    """Indexes of headings whose titles match a bookmark, in document order."""
    titles = {_normalize_heading_title(_outline_entry_title(entry)) for entry in (outline or [])}
    titles.discard("")
    matched = set()
    used_titles = set()
    for index, heading in enumerate(headings):
        title = _normalize_heading_title(heading.text)
        if title in titles and title not in used_titles:
            matched.add(index)
            used_titles.add(title)
        elif title in titles:
            matched.add(index)
    return matched


def _limit_heading_deepening(levels: List[int]) -> List[int]:
    """Keep a heading from jumping more than one level deeper than the heading before it."""
    repaired: List[int] = []
    previous = 0
    for level in levels:
        if previous and level > previous + 1:
            level = previous + 1
        repaired.append(level)
        previous = level
    return repaired


def refine_heading_levels(
    doc: DoclingDocument,
    outline: Optional[List[Any]] = None,
    styles: Optional[List[Optional[HeadingVisualStyle]]] = None,
) -> bool:
    """Rebuild heading levels when bookmarks are missing or too shallow to encode hierarchy.

    Nested outlines are left unchanged. A flat outline, or an empty outline with font styles,
    is ranked by font size and weight. Bookmarked headings are treated as at least section-level
    (H2 or shallower). Unbookmarked headings take the rank of their font relative to the rest.
    Returns True when levels were rewritten.
    """
    if outline is None:
        return False
    nested = bool(outline) and not outline_is_too_shallow(outline)
    if nested:
        return False
    if not outline and not styles:
        return False

    headings = [item for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    if not headings:
        return False
    if styles is None:
        styles = [None] * len(headings)
    if len(styles) < len(headings):
        styles = list(styles) + [None] * (len(headings) - len(styles))

    ranks = _rank_heading_styles(styles)
    if all(rank is None for rank in ranks):
        compact_heading_levels(doc)
        return True

    bookmarked = _bookmarked_heading_indexes(headings, outline) if outline else set()
    new_levels: List[int] = []
    last_rank = 1
    for index, rank in enumerate(ranks):
        level = rank if rank is not None else last_rank
        last_rank = level
        if index in bookmarked:
            level = min(level, BOOKMARK_SECTION_LEVEL)
        new_levels.append(max(1, level))

    new_levels = _limit_heading_deepening(new_levels)
    for heading, level in zip(headings, new_levels):
        heading.level = level
    compact_heading_levels(doc)
    # Compacting can reopen a consecutive jump (1,3 -> 1,2 already compact). Repair again.
    repaired = _limit_heading_deepening([h.level for h in headings])
    for heading, level in zip(headings, repaired):
        heading.level = min(level, HEADING_OUTPUT_MAX_LEVEL)
    return True


def heading_styles_from_parsed_pages(
    doc: DoclingDocument,
    parsed_pages: Optional[Dict[int, Any]],
) -> List[Optional[HeadingVisualStyle]]:
    """Read font size and name for each section heading from Docling parsed page lines."""
    headings = [item for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    if not parsed_pages:
        return [None] * len(headings)

    styles: List[Optional[HeadingVisualStyle]] = []
    for heading in headings:
        styles.append(_heading_style_from_parsed_pages(heading, doc, parsed_pages))
    return styles


def _heading_style_from_parsed_pages(
    heading: SectionHeaderItem,
    doc: DoclingDocument,
    parsed_pages: Dict[int, Any],
) -> Optional[HeadingVisualStyle]:
    if not heading.prov:
        return None
    prov = heading.prov[0]
    parsed = parsed_pages.get(prov.page_no)
    if parsed is None:
        return None
    page = doc.pages.get(prov.page_no) if getattr(doc, "pages", None) else None
    page_height = None
    if page is not None and getattr(page, "size", None) is not None:
        page_height = page.size.height
    elif getattr(parsed, "dimension", None) is not None:
        page_height = parsed.dimension.height
    if not page_height:
        return None
    try:
        hbox = prov.bbox.to_top_left_origin(page_height)
    except Exception:
        return None

    sizes: List[float] = []
    fonts: List[str] = []
    for cell in getattr(parsed, "textline_cells", []) or []:
        text = (getattr(cell, "text", None) or "").strip()
        if not text:
            continue
        try:
            cbox = cell.rect.to_bounding_box().to_top_left_origin(page_height)
        except Exception:
            continue
        if not hbox.overlaps(cbox):
            continue
        height = abs(getattr(cbox, "b", 0) - getattr(cbox, "t", 0))
        if height <= 0:
            rect = getattr(cell, "rect", None)
            height = abs(getattr(rect, "r_y2", 0) - getattr(rect, "r_y0", 0))
        if height > 0:
            sizes.append(height)
        font_name = getattr(cell, "font_name", "") or ""
        if font_name:
            fonts.append(font_name)
    if not sizes:
        return None
    sizes.sort()
    size = sizes[len(sizes) // 2]
    font_name = fonts[0] if fonts else ""
    return HeadingVisualStyle(size=size, font_name=font_name)


def _extract_pdf_heading_lines(
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Read line text, font size, font name and BOTTOMLEFT boxes from a digital PDF."""
    from docling_parse.pdf_parser import ContentConfig, ContentLevel, DoclingPdfParser

    start, end = page_range or (1, 9223372036854775807)
    parser = DoclingPdfParser(loglevel="fatal")
    pdf_doc = parser.load(
        str(pdf_path),
        content_config=ContentConfig(
            char_cells_content_level=ContentLevel.SKIP,
            word_cells_content_level=ContentLevel.SKIP,
            line_cells_content_level=ContentLevel.COMPUTE_AND_MATERIALIZE,
            shapes_content_level=ContentLevel.SKIP,
            bitmaps_content_level=ContentLevel.SKIP,
            include_bitmap_bytes=False,
        ),
    )
    try:
        last = min(end, pdf_doc.number_of_pages())
        pages: Dict[int, Dict[str, Any]] = {}
        for page_no in range(max(1, start), last + 1):
            page = pdf_doc.get_page(page_no)
            height = 0.0
            dimension = getattr(page, "dimension", None)
            if dimension is not None:
                height = float(getattr(dimension, "height", 0.0) or 0.0)
            lines = []
            for cell in getattr(page, "textline_cells", []) or []:
                text = (getattr(cell, "text", None) or "").strip()
                if not text:
                    continue
                box = None
                size = 0.0
                try:
                    bb = cell.rect.to_bounding_box()
                    box = (
                        min(float(bb.l), float(bb.r)),
                        min(float(bb.b), float(bb.t)),
                        max(float(bb.l), float(bb.r)),
                        max(float(bb.b), float(bb.t)),
                    )
                    size = abs(box[3] - box[1])
                except Exception:
                    rect = getattr(cell, "rect", None)
                    size = abs(getattr(rect, "r_y2", 0.0) - getattr(rect, "r_y0", 0.0))
                lines.append({
                    "text": text,
                    "size": size,
                    "font_name": getattr(cell, "font_name", "") or "",
                    "box": box,
                })
            pages[page_no] = {"lines": lines, "height": height}
        return pages
    finally:
        unload = getattr(pdf_doc, "unload", None)
        if callable(unload):
            unload()


def heading_styles_from_pdf(
    doc: DoclingDocument,
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]] = None,
) -> List[Optional[HeadingVisualStyle]]:
    """Match each section heading to a PDF text line and read its font size and name.

    Granite Docling items are matched the same way as the bold/italic pass: provenance page
    and box first, then heading text on that page. Used when parsed layout pages are gone
    or were never produced (Granite Docling v2).
    """
    headings = [item for item, _ in doc.iterate_items() if isinstance(item, SectionHeaderItem)]
    if not headings:
        return []
    try:
        pages = _extract_pdf_heading_lines(Path(pdf_path), page_range)
    except Exception:
        return [None] * len(headings)
    heights = {page_no: float(data.get("height") or 0.0) for page_no, data in pages.items()}
    styles: List[Optional[HeadingVisualStyle]] = []
    for heading in headings:
        styles.append(_heading_style_from_pdf_lines(heading, doc, pages, heights))
    return styles


def _heading_style_from_pdf_lines(
    heading: SectionHeaderItem,
    doc: DoclingDocument,
    pages: Dict[int, Dict[str, Any]],
    heights: Dict[int, float],
) -> Optional[HeadingVisualStyle]:
    page_nos, region = _item_search_region(heading, doc, heights)
    search_pages = page_nos or sorted(pages)
    wanted = _normalize_heading_title(heading.text)
    best = None
    best_score = -1.0
    for page_no in search_pages:
        data = pages.get(page_no) or {}
        for line in data.get("lines") or []:
            score = 0.0
            line_title = _normalize_heading_title(line.get("text", ""))
            if wanted and line_title == wanted:
                score += 2.0
            elif wanted and line_title and (wanted in line_title or line_title in wanted):
                score += 1.0
            box = line.get("box")
            if region is not None and box is not None:
                overlap, _distance = _region_overlap_score(box, region)
                if overlap > 0:
                    score += 1.5
            if score > best_score and line.get("size", 0) > 0:
                best_score = score
                best = line
        if best is not None and best_score >= 2.0:
            break
    if best is None or best_score < 1.0:
        return None
    return HeadingVisualStyle(size=float(best["size"]), font_name=best.get("font_name") or "")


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
        elif _heading_report.get("method") == "vlm":
            notes.append("No usable heading numbering: using the heading levels Granite Docling read from the page")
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
    - Replaces runs of unmapped glyphs (U+FFFD, e.g. dot leaders) with a space and removes
      stray control characters.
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
    content = "".join(cleaned)

    # Glyphs the PDF font never mapped to text (often table-of-contents dot leaders) come
    # out as runs of U+FFFD, mixed with stray control characters. Collapse each run to a
    # single space and drop any remaining control characters (tabs and newlines are kept).
    content = re.sub(r"[ \t]*[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]*(?:\ufffd[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]*)+[ \t]*", " ", content)
    content = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", content)
    return content


# ---------------------------------------------------------------------------
# Store Watermark Removal
# ---------------------------------------------------------------------------

# Share of the page height, at the top and at the bottom, checked for repeated lines.
WATERMARK_EDGE_FRACTION = 0.08
# A line is a watermark when it appears in the edge strips of at least half the pages...
WATERMARK_MIN_SHARE = 0.5
# ...and on at least this many pages.
WATERMARK_MIN_PAGES = 3

# Lines that are only a page number, e.g. "12", "- 12 -", "Page 12", "12 / 195", "iv".
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^[\s\-–—|\[\]().]*(?:page\s*)?(?:\d+|[ivxlcdm]+)"
    r"(?:\s*(?:/|of)\s*\d+)?[\s\-–—|\[\]().]*$",
    re.IGNORECASE,
)
_FENCE_RE = re.compile(r"^\s{0,3}(" + chr(96) * 3 + r"|~~~)")


def _normalize_ws(text: str) -> str:
    return " ".join((text or "").split())


def _edge_strip_lines(textpage, box: Tuple[float, float, float, float]) -> List[str]:
    """Lines of horizontal text whose characters sit inside box (left, bottom, right, top).

    Built character by character so rotated text (side tabs such as a vertical chapter name)
    is left out, and a line that runs past the strip is cut at the strip's edge.
    """
    import math
    import pypdfium2.raw as pdfium_c

    left, bottom, right, top = box
    lines: List[List[str]] = []
    current: Optional[List[str]] = None
    for k in range(textpage.count_chars()):
        ch = textpage.get_text_range(k, 1)
        if ch in ("\r", "\n"):
            current = None
            continue
        x0, y0, x1, y1 = textpage.get_charbox(k, loose=True)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        angle = pdfium_c.FPDFText_GetCharAngle(textpage.raw, k)
        rotated = min(abs(angle), abs(angle - 2 * math.pi)) > 0.1
        if rotated or not (left <= cx <= right and bottom <= cy <= top):
            current = None
            continue
        if current is None:
            current = []
            lines.append(current)
        current.append(ch)
    return [s for s in (_normalize_ws("".join(chars)) for chars in lines) if s]


def read_page_edge_lines(pdf_path: Path) -> List[List[str]]:
    """The text lines in the top and bottom edge strips of every page (one list per page)."""
    import pypdfium2

    doc = pypdfium2.PdfDocument(str(pdf_path))
    try:
        pages: List[List[str]] = []
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                width, height = page.get_size()
                textpage = page.get_textpage()
                try:
                    strip = height * WATERMARK_EDGE_FRACTION
                    lines = _edge_strip_lines(textpage, (0, 0, width, strip))
                    lines += _edge_strip_lines(textpage, (0, height - strip, width, height))
                finally:
                    textpage.close()
            finally:
                page.close()
            pages.append(lines)
        return pages
    finally:
        doc.close()


def find_watermark_lines(page_edge_lines: List[List[str]]) -> List[str]:
    """Lines repeated exactly in the edge strips of at least half the pages (and 3+ pages).

    Lines that are only a page number are ignored. Lines that differ from page to page only by
    a page number (running headers such as "38 PROWLERS PARAGONS") never repeat exactly, so
    they are not picked up.
    """
    total = len(page_edge_lines)
    if total < WATERMARK_MIN_PAGES:
        return []
    counts: Dict[str, int] = {}
    for lines in page_edge_lines:
        for line in {_normalize_ws(l) for l in lines}:
            if not line or _PAGE_NUMBER_LINE_RE.match(line):
                continue
            counts[line] = counts.get(line, 0) + 1
    needed = max(WATERMARK_MIN_PAGES, (total + 1) // 2)
    found = [line for line, n in counts.items() if n >= needed]
    found.sort(key=lambda line: (-counts[line], line))
    return found


def detect_store_watermarks(pdf_path: Path) -> List[str]:
    """Find store watermarks (e.g. "Name (Order #12345)") stamped on the page edges. Never raises."""
    try:
        return find_watermark_lines(read_page_edge_lines(pdf_path))
    except Exception:
        return []


def _table_row_is_only(line: str, watermarks: set) -> Optional[str]:
    """If a Markdown table row's only non-empty cell is a watermark, return that watermark."""
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|") and len(s) > 1):
        return None
    cells = [_normalize_ws(c.replace("\\|", "|")) for c in re.split(r"(?<!\\)\|", s[1:-1])]
    filled = [c for c in cells if c]
    if len(filled) == 1 and filled[0] in watermarks:
        return filled[0]
    return None


def remove_watermark_lines(content: str, watermarks: List[str]) -> Tuple[str, Dict[str, int]]:
    """Remove Markdown lines (or whole table rows) whose text is exactly a watermark line.

    Partial matches inside other text are kept, and fenced code blocks are left alone.
    Extra blank lines left behind by a removal are collapsed; blank lines elsewhere are
    untouched. Returns (new content, removals per watermark).
    """
    removed: Dict[str, int] = {}
    targets = {_normalize_ws(w) for w in watermarks if _normalize_ws(w)}
    if not targets or not content:
        return content, removed
    lines = content.split("\n")
    keep = [True] * len(lines)
    in_fence = False
    for i, line in enumerate(lines):
        body = line.rstrip("\r")
        if _FENCE_RE.match(body):
            in_fence = not in_fence
            continue
        hit = None
        if not in_fence:
            text = _normalize_ws(body)
            if text in targets:
                hit = text
            elif body.lstrip().startswith("|"):
                hit = _table_row_is_only(body, targets)
        if hit is not None:
            keep[i] = False
            removed[hit] = removed.get(hit, 0) + 1
    if not removed:
        return content, removed

    def blank(i: int) -> bool:
        return keep[i] and not lines[i].strip()

    last = len(lines) - 1  # content ending in "\n" splits to a final "" element
    i = 0
    while i < len(lines):
        if keep[i]:
            i += 1
            continue
        j = i
        while j < len(lines) and not keep[j]:
            j += 1
        prev = i - 1
        while prev >= 0 and not keep[prev]:
            prev -= 1
        if j >= len(lines) or (j == last and lines[j] == ""):
            # Removed at the end: drop blank lines just before it.
            k = prev
            while k >= 0 and blank(k):
                keep[k] = False
                k -= 1
        elif prev < 0:
            # Removed at the start: drop blank lines just after it.
            k = j
            while k < len(lines) and blank(k):
                keep[k] = False
                k += 1
        elif blank(prev) and blank(j):
            # Blank lines on both sides now meet: keep one of them.
            keep[j] = False
        i = j
    return "\n".join(line for line, k in zip(lines, keep) if k), removed


def _text_object_text(obj, textpage) -> str:
    """The text of one PDF text object (read as UTF-16LE through PDFium)."""
    import ctypes
    import pypdfium2.raw as pdfium_c

    n = pdfium_c.FPDFTextObj_GetText(obj.raw, textpage.raw, None, 0)
    if n <= 2:
        return ""
    buf = (ctypes.c_ushort * (n // 2 + 1))()
    pdfium_c.FPDFTextObj_GetText(obj.raw, textpage.raw, buf, n)
    return bytes(buf)[:n - 2].decode("utf-16-le", "replace")


def _find_watermark_objects(page, watermarks: set) -> List[Any]:
    """Top-level text objects on a page whose text is exactly a watermark and that sit wholly
    inside the top or bottom edge strip."""
    import pypdfium2.raw as pdfium_c

    width, height = page.get_size()
    strip = height * WATERMARK_EDGE_FRACTION
    found: List[Any] = []
    textpage = page.get_textpage()
    try:
        for obj in page.get_objects(max_depth=1):
            if obj.level != 0 or obj.type != pdfium_c.FPDF_PAGEOBJ_TEXT:
                continue
            if _normalize_ws(_text_object_text(obj, textpage)) not in watermarks:
                continue
            _, bottom, _, top = obj.get_bounds()
            if top <= strip or bottom >= height - strip:
                found.append(obj)
    finally:
        textpage.close()
    return found


def make_pdf_without_watermark_objects(
    pdf_path: Path, watermarks: List[str], dest: Path
) -> Dict[str, int]:
    """Write a copy of the PDF to dest with the watermark text objects removed from every page.

    The original PDF is only read. Returns the number of pages each watermark was removed from
    (empty if nothing was removed), plus the bounds of the removed objects per page (1-based).
    Raises on failure; callers fall back to the original PDF and text-only removal.
    """
    import pypdfium2

    targets = {_normalize_ws(w) for w in watermarks if _normalize_ws(w)}
    pages_per_watermark: Dict[str, int] = {}
    boxes_by_page: Dict[int, List[Tuple[float, float, float, float]]] = {}
    if not targets:
        return pages_per_watermark, boxes_by_page
    doc = pypdfium2.PdfDocument(str(pdf_path))
    try:
        for idx in range(len(doc)):
            page = doc[idx]
            try:
                victims = _find_watermark_objects(page, targets)
                if not victims:
                    continue
                textpage = page.get_textpage()
                try:
                    labels = [_normalize_ws(_text_object_text(o, textpage)) for o in victims]
                finally:
                    textpage.close()
                bounds = [tuple(o.get_bounds()) for o in victims]
                for obj in victims:
                    page.remove_obj(obj)
                    try:
                        obj.close()
                    except Exception:
                        pass
                page.gen_content()
                boxes_by_page[idx + 1] = bounds
                for label in set(labels):
                    pages_per_watermark[label] = pages_per_watermark.get(label, 0) + 1
            finally:
                page.close()
        if pages_per_watermark:
            doc.save(str(dest))
    finally:
        doc.close()
    return pages_per_watermark, boxes_by_page


def _image_hash(image) -> str:
    import hashlib
    return hashlib.md5(image.convert("RGB").tobytes()).hexdigest()


def clean_watermarks_from_images(
    doc: Any,
    raw_assets_dir: Path,
    cleaned_pdf: Path,
    boxes_by_page: Dict[int, List[Tuple[float, float, float, float]]],
) -> int:
    """Repaint the watermark area of saved picture crops from the cleaned PDF copy.

    Docling converts the original PDF, so its layout and text stay exactly as before. Each
    saved picture is matched to Docling's picture item by content, which gives its page and
    position. Where a removed watermark overlaps the picture, only that small area is copied
    from the same spot of the cleaned page, so the rest of the image is untouched.
    Returns the number of images changed. Never raises.
    """
    changed = 0
    try:
        from urllib.parse import unquote
        from PIL import Image
        import pypdfium2

        if not boxes_by_page or not raw_assets_dir.exists():
            return 0
        files = [f for f in raw_assets_dir.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
        if not files:
            return 0
        by_hash: Dict[str, List[Path]] = {}
        for f in files:
            with Image.open(f) as im:
                by_hash.setdefault(_image_hash(im), []).append(f)

        jobs: Dict[Path, Tuple[int, Tuple[float, float, float, float]]] = {}
        for pic in getattr(doc, "pictures", []):
            try:
                im = pic.get_image(doc)
                if im is None or not pic.prov:
                    continue
                matches = by_hash.get(_image_hash(im))
                if not matches:
                    continue
                prov = pic.prov[0]
                bbox = prov.bbox.to_bottom_left_origin(doc.pages[prov.page_no].size.height) \
                    if hasattr(prov.bbox, "to_bottom_left_origin") and prov.page_no in doc.pages else prov.bbox
                for f in matches:
                    jobs[f] = (prov.page_no, (bbox.l, bbox.b, bbox.r, bbox.t))
            except Exception:
                continue

        pad = 1.5  # points of margin around the watermark text
        cleaned = pypdfium2.PdfDocument(str(cleaned_pdf))
        renders: Dict[int, Any] = {}
        try:
            for f, (page_no, (bl, bb, br, bt)) in jobs.items():
                boxes = boxes_by_page.get(page_no)
                if not boxes or br <= bl or bt <= bb:
                    continue
                overlapping = [bx for bx in boxes if br > bx[0] and bl < bx[2] and bt > bx[1] and bb < bx[3]]
                if not overlapping:
                    continue
                if page_no not in renders:
                    page = cleaned[page_no - 1]
                    try:
                        renders[page_no] = (page.render(scale=3.0).to_pil().convert("RGB"), page.get_size()[1])
                    finally:
                        page.close()
                render, page_height = renders[page_no]
                with Image.open(f) as src_im:
                    fmt = src_im.format
                    target = src_im.convert("RGBA" if "A" in src_im.getbands() else "RGB")
                width, height = target.size
                sx = width / (br - bl)
                sy = height / (bt - bb)
                for wl, wbnd, wr, wt in overlapping:
                    x0 = max(0, int((wl - pad - bl) * sx))
                    x1 = min(width, int((wr + pad - bl) * sx) + 1)
                    y0 = max(0, int((bt - (wt + pad)) * sy))
                    y1 = min(height, int((bt - (wbnd - pad)) * sy) + 1)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    # Same spot on the cleaned page, in render pixels (3 px per point).
                    px0 = bl + x0 / sx
                    px1 = bl + x1 / sx
                    py_top = bt - y0 / sy
                    py_bottom = bt - y1 / sy
                    piece = render.crop((
                        round(px0 * 3.0), round((page_height - py_top) * 3.0),
                        round(px1 * 3.0), round((page_height - py_bottom) * 3.0),
                    )).resize((x1 - x0, y1 - y0))
                    if target.mode == "RGBA":
                        piece = piece.convert("RGBA")
                    target.paste(piece, (x0, y0))
                target.save(f, format=fmt)
                changed += 1
        finally:
            cleaned.close()
    except Exception:
        return changed
    return changed


# Running page numbers sit in the top or bottom band of the page.
PAGE_NUMBER_EDGE_FRACTION = 0.12
# Need this many matching candidates before a running sequence is trusted.
PAGE_NUMBER_MIN_MATCHES = 2
_RUNNING_PAGE_NUMBER_RE = re.compile(
    r"^[\s\-–—|\[\]().]*(?:page\s+)?(\d+)(?:\s*(?:/|of)\s*\d+)?[\s\-–—|\[\]().]*$",
    re.IGNORECASE,
)
_MD_EMPHASIS_WRAP_RE = re.compile(r"^(\*{1,3}|_{1,3})(.*)\1$")
_PROTECTED_PAGE_NUMBER_LABELS = None  # filled lazily from DocItemLabel


def _strip_md_emphasis(text: str) -> str:
    s = _normalize_ws(text)
    while True:
        m = _MD_EMPHASIS_WRAP_RE.match(s)
        if not m:
            return s
        s = m.group(2).strip()


def parse_running_page_number(text: str) -> Optional[int]:
    """Return the integer if text is only a page number or 'Page N' style, else None."""
    m = _RUNNING_PAGE_NUMBER_RE.match(_strip_md_emphasis(text or ""))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _protected_page_number_labels():
    global _PROTECTED_PAGE_NUMBER_LABELS
    if _PROTECTED_PAGE_NUMBER_LABELS is None:
        _PROTECTED_PAGE_NUMBER_LABELS = {
            DocItemLabel.SECTION_HEADER,
            DocItemLabel.TITLE,
            DocItemLabel.LIST_ITEM,
            DocItemLabel.TABLE,
            DocItemLabel.PICTURE,
            DocItemLabel.CODE,
            DocItemLabel.FORMULA,
            DocItemLabel.CAPTION,
        }
    return _PROTECTED_PAGE_NUMBER_LABELS


def _page_height(doc: DoclingDocument, page_no: Optional[int]) -> float:
    if not page_no:
        return 0.0
    page = getattr(doc, "pages", {}).get(page_no)
    size = getattr(page, "size", None) if page is not None else None
    return float(getattr(size, "height", 0.0) or 0.0)


def _item_edge_band(item: Any, doc: DoclingDocument) -> Optional[str]:
    """'top' or 'bottom' when the item sits in a page-edge band, None in the body, 'unknown' without a box."""
    pages, region = _item_search_region(item, doc, {})
    if region is None:
        return "unknown"
    page_no = pages[0] if pages else None
    height = _page_height(doc, page_no)
    if height <= 0:
        return "unknown"
    _left, bottom, _right, top = region
    band = height * PAGE_NUMBER_EDGE_FRACTION
    if top <= band or bottom <= band:
        return "bottom"
    if bottom >= height - band or top >= height - band:
        return "top"
    return None


def _item_page_no(item: Any) -> Optional[int]:
    pages = _item_page_numbers(item)
    return pages[0] if pages else None


def _is_page_furniture_label(item: Any) -> bool:
    label = getattr(item, "label", None)
    return label in (DocItemLabel.PAGE_FOOTER, DocItemLabel.PAGE_HEADER)


def strip_running_page_numbers(doc: DoclingDocument) -> int:
    """Remove running header/footer page numbers that leaked into the document.

    Targets short items that are only a number, or 'Page N' style, sitting at the bottom
    or top of the page, whose values increase with the PDF page number. A constant offset
    between printed and PDF numbers is allowed, as are skipped pages. Body text, tables,
    stat blocks, lists and headings are left alone. When provenance is missing, the page
    sequence is used instead. Returns the number of items removed or trimmed.
    """
    from docling_core.types.doc.common.content_layer import ContentLayer

    protected = _protected_page_number_labels()
    candidates: List[Tuple[Any, int, int, Optional[str]]] = []
    items_by_page: Dict[int, List[Any]] = {}

    for item, _level in doc.iterate_items(included_content_layers=set(ContentLayer)):
        page_no = _item_page_no(item)
        if page_no:
            items_by_page.setdefault(page_no, []).append(item)
        label = getattr(item, "label", None)
        if label in protected and not _is_page_furniture_label(item):
            continue
        text = str(getattr(item, "text", "") or "")
        printed = parse_running_page_number(text)
        if printed is None:
            continue
        band = _item_edge_band(item, doc)
        if band is None:
            continue
        if page_no is None:
            continue
        candidates.append((item, page_no, printed, band))

    if not candidates:
        _trim_glued_page_numbers(doc, items_by_page, offset=None)
        return 0

    votes: Dict[int, int] = {}
    for _item, page_no, printed, _band in candidates:
        votes[printed - page_no] = votes.get(printed - page_no, 0) + 1
    offset, matched = max(votes.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    furniture_only = all(_is_page_furniture_label(item) for item, _p, _n, _b in candidates)
    if matched < PAGE_NUMBER_MIN_MATCHES and not furniture_only:
        return 0

    victims = []
    seen = set()
    for item, page_no, printed, band in candidates:
        if printed - page_no != offset:
            continue
        if band == "unknown":
            page_items = items_by_page.get(page_no) or []
            if item not in (page_items[:1] + page_items[-1:]):
                continue
        key = id(item)
        if key in seen:
            continue
        seen.add(key)
        victims.append(item)

    removed = _trim_glued_page_numbers(doc, items_by_page, offset=offset)
    if victims:
        doc.delete_items(node_items=victims)
        removed += len(victims)
    return removed


def _trim_glued_page_numbers(
    doc: DoclingDocument,
    items_by_page: Dict[int, List[Any]],
    offset: Optional[int],
) -> int:
    """Trim a footer number glued to the last body text on a page, only when it is unambiguous."""
    if offset is None:
        return 0
    trimmed = 0
    protected = _protected_page_number_labels()
    for page_no, items in items_by_page.items():
        expected = page_no + offset
        if expected <= 0 or not items:
            continue
        item = items[-1]
        if getattr(item, "label", None) in protected:
            continue
        text = str(getattr(item, "text", "") or "")
        if parse_running_page_number(text) is not None:
            continue
        m = re.search(rf"^(.*\S)\s+{expected}\s*$", text)
        if not m:
            continue
        band = _item_edge_band(item, doc)
        if band not in ("bottom", "unknown"):
            continue
        item.text = m.group(1)
        trimmed += 1
    return trimmed


def format_watermark_for_console(text: str) -> str:
    """Hide order numbers in the console line: "Brian Umberger (Order #28754527)" -> "... (Order #…)"."""
    return re.sub(r"#\s*\w*\d\w*", "#…", text)


# ---------------------------------------------------------------------------
# Bold / italic recovery from embedded PDF font spans
# Runs on every pipeline when the PDF still has a visible digital text layer.
# ---------------------------------------------------------------------------

# Subset-embedded fonts are prefixed with six uppercase letters and a plus (PDF 32000-1 9.6.4).
_FONT_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
_FONT_SEPARATORS_RE = re.compile(r"[-_,+ ]+")
_FONT_TOKENS_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+|\d+")
_BOLD_WEIGHT_TOKENS = frozenset({
    "bold", "black", "heavy", "extrabold", "ultrabold", "semibold", "demibold", "fat",
})
_ITALIC_TOKENS = frozenset({"italic", "ital", "oblique", "inclined", "kursiv", "slanted"})
_FONT_PART_ABBREV = {
    "b": (True, None),
    "bd": (True, None),
    "bi": (True, True),
    "bdit": (True, True),
    "blk": (True, None),
    "i": (None, True),
    "it": (None, True),
    "ita": (None, True),
    "obl": (None, True),
}
_LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00ad": "",
})
_INVISIBLE_TEXT_MODES = (3, 7)
# Extra slack around a VLM/DocLang box, in PDF points, so a slightly shifted
# Granite bbox still covers the matching character cells.
_VLM_BBOX_SLACK = 18.0


def font_name_style(font_name: str) -> Tuple[bool, bool]:
    """Return (bold, italic) from a PDF font name.

    Subset prefixes such as ``ABCDEF+`` are ignored. Style words are matched as
    whole tokens so ``Montserrat-Black`` is bold, but ``JSL-Blackletter`` is a
    typeface family and stays regular.
    """
    name = _FONT_SUBSET_PREFIX_RE.sub("", (font_name or "").lstrip("/"), count=1)
    if not name:
        return False, False

    bold = False
    italic = False
    for part in _FONT_SEPARATORS_RE.split(name):
        if not part:
            continue
        lowered = part.lower()
        if "blackletter" in lowered:
            continue
        abbrev = _FONT_PART_ABBREV.get(lowered)
        if abbrev is not None:
            part_bold, part_italic = abbrev
            if part_bold:
                bold = True
            if part_italic:
                italic = True
            continue
        tokens = [token.lower() for token in _FONT_TOKENS_RE.findall(part)]
        index = 0
        while index < len(tokens):
            token = tokens[index]
            nxt = tokens[index + 1] if index + 1 < len(tokens) else ""
            if token in ("semi", "demi") and nxt == "bold":
                bold = True
                index += 2
                continue
            if token in ("extra", "ultra") and nxt in ("bold", "black"):
                bold = True
                index += 2
                continue
            if token == "black" and nxt == "letter":
                index += 2
                continue
            if token in _BOLD_WEIGHT_TOKENS:
                bold = True
            elif token in _ITALIC_TOKENS:
                italic = True
            index += 1
    return bold, italic


def pdf_has_digital_font_layer(
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]] = None,
) -> bool:
    """True when the PDF has visible embedded text with font metadata.

    Pure scanned image pages, and scans whose only text is an invisible OCR
    layer (render mode 3 or 7), return False so the bold/italic pass can no-op.
    """
    try:
        import pypdfium2
        doc = pypdfium2.PdfDocument(str(pdf_path))
    except Exception:
        return False
    try:
        start, end = page_range or (1, len(doc))
        first = max(1, start)
        last = min(len(doc), end)
        for page_no in range(first, last + 1):
            page = doc[page_no - 1]
            try:
                _area, _images, text_modes = _page_object_summary(page)
            finally:
                page.close()
            if any(mode not in _INVISIBLE_RENDER_MODES for mode in text_modes):
                return True
        return False
    except Exception:
        return False
    finally:
        doc.close()


def _char_cell_box(rect: Any) -> Optional[Tuple[float, float, float, float]]:
    """PDF character box as (left, bottom, right, top) in BOTTOMLEFT page points."""
    if rect is None:
        return None
    xs = [getattr(rect, name, None) for name in ("r_x0", "r_x1", "r_x2", "r_x3")]
    ys = [getattr(rect, name, None) for name in ("r_y0", "r_y1", "r_y2", "r_y3")]
    if any(v is None for v in xs + ys):
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _extract_pdf_font_pages(
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Read character-level font styles and BOTTOMLEFT boxes with docling-parse."""
    from docling_parse.pdf_parser import ContentConfig, ContentLevel, DoclingPdfParser

    start, end = page_range or (1, 9223372036854775807)
    parser = DoclingPdfParser(loglevel="fatal")
    pdf_doc = parser.load(
        str(pdf_path),
        content_config=ContentConfig(
            char_cells_content_level=ContentLevel.COMPUTE_AND_MATERIALIZE,
            word_cells_content_level=ContentLevel.SKIP,
            line_cells_content_level=ContentLevel.SKIP,
            shapes_content_level=ContentLevel.SKIP,
            bitmaps_content_level=ContentLevel.SKIP,
            include_bitmap_bytes=False,
        ),
    )
    try:
        last = min(end, pdf_doc.number_of_pages())
        pages: Dict[int, Dict[str, Any]] = {}
        for page_no in range(max(1, start), last + 1):
            page = pdf_doc.get_page(page_no)
            spans: List[Tuple[str, bool, bool]] = []
            boxes: List[Optional[Tuple[float, float, float, float]]] = []
            prev_y = None
            for cell in page.char_cells:
                mode = getattr(cell, "rendering_mode", 0) or 0
                if mode in _INVISIBLE_TEXT_MODES:
                    continue
                text = cell.text or ""
                if not text:
                    continue
                bold, italic = font_name_style(getattr(cell, "font_name", "") or "")
                rect = getattr(cell, "rect", None)
                box = _char_cell_box(rect)
                y = getattr(rect, "r_y0", None) if rect is not None else None
                if prev_y is not None and y is not None and abs(y - prev_y) > 2 and spans and spans[-1][0] != "\n":
                    spans.append(("\n", False, False))
                    boxes.append(None)
                for ch in text:
                    spans.append((ch, bold, italic))
                    boxes.append(box)
                if y is not None:
                    prev_y = y
            height = 0.0
            dimension = getattr(page, "dimension", None)
            if dimension is not None:
                height = float(getattr(dimension, "height", 0.0) or 0.0)
            pages[page_no] = {"spans": spans, "boxes": boxes, "height": height}
        return pages
    finally:
        unload = getattr(pdf_doc, "unload", None)
        if callable(unload):
            unload()


def extract_pdf_font_spans(
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]] = None,
) -> Dict[int, List[Tuple[str, bool, bool]]]:
    """Read character-level font styles from a digital PDF with docling-parse.

    Returns ``{page_no: [(char, bold, italic), ...]}``. The PDF is opened once.
    """
    pages = _extract_pdf_font_pages(pdf_path, page_range)
    return {page_no: data["spans"] for page_no, data in pages.items()}


def _expand_style_chars(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").translate(_LIGATURES)


def _styled_page_index(
    spans: List[Tuple[str, bool, bool]],
    boxes: Optional[List[Optional[Tuple[float, float, float, float]]]] = None,
) -> Tuple[str, List[Tuple[bool, bool]], List[bool], List[Optional[Tuple[float, float, float, float]]]]:
    """Compact a page into searchable characters plus a parallel style list.

    Line-break hyphens are marked so matching can skip them when Docling joined the word.
    """
    chars: List[str] = []
    styles: List[Tuple[bool, bool]] = []
    skippable_hyphen: List[bool] = []
    char_boxes: List[Optional[Tuple[float, float, float, float]]] = []
    expanded: List[Tuple[str, bool, bool, bool, Optional[Tuple[float, float, float, float]]]] = []
    for i, (ch, bold, italic) in enumerate(spans):
        eol_hyphen = False
        if ch == "-":
            rest = "".join(c for c, _b, _i in spans[i + 1:i + 4])
            eol_hyphen = rest.startswith("\n") or rest[:1] == "\n"
        piece = _expand_style_chars(ch)
        if ch == "\n":
            continue
        box = boxes[i] if boxes is not None and i < len(boxes) else None
        for ech in piece:
            expanded.append((ech, bold, italic, eol_hyphen and ech == "-", box))
    for ch, bold, italic, hyphen, box in expanded:
        if ch.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                styles.append((False, False))
                skippable_hyphen.append(False)
                char_boxes.append(None)
            continue
        chars.append(ch)
        styles.append((bold, italic))
        skippable_hyphen.append(hyphen)
        char_boxes.append(box)
    compact = "".join(chars).strip()
    # Rebuild lists to match the stripped compact string.
    joined = "".join(chars)
    lead = len(joined) - len(joined.lstrip())
    trail = len(joined.rstrip())
    return compact, styles[lead:trail], skippable_hyphen[lead:trail], char_boxes[lead:trail]


def _box_overlaps(
    box: Tuple[float, float, float, float],
    region: Tuple[float, float, float, float],
) -> bool:
    return not (box[2] < region[0] or box[0] > region[2] or box[3] < region[1] or box[1] > region[3])


def _expand_region(
    region: Tuple[float, float, float, float],
    slack: float,
) -> Tuple[float, float, float, float]:
    return (region[0] - slack, region[1] - slack, region[2] + slack, region[3] + slack)


def _usable_bbox(bbox: Any) -> bool:
    if bbox is None:
        return False
    width = abs(float(getattr(bbox, "r", 0.0)) - float(getattr(bbox, "l", 0.0)))
    height = abs(float(getattr(bbox, "t", 0.0)) - float(getattr(bbox, "b", 0.0)))
    return width >= 1.0 and height >= 1.0


def _bbox_bottomleft(
    bbox: Any,
    page_height: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Convert a Docling bbox to BOTTOMLEFT (left, bottom, right, top)."""
    if not _usable_bbox(bbox):
        return None
    converted = bbox
    origin = getattr(bbox, "coord_origin", None)
    origin_name = getattr(origin, "value", origin)
    if origin_name == "TOPLEFT" and page_height > 0 and hasattr(bbox, "to_bottom_left_origin"):
        converted = bbox.to_bottom_left_origin(page_height)
    left = min(float(converted.l), float(converted.r))
    right = max(float(converted.l), float(converted.r))
    bottom = min(float(converted.b), float(converted.t))
    top = max(float(converted.b), float(converted.t))
    if right - left < 1.0 or top - bottom < 1.0:
        return None
    return (left, bottom, right, top)


def _item_search_region(item: Any, doc: DoclingDocument, page_heights: Dict[int, float]) -> Tuple[List[int], Optional[Tuple[float, float, float, float]]]:
    pages = _item_page_numbers(item)
    region = None
    for prov in getattr(item, "prov", None) or []:
        page_no = getattr(prov, "page_no", None)
        bbox = getattr(prov, "bbox", None)
        height = page_heights.get(page_no or 0, 0.0)
        if not height and page_no in getattr(doc, "pages", {}):
            size = getattr(doc.pages[page_no], "size", None)
            height = float(getattr(size, "height", 0.0) or 0.0)
        converted = _bbox_bottomleft(bbox, height)
        if converted is not None:
            region = converted
            break
    return pages, region


def _occurrence_box(
    boxes: List[Optional[Tuple[float, float, float, float]]],
    start: int,
    end: int,
) -> Optional[Tuple[float, float, float, float]]:
    selected = [box for box in boxes[start:end] if box is not None]
    if not selected:
        return None
    return (
        min(box[0] for box in selected),
        min(box[1] for box in selected),
        max(box[2] for box in selected),
        max(box[3] for box in selected),
    )


def _region_overlap_score(
    occurrence: Tuple[float, float, float, float],
    region: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Higher overlap, then nearer centers, wins. Slack lets a shifted VLM box still match."""
    expanded = _expand_region(region, _VLM_BBOX_SLACK)
    if not _box_overlaps(occurrence, expanded):
        return (-1.0, float("-inf"))
    ix1 = max(occurrence[0], region[0])
    iy1 = max(occurrence[1], region[1])
    ix2 = min(occurrence[2], region[2])
    iy2 = min(occurrence[3], region[3])
    overlap = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ocx = (occurrence[0] + occurrence[2]) / 2.0
    ocy = (occurrence[1] + occurrence[3]) / 2.0
    rcx = (region[0] + region[2]) / 2.0
    rcy = (region[1] + region[3]) / 2.0
    distance = ((ocx - rcx) ** 2 + (ocy - rcy) ** 2) ** 0.5
    return (overlap, -distance)


def _match_item_in_region(
    item_text: str,
    compact: str,
    styles: List[Tuple[bool, bool]],
    boxes: List[Optional[Tuple[float, float, float, float]]],
    region: Tuple[float, float, float, float],
) -> Optional[List[Tuple[bool, bool]]]:
    """Pick the occurrence of item_text whose PDF boxes best match the item bbox."""
    needle = re.sub(r"\s+", " ", _expand_style_chars(item_text)).strip()
    if not needle or not boxes or not any(boxes):
        return None
    best = None
    best_score = (-1.0, float("-inf"))
    start = 0
    while True:
        pos = compact.find(needle, start)
        if pos < 0:
            break
        occ = _occurrence_box(boxes, pos, pos + len(needle))
        if occ is not None:
            score = _region_overlap_score(occ, region)
            if score > best_score:
                best_score = score
                best = pos
        start = pos + 1
    if best is None or best_score[0] < 0:
        return None
    matched = _match_item_to_page(item_text, compact, styles, [False] * len(compact), best)
    if matched is None:
        return None
    return matched[0]


def _match_item_to_page(
    item_text: str,
    compact: str,
    styles: List[Tuple[bool, bool]],
    skippable_hyphen: List[bool],
    cursor: int,
) -> Optional[Tuple[List[Tuple[bool, bool]], int]]:
    """Find item_text in the page stream and return per-character styles for item_text."""
    needle = _expand_style_chars(item_text)
    needle_compact = re.sub(r"\s+", " ", needle).strip()
    if not needle_compact:
        return None

    def search_from(start: int) -> Optional[int]:
        pos = compact.find(needle_compact, start)
        if pos >= 0:
            return pos
        # Retry while dropping line-break hyphens from the page stream.
        if "-" not in compact:
            return None
        stripped_chars = []
        index_map = []
        for i, ch in enumerate(compact):
            if skippable_hyphen[i]:
                continue
            stripped_chars.append(ch)
            index_map.append(i)
        stripped = "".join(stripped_chars)
        # Map start cursor into stripped coordinates.
        stripped_start = 0
        while stripped_start < len(index_map) and index_map[stripped_start] < start:
            stripped_start += 1
        found = stripped.find(needle_compact.replace("-", ""), stripped_start)
        if found < 0:
            found = stripped.find(needle_compact, stripped_start)
        if found < 0:
            return None
        return index_map[found]

    pos = search_from(cursor)
    if pos is None and cursor:
        pos = search_from(0)
    if pos is None:
        return None

    # Walk the original item text and assign styles from the matched page slice.
    page_i = pos
    item_styles: List[Tuple[bool, bool]] = []
    for ch in item_text:
        expanded = _expand_style_chars(ch)
        if not expanded:
            item_styles.append((False, False))
            continue
        if ch.isspace() or expanded.isspace():
            item_styles.append((False, False))
            if page_i < len(compact) and compact[page_i] == " ":
                page_i += 1
            continue
        for ech in expanded:
            while page_i < len(compact) and skippable_hyphen[page_i]:
                page_i += 1
            if page_i >= len(compact):
                return None
            if compact[page_i].lower() != ech.lower() and compact[page_i] != ech:
                # Soft mismatch: keep going only if the characters are equivalent after expansion.
                if _expand_style_chars(compact[page_i]).lower() != ech.lower():
                    return None
            item_styles.append(styles[page_i] if page_i < len(styles) else (False, False))
            page_i += 1
            # Remaining expanded chars of a ligature share the same style slot on the item char.
            if len(expanded) > 1:
                for _extra in expanded[1:]:
                    while page_i < len(compact) and skippable_hyphen[page_i]:
                        page_i += 1
                    if page_i < len(compact):
                        page_i += 1
                break
    if len(item_styles) != len(item_text):
        return None
    return item_styles, page_i


def _runs_from_styles(text: str, styles: List[Tuple[bool, bool]]) -> List[Tuple[str, bool, bool]]:
    """Merge adjacent characters with the same style and keep spaces outside markers."""
    if not text:
        return []
    styled = list(styles)
    # A space between two words of the same style stays inside that span ("***critical hit***").
    for i, ch in enumerate(text):
        if not ch.isspace():
            continue
        left = next((styled[j] for j in range(i - 1, -1, -1) if not text[j].isspace()), (False, False))
        right = next((styled[j] for j in range(i + 1, len(text)) if not text[j].isspace()), (False, False))
        styled[i] = left if left == right else (False, False)
    runs: List[List[Any]] = []
    for ch, (bold, italic) in zip(text, styled):
        if runs and runs[-1][1] == bold and runs[-1][2] == italic:
            runs[-1][0] += ch
        else:
            runs.append([ch, bold, italic])

    # Move leading/trailing spaces of a styled run into neighbouring plain runs.
    cleaned: List[Tuple[str, bool, bool]] = []
    for text_run, bold, italic in runs:
        if (bold or italic) and text_run:
            lead = len(text_run) - len(text_run.lstrip())
            trail = len(text_run) - len(text_run.rstrip())
            core = text_run.strip()
            if lead:
                cleaned.append((text_run[:lead], False, False))
            if core:
                cleaned.append((core, bold, italic))
            if trail:
                cleaned.append((text_run[len(text_run) - trail:], False, False))
        else:
            cleaned.append((text_run, bold, italic))

    merged: List[Tuple[str, bool, bool]] = []
    for text_run, bold, italic in cleaned:
        if not text_run:
            continue
        if merged and merged[-1][1] == bold and merged[-1][2] == italic:
            merged[-1] = (merged[-1][0] + text_run, bold, italic)
        else:
            merged.append((text_run, bold, italic))
    return merged


def _markdown_from_runs(runs: List[Tuple[str, bool, bool]]) -> str:
    parts = []
    for text, bold, italic in runs:
        if bold and italic:
            parts.append(f"***{text}***")
        elif bold:
            parts.append(f"**{text}**")
        elif italic:
            parts.append(f"*{text}*")
        else:
            parts.append(text)
    return "".join(parts)


def _merged_formatting(existing: Any, bold: bool, italic: bool) -> Any:
    """Keep DocLang underline/strike/script while applying PDF bold and italic."""
    from docling_core.types.doc.common.formatting import Formatting

    if existing is None:
        return Formatting(bold=bold, italic=italic) if (bold or italic) else None
    merged = existing.model_copy(deep=True) if hasattr(existing, "model_copy") else Formatting(
        bold=bool(getattr(existing, "bold", False)),
        italic=bool(getattr(existing, "italic", False)),
        underline=bool(getattr(existing, "underline", False)),
        strikethrough=bool(getattr(existing, "strikethrough", False)),
        script=getattr(existing, "script", None),
    )
    merged.bold = bool(bold or getattr(existing, "bold", False))
    merged.italic = bool(italic or getattr(existing, "italic", False))
    return merged


def _item_already_styled(item: Any) -> bool:
    if getattr(item, "children", None):
        return True
    text = str(getattr(item, "text", "") or "")
    return "**" in text or (text.startswith("*") and text.endswith("*") and len(text) > 2)


def _apply_runs_to_text_item(doc: DoclingDocument, item: Any, runs: List[Tuple[str, bool, bool]]) -> None:
    from docling_core.types.doc.common.formatting import Formatting

    if not runs:
        return
    existing = getattr(item, "formatting", None)
    if len(runs) == 1:
        _text, bold, italic = runs[0]
        if bold or italic or (existing is not None and (getattr(existing, "bold", False) or getattr(existing, "italic", False))):
            item.formatting = _merged_formatting(existing, bold or bool(getattr(existing, "bold", False)), italic or bool(getattr(existing, "italic", False)))
        return
    if not any(bold or italic for _t, bold, italic in runs):
        return
    item.text = ""
    item.formatting = None
    inline = doc.add_inline_group(parent=item)
    underline = bool(getattr(existing, "underline", False)) if existing is not None else False
    strikethrough = bool(getattr(existing, "strikethrough", False)) if existing is not None else False
    script = getattr(existing, "script", None) if existing is not None else None
    for text, bold, italic in runs:
        formatting = None
        if bold or italic or underline or strikethrough:
            formatting = Formatting(
                bold=bold, italic=italic, underline=underline, strikethrough=strikethrough,
            )
            if script is not None:
                formatting.script = script
        doc.add_text(label=DocItemLabel.TEXT, text=text, parent=inline, formatting=formatting)


def _item_page_numbers(item: Any) -> List[int]:
    pages = []
    for prov in getattr(item, "prov", None) or []:
        page_no = getattr(prov, "page_no", None)
        if page_no and page_no not in pages:
            pages.append(page_no)
    return pages


def apply_digital_font_styles(
    doc: DoclingDocument,
    pdf_path: Path,
    page_range: Optional[Tuple[int, int]] = None,
    page_spans: Optional[Dict[int, List[Tuple[str, bool, bool]]]] = None,
) -> int:
    """Overlay PDF font-span bold/italic onto a DoclingDocument.

    Runs for modular and Granite Docling output whenever the PDF has a visible
    digital text layer. Unmatched items stay plain. Headings and code blocks
    are left unchanged. Existing DocLang formatting is kept and not wrapped twice.
    Returns the number of items or table cells that received style markup.
    """
    page_boxes: Dict[int, List[Optional[Tuple[float, float, float, float]]]] = {}
    page_heights: Dict[int, float] = {}
    try:
        if page_spans is not None:
            spans_by_page = page_spans
        else:
            if not pdf_has_digital_font_layer(pdf_path, page_range):
                return 0
            extracted = _extract_pdf_font_pages(pdf_path, page_range)
            spans_by_page = {page_no: data["spans"] for page_no, data in extracted.items()}
            page_boxes = {page_no: data["boxes"] for page_no, data in extracted.items()}
            page_heights = {page_no: float(data.get("height") or 0.0) for page_no, data in extracted.items()}
    except Exception:
        return 0
    if not spans_by_page or not any(spans_by_page.values()):
        return 0

    indexes = {
        page_no: _styled_page_index(spans, page_boxes.get(page_no))
        for page_no, spans in spans_by_page.items()
    }
    cursors = {page_no: 0 for page_no in indexes}
    default_pages = sorted(indexes)
    styled = 0

    def match_text(
        text: str,
        pages: List[int],
        region: Optional[Tuple[float, float, float, float]] = None,
    ) -> Optional[List[Tuple[str, bool, bool]]]:
        search_pages = pages or default_pages
        for page_no in search_pages:
            if page_no not in indexes:
                continue
            compact, styles, hyphens, boxes = indexes[page_no]
            item_styles = None
            if region is not None:
                item_styles = _match_item_in_region(text, compact, styles, boxes, region)
            if item_styles is None:
                matched = _match_item_to_page(text, compact, styles, hyphens, cursors[page_no])
                if matched is None:
                    continue
                item_styles, new_cursor = matched
                cursors[page_no] = new_cursor
            return _runs_from_styles(text, item_styles)
        return None

    skip_types = (SectionHeaderItem, TitleItem, CodeItem)
    for item, _level in doc.iterate_items():
        if isinstance(item, skip_types):
            continue
        if not isinstance(item, (ListItem,)) and not hasattr(item, "text"):
            continue
        if isinstance(item, (SectionHeaderItem, TitleItem)):
            continue
        label = getattr(item, "label", None)
        if label in (DocItemLabel.CODE, DocItemLabel.FORMULA, DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
            continue
        text = getattr(item, "text", None)
        if not text or not str(text).strip():
            continue
        # Items that already carry inline children, or Markdown markers, were styled earlier.
        if _item_already_styled(item):
            continue
        pages, region = _item_search_region(item, doc, page_heights)
        runs = match_text(str(text), pages, region)
        if not runs:
            continue
        existing = getattr(item, "formatting", None)
        already_bold = bool(getattr(existing, "bold", False)) if existing is not None else False
        already_italic = bool(getattr(existing, "italic", False)) if existing is not None else False
        if not any(bold or italic for _t, bold, italic in runs) and not (already_bold or already_italic):
            continue
        _apply_runs_to_text_item(doc, item, runs)
        styled += 1

    for table in getattr(doc, "tables", []) or []:
        table_pages = _item_page_numbers(table) or default_pages
        for cell in table.data.table_cells:
            if isinstance(cell, RichTableCell):
                continue
            text = cell.text or ""
            if not text.strip() or "**" in text:
                continue
            cell_region = None
            cell_bbox = getattr(cell, "bbox", None)
            page_no = table_pages[0] if table_pages else None
            height = page_heights.get(page_no or 0, 0.0)
            if not height and page_no in getattr(doc, "pages", {}):
                size = getattr(doc.pages[page_no], "size", None)
                height = float(getattr(size, "height", 0.0) or 0.0)
            cell_region = _bbox_bottomleft(cell_bbox, height)
            runs = match_text(text, table_pages, cell_region)
            if not runs or not any(bold or italic for _t, bold, italic in runs):
                continue
            cell.text = _markdown_from_runs(runs)
            styled += 1
    return styled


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


# Leading phrases SmolVLM tends to put before the actual caption ("This is a map of ...").
_CAPTION_PREAMBLE_RE = re.compile(
    r"^(?:(?:this|it)\s+is\s+(?:an?\s+)?(?:rpg\s+)?(?:art|map|image|picture|illustration|drawing|diagram)"
    r"(?:\s+or\s+(?:an?\s+)?(?:art|map|image|picture))?(?:\s+(?:of|in\s+which|showing|that\s+shows|with))?"
    r"|the\s+(?:image|picture|art|map)\s+(?:shows|depicts|features)"
    r"|(?:an?\s+)?(?:image|picture)\s+of)\s*[:,]?\s*",
    re.IGNORECASE,
)


def clean_caption(text: str, max_words: int) -> str:
    """Turn a model's picture description into short alt-text: drop a leading "This is a map of",
    brackets and line breaks, keep at most max_words words."""
    text = re.sub(r"[\[\]\n\r\"]", " ", text or "").strip()
    text = re.sub(r"<[^<>]{1,40}>", " ", text).strip()  # model tokens such as <end_of_utterance>
    text = re.sub(r"^\d+[.)]\s+", "", text)
    text = _CAPTION_PREAMBLE_RE.sub("", text).strip()
    words = text.split()
    if max_words > 0 and len(words) > max_words:
        words = words[:max_words]
    text = " ".join(words).strip(" .,;:")
    return text[:1].upper() + text[1:] if text else ""


def picture_description(item: Any) -> str:
    """The description (caption) a picture-description model attached to a picture, if any."""
    meta = getattr(item, "meta", None)
    desc = getattr(meta, "description", None) if meta is not None else None
    if desc is not None and getattr(desc, "text", None):
        return desc.text
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "annotations" is deprecated in docling-core (older documents only)
        annotations = getattr(item, "annotations", None) or []
    for ann in annotations:
        if getattr(ann, "kind", None) == "description" and getattr(ann, "text", None):
            return ann.text
    return ""


class CaptionAltPictureSerializer(MarkdownPictureSerializer):
    """Markdown picture serializer that puts the picture's caption into the image alt-text
    (![A red dragon](...)) instead of a separate paragraph after the image."""

    max_words: int = 5

    def _serialize_image_part(self, item, doc, image_mode, image_placeholder, **kwargs):
        res = super()._serialize_image_part(item=item, doc=doc, image_mode=image_mode, image_placeholder=image_placeholder, **kwargs)
        caption = clean_caption(picture_description(item), self.max_words)
        if caption and res.text.startswith("![Image]("):
            res = create_ser_result(text=f"![{caption}]" + res.text[len("![Image]"):], span_source=item)
        return res


# Picture meta written into the Markdown as separate paragraphs by Docling; RPG2MD puts the
# description into the alt-text instead and leaves the picture class ("Other", ...) out.
_BLOCKED_PICTURE_META = {"description", "classification"}


def save_markdown(
    doc: DoclingDocument,
    filename: Path,
    artifacts_dir: Path,
    image_mode: ImageRefMode,
    true_levels: bool = False,
    caption_words: int = 5,
) -> None:
    """Save a DoclingDocument as Markdown.

    Mirrors DoclingDocument.save_as_markdown() (same artifact handling), with two changes:
    image captions go into the alt-text (CaptionAltPictureSerializer), and with true_levels the
    headings are written at Docling's true level (TrueLevelMarkdownTextSerializer) instead of
    Docling's flat default.

    ImageRefMode.PLACEHOLDER is used when images are not kept (--no-images). Docling's default
    placeholder is the HTML comment "<!-- image -->"; RPG2MD writes an empty placeholder instead
    so omitted pictures leave no marker. Docling skips empty picture blocks, which keeps the
    normal blank-line spacing around headings, paragraphs, lists, tables and code.
    """
    filename = Path(filename)
    artifacts_dir, reference_path = doc._get_output_paths(filename, artifacts_dir)

    if image_mode == ImageRefMode.REFERENCED:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

    new_doc = doc._make_copy_with_refmode(artifacts_dir, image_mode, None, reference_path=reference_path)

    picture_serializer = CaptionAltPictureSerializer()
    picture_serializer.max_words = caption_words
    # No Images: omit pictures entirely instead of writing Docling's "<!-- image -->" placeholder.
    image_placeholder = "" if image_mode == ImageRefMode.PLACEHOLDER else "<!-- image -->"
    serializer = MarkdownDocSerializer(
        doc=new_doc,
        text_serializer=TrueLevelMarkdownTextSerializer() if true_levels else MarkdownTextSerializer(),
        picture_serializer=picture_serializer,
        params=MarkdownParams(
            image_mode=image_mode,
            image_placeholder=image_placeholder,
            blocked_meta_names=set(_BLOCKED_PICTURE_META),
        ),
    )
    filename.write_text(serializer.serialize().text, encoding="utf-8")


def save_markdown_true_heading_levels(
    doc: DoclingDocument,
    filename: Path,
    artifacts_dir: Path,
    image_mode: ImageRefMode,
) -> None:
    """Save a DoclingDocument as Markdown with headings at Docling's true level."""
    save_markdown(doc, filename, artifacts_dir, image_mode, true_levels=True)


# ---------------------------------------------------------------------------
# Heading Levels for Granite Docling v2 Output
# ---------------------------------------------------------------------------

def read_pdf_outline(pdf_path: Path) -> Optional[list]:
    """Read the PDF bookmark outline in Docling's format (for the heading-hierarchy bookmark signal)."""
    try:
        import pypdfium2
        from docling.backend.pypdfium2_backend import extract_outline_from_pdfium
        pdoc = pypdfium2.PdfDocument(str(pdf_path))
        try:
            return extract_outline_from_pdfium(pdoc)
        finally:
            pdoc.close()
    except Exception:
        return None


def apply_vlm_heading_levels(doc: DoclingDocument, mode: str, pdf_path: Path) -> None:
    """Run the heading-level cascade on a Granite Docling v2 document.

    The Granite pipeline has no heading-hierarchy stage. Bookmarks (and, when forced on,
    heading numbering) go through Docling's HeadingHierarchyModel after conversion. When the
    PDF still has a digital font layer, a missing or flat outline is then rebuilt from font
    size and weight, matching Granite headings to PDF lines by provenance and text. In auto
    mode without bookmarks our heading-numbering rule runs, and when the numbering is not
    usable the levels Granite Docling read from the page are kept unless digital fonts can
    rank them.
    """
    if mode == HEADING_MODE_OFF:
        return
    outline = read_pdf_outline(pdf_path)
    if mode in (HEADING_MODE_FORCED, HEADING_MODE_BOOKMARKS):
        try:
            from docling.models.stages.heading_hierarchy.heading_hierarchy_model import HeadingHierarchyModel
            options = HeadingHierarchyOptions(enabled=True, use_style=False)
            HeadingHierarchyModel(options).assign_heading_levels(doc, parsed_pages=None, outline=outline)
        except Exception as e:
            print(f"  ⚠️ Heading levels from bookmarks failed ({e}); keeping Granite Docling's levels.", file=sys.stderr)
        _refine_vlm_heading_levels_from_fonts(doc, pdf_path, outline)
        return
    report = assign_levels_from_numbering(doc)
    if report is not None:
        _heading_report.update(method="numbering", **report)
        return
    if _refine_vlm_heading_levels_from_fonts(doc, pdf_path, outline):
        _heading_report.update(method="font")
        return
    _heading_report.update(method="vlm")


def _refine_vlm_heading_levels_from_fonts(
    doc: DoclingDocument,
    pdf_path: Path,
    outline: Optional[list],
) -> bool:
    """On a digital PDF, rank Granite headings by font size when bookmarks cannot."""
    try:
        if not pdf_has_digital_font_layer(pdf_path):
            return False
    except Exception:
        return False
    if outline and not outline_is_too_shallow(outline):
        return False
    styles = heading_styles_from_pdf(doc, pdf_path)
    if not _styles_are_usable(styles):
        return False
    return refine_heading_levels(doc, outline=outline if outline is not None else [], styles=styles)


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def convert_single_pdf(
    pdf_path: Path,
    output_dir: Path,
    converter: DocumentConverter,
    args: argparse.Namespace,
    pipeline: str = "modular",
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
    pdf_type = detect_pdf_type(pdf_path)
    type_label = "Scanned" if pdf_type == PDF_SCANNED else "Digital"
    print(f"\n▶ Processing: {pdf_path.name}{page_info} | Type: {type_label}")
    if getattr(args, "pipeline", PIPELINE_AUTO) != PIPELINE_AUTO:
        print(f"  ▶ Pipeline: {pipeline} ({get_pipeline_label(pipeline)})")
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
    selected_pages = 0
    if total_pages > 0:
        first = max(1, page_range[0])
        last = min(total_pages, page_range[1])
        selected_pages = max(0, last - first + 1)

    pipeline_label = get_pipeline_label(pipeline)

    heading_mode, heading_note = resolve_heading_mode(
        getattr(args, "no_headings", HEADINGS_AUTO), pdf_path
    )
    set_heading_mode(heading_mode)
    if pipeline in VLM_PIPELINES and heading_mode == HEADING_MODE_FALLBACK:
        heading_note = "No bookmarks found: trying heading numbering, then Granite Docling's own levels"
    print(f"  🔖 {heading_note}")

    # Store watermarks (e.g. "Name (Order #12345)" stamped on every page). Detection reads the
    # original PDF and never raises. When found, a temporary copy of the PDF is written with
    # the watermark text objects removed. Docling still converts the original PDF, so layout
    # and text are unchanged; the cleaned copy is only used to repaint the watermark area of
    # picture crops that contain it. If the copy can't be made, only the Markdown is cleaned.
    watermarks = detect_store_watermarks(pdf_path)
    watermark_pages: Dict[str, int] = {}
    watermark_boxes: Dict[int, List[Tuple[float, float, float, float]]] = {}
    watermark_tmp_dir: Optional[Path] = None
    cleaned_pdf: Optional[Path] = None
    if watermarks:
        try:
            import tempfile
            watermark_tmp_dir = Path(tempfile.mkdtemp(prefix="rpg2md_watermark_"))
            cleaned_pdf = watermark_tmp_dir / pdf_path.name
            watermark_pages, watermark_boxes = make_pdf_without_watermark_objects(pdf_path, watermarks, cleaned_pdf)
            if not (watermark_pages and cleaned_pdf.exists()):
                watermark_pages, watermark_boxes, cleaned_pdf = {}, {}, None
        except Exception:
            watermark_pages, watermark_boxes, cleaned_pdf = {}, {}, None

    try:
        with ConversionProgress(f"Converting with {pipeline_label}") as progress:
            if selected_pages:
                progress.set_pages(0, selected_pages)
            result = converter.convert(
                str(pdf_path),
                page_range=page_range,
                progress_callback=progress.on_docling_progress,
            )
            doc = result.document
            if pipeline in VLM_PIPELINES:
                apply_vlm_heading_levels(doc, heading_mode, pdf_path)
            use_heading_levels, heading_notes = describe_heading_result(doc, heading_mode)

            if pdf_has_digital_font_layer(pdf_path, page_range):
                progress.update_message("Recovering bold and italic")
                apply_digital_font_styles(doc, pdf_path, page_range)

            try:
                strip_running_page_numbers(doc)
            except Exception:
                pass

            image_mode = ImageRefMode.REFERENCED if not args.no_images else ImageRefMode.PLACEHOLDER
            # Flat ## headings (as Docling writes them), or each heading at its true level
            save_markdown(
                doc=doc, filename=out_md, artifacts_dir=temp_raw_assets, image_mode=image_mode,
                true_levels=use_heading_levels, caption_words=args.vlm_words,
            )

        for note in heading_notes:
            print(f"  🔖 {note}")

        if cleaned_pdf is not None and not args.no_images:
            clean_watermarks_from_images(doc, temp_raw_assets, cleaned_pdf, watermark_boxes)

        img_count = 0
        if not args.no_images:
            img_count = postprocess_assets_and_links(
                md_path=out_md,
                raw_assets_dir=temp_raw_assets,
                target_assets_dir=target_assets,
                vlm_mode=args.vlm,
                vlm_url=args.vlm_url,
                vlm_model=args.vlm_model,
                vlm_words=args.vlm_words
            )

        # Text cleanup: decode leaked HTML entities and drop leftover soft hyphens
        if out_md.exists():
            md_content = out_md.read_text(encoding="utf-8")
            cleaned_content = cleanup_markdown_text(md_content)

            # Backstop: watermark lines that survived as their own Markdown lines are removed.
            watermark_removed: Dict[str, int] = {}
            if watermarks:
                try:
                    cleaned_content, watermark_removed = remove_watermark_lines(cleaned_content, watermarks)
                except Exception:
                    watermark_removed = {}

            if cleaned_content != md_content:
                out_md.write_text(cleaned_content, encoding="utf-8")
            for watermark in watermarks:
                pages = watermark_pages.get(watermark, 0)
                places = watermark_removed.get(watermark, 0)
                label = format_watermark_for_console(watermark)
                if pages:
                    print(f"  🧹 Removed watermark: {label} from {pages} {'page' if pages == 1 else 'pages'}")
                elif places:
                    print(f"  🧹 Removed watermark: {label} ({places} {'place' if places == 1 else 'places'})")

        if temp_raw_assets.exists():
            for f in temp_raw_assets.glob("*"):
                f.unlink()
            temp_raw_assets.rmdir()

        elapsed = time.time() - start_time
        processed_page_count = doc.num_pages() if hasattr(doc, "num_pages") else (total_pages or "N/A")
        print(f"  ✔ Finished '{pdf_path.name}' in {elapsed:.1f}s | Pages: {processed_page_count} | Images: {img_count}")
        print(f"  📁 Project  : {display_path(doc_project_dir)}/")
        print(f"  📄 Markdown : {display_path(out_md)}")
        print(f"  🖼️  Assets   : {display_path(target_assets)}/")
        return True

    except Exception as e:
        print(f"  ❌ Error converting '{pdf_path.name}': {e}", file=sys.stderr)
        if temp_raw_assets.exists():
            import shutil
            shutil.rmtree(temp_raw_assets, ignore_errors=True)
        return False
    finally:
        if watermark_tmp_dir is not None:
            import shutil
            shutil.rmtree(watermark_tmp_dir, ignore_errors=True)


def resolve_caption_server(args: argparse.Namespace, interactive: bool) -> bool:
    """For --vlm local: check the server responds and pick its model when --vlm-model is not given."""
    if not args.vlm_url:
        examples = " or ".join(f"{url} ({name})" for url, name in SERVER_EXAMPLES)
        print(f"Error: --vlm local needs the server address: --vlm-url, e.g. {examples}.", file=sys.stderr)
        return False
    try:
        models = list_server_models(args.vlm_url)
    except Exception as e:
        print(f"Error: Couldn't reach the AI server at {args.vlm_url} ({e}).", file=sys.stderr)
        return False
    if args.vlm_model:
        if models and args.vlm_model not in models:
            print(f"  ⚠️ Model '{args.vlm_model}' isn't in the server's list ({', '.join(models)}); trying it anyway.")
        return True
    model = pick_server_model(models, interactive=interactive)
    if model is None:
        if models:
            print(f"Error: The AI server has several models ({', '.join(models)}). Choose one with --vlm-model.", file=sys.stderr)
        else:
            print("Error: The AI server lists no models.", file=sys.stderr)
        return False
    args.vlm_model = model
    print(f"  ✔ AI server responded. Captions will use model: {model}")
    return True


def build_parser() -> argparse.ArgumentParser:
    optimal_threads = get_optimal_threads()

    parser = argparse.ArgumentParser(
        description=f"RPG2MD v{__version__} - Convert RPG PDFs from _input to GitHub-flavored Markdown in _output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # General & Wizard
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch the interactive setup wizard (also starts when no options are given)")
    parser.add_argument("--preset", type=str, default=None, help="Load settings from a preset you saved in presets/")
    parser.add_argument("--download-models", action="store_true", help="Show the model download screen (each model marked Installed / Not downloaded) and exit")
    parser.add_argument("--file", type=str, default=None, help="Convert a single specific PDF in _input/")
    parser.add_argument("--pages", type=str, default=None, help="Page range to convert (e.g. '1-10', '5', or 'all')")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing .md files and asset folders")

    # Pipeline (normally picked per PDF from the detected PDF type)
    parser.add_argument("--pipeline", choices=list(PIPELINE_CHOICES), default=PIPELINE_AUTO, help="auto: detect each PDF (digital -> modular, scanned -> granite-v2). Override: modular (Docling Layout & Tables), granite-v2 (Granite Docling v2 500M), granite-v2-2b (Granite Docling v2 2B, Rough scan)")

    # Images
    parser.add_argument("--scale", type=float, default=3.0, help="Image resolution scale (3.0 = highest quality)")
    parser.add_argument("--no-images", action="store_true", help="Don't keep images")

    # Captions (alt-text)
    parser.add_argument("--vlm", choices=["smolvlm", "local", "none"], default="smolvlm", help="Image captions: smolvlm (built-in), local (your own OpenAI-compatible AI server), none")
    parser.add_argument("--vlm-url", type=str, default=None, help="Your AI server address for --vlm local, e.g. http://localhost:11434/v1 (Ollama) or http://localhost:8000/v1 (oMLX)")
    parser.add_argument("--vlm-model", type=str, default=None, help="Model on your AI server (picked automatically when the server has only one)")
    parser.add_argument("--vlm-words", type=int, default=5, help="Max words per caption")

    # Tables & Structure
    parser.add_argument("--table-mode", choices=["accurate", "fast", "none"], default="accurate", help="Table structure mode (digital PDFs)")
    parser.add_argument("--table-images", action="store_true", help="Also save snapshot images of tables")
    parser.add_argument("--headings", dest="no_headings", action="store_const", const=False, default=argparse.SUPPRESS, help="Force heading levels on (Docling's inference, headings written at their true level #, ##, ###, ...). Overrides the automatic heading-level detection")
    parser.add_argument("--no-headings", dest="no_headings", action="store_const", const=True, default=HEADINGS_AUTO, help="Force heading levels off (flat ## headings). Without either flag, heading levels are automatic: PDF bookmarks first, then heading numbering (3, 3.2, 3.2.1), then font sizes; a console warning appears if the result is still flat")

    # Performance (picked automatically)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto", help="Compute device")
    parser.add_argument("--threads", type=int, default=optimal_threads, help="Number of CPU worker threads")

    # Scan setting for detected scans (set by the wizard or a preset)
    parser.set_defaults(scan_quality=SCAN_STANDARD)
    return parser


def print_batch_header(args: argparse.Namespace, input_dir: Path, output_dir: Path, pdf_count: int) -> None:
    if args.no_images:
        captions = "None (images not kept)"
    elif args.vlm == "smolvlm":
        captions = f"Built-in SmolVLM ({args.vlm_words} words max)"
    elif args.vlm == "local":
        captions = f"Your AI server: {args.vlm_model} ({args.vlm_words} words max)"
    else:
        captions = "Off"
    print("=" * 60)
    print(f"      RPG2MD v{__version__} - PDF to Markdown Batch Converter     ")
    print("=" * 60)
    print(f"📁 Input Directory  : {input_dir.name}/ ({pdf_count} PDF{'s' if pdf_count != 1 else ''})")
    print(f"📁 Output Directory : {output_dir.name}/")
    print(f"📄 Page Range       : {args.pages if args.pages else 'All Pages'}")
    print(f"🖼️  Images           : {'Not kept' if args.no_images else f'Kept ({args.scale}x)'}")
    print(f"🤖 Captions         : {captions}")
    print("=" * 60)


def main():
    parser = build_parser()

    # Preset pre-loading: preset values become the defaults, so flags still override them
    raw_args = sys.argv[1:]
    if "--preset" in raw_args:
        try:
            p_idx = raw_args.index("--preset")
            if p_idx + 1 < len(raw_args):
                p_name = raw_args[p_idx + 1]
                p_file = get_presets_dir() / (f"{p_name}.json" if not p_name.endswith(".json") else p_name)
                if not p_file.exists():
                    print(f"Error: Preset '{p_name}' not found in presets/.", file=sys.stderr)
                    sys.exit(1)
                temp_ns = load_preset_file(p_file, argparse.Namespace())
                parser.set_defaults(**vars(temp_ns))
        except SystemExit:
            raise
        except Exception as e:
            print(f"Warning: Could not pre-load preset: {e}", file=sys.stderr)

    # Wizard-First UX: with no arguments the interactive wizard starts
    args = parser.parse_args(["-i"] if len(sys.argv) == 1 else None)

    if args.pages:
        try:
            parse_page_range(args.pages)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    hardware_kind, hardware_label = detect_hardware()
    print(f"RPG2MD v{__version__} | 🖥️  Hardware: {hardware_label}")

    # Model screen: --download-models, or once on the first run
    if args.download_models:
        run_model_screen(show_status=True)
        sys.exit(0)
    if not FIRST_RUN_MARKER.exists():
        if run_model_screen() == 4:
            sys.exit(0)
    else:
        missing = missing_required_models()
        if missing:
            print(f"ℹ️  Not downloaded yet: {', '.join(missing)}. Each downloads when first needed (or run --download-models).")

    input_dir = BASE_DIR / "_input"
    output_dir = BASE_DIR / "_output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    interactive_tty = sys.stdin.isatty()
    plan: Optional[List[Tuple[Path, str]]] = None
    if args.interactive:
        args, plan = run_interactive_wizard(args, input_dir, output_dir, hardware_kind)

    converters: Dict[str, DocumentConverter] = {}

    while True:
        if plan is None:
            pdf_files = find_input_pdfs(input_dir, args.file)
            if args.file and not pdf_files[0].exists():
                print(f"Error: Specified file not found: {pdf_files[0]}", file=sys.stderr)
                sys.exit(1)
            if not pdf_files:
                print(f"No PDF files found in '{input_dir.name}/'. Place PDFs there and re-run.")
                if not interactive_tty:
                    sys.exit(0)
                if not prompt_yn("No PDFs found in _input/. Check again?", default_yes=True):
                    sys.exit(0)
                continue
            plan = plan_conversions(pdf_files, args)

        # Captions from your own AI server: check it responds and pick the model
        if not args.no_images and args.vlm == "local" and not getattr(args, "_server_checked", False):
            if not resolve_caption_server(args, interactive=interactive_tty):
                sys.exit(1)
            args._server_checked = True

        print_batch_header(args, input_dir, output_dir, len(plan))

        pipelines_used = []
        for _pdf, pipeline in plan:
            if pipeline not in pipelines_used:
                pipelines_used.append(pipeline)
        if "granite-v2-2b" in pipelines_used and hardware_kind == HW_CPU:
            print("⚠️  Rough scan (Granite Docling v2 2B) on a computer with no GPU is very slow (it can take minutes per page).")

        # Download any model this conversion needs that isn't on this computer yet
        ensure_models_ready(pipelines_used, captions_builtin=not args.no_images and args.vlm == "smolvlm")

        success_count = 0
        total_start = time.time()

        for pdf_path, pipeline in plan:
            if pipeline not in converters:
                converters[pipeline] = build_converter(args, pipeline)
            if convert_single_pdf(pdf_path, output_dir, converters[pipeline], args, pipeline):
                success_count += 1

        total_elapsed = time.time() - total_start
        print("\n" + "=" * 60)
        print(f"🎉 All done! Successfully converted {success_count}/{len(plan)} document(s) in {total_elapsed:.1f}s.")
        print("=" * 60)

        # Non-interactive / piped environments exit immediately
        if not interactive_tty:
            break

        print()
        if not prompt_yn("Do you wish to run another conversion?", default_yes=False):
            break

        plan = None
        if not prompt_yn("Use the same settings?", default_yes=True):
            # Re-run the wizard with fresh settings
            args = parser.parse_args(["-i"])
            args, plan = run_interactive_wizard(args, input_dir, output_dir, hardware_kind)
            converters = {}
        else:
            # Reset the file filter so the next run re-scans _input/
            args.file = None


if __name__ == "__main__":
    main()
