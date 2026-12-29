import argparse
import html
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Import functions to test from rpg2md
import rpg2md


class TestRPG2MDHelpers(unittest.TestCase):

    def test_slugify(self):
        # Basic text
        self.assertEqual(rpg2md.slugify("Combat Rules"), "combat_rules")
        # Punctuation and special characters
        self.assertEqual(rpg2md.slugify("Chapter 1: The Dragon's Lair!"), "chapter_1_the_dragons_lair")
        # HTML entities
        self.assertEqual(rpg2md.slugify("D&amp;D 5th Edition"), "dd_5th_edition")
        # Spaced out capital letters on fantasy covers
        self.assertEqual(rpg2md.slugify("B A L D U R ' S  G A T E"), "baldurs_gate")
        self.assertEqual(rpg2md.slugify("D E S C E N T   I N T O   A V E R N U S"), "descent_into_avernus")
        # Preserving existing valid snake_case names
        self.assertEqual(rpg2md.slugify("test_preset"), "test_preset")
        # Empty or symbol-only strings fallback
        self.assertEqual(rpg2md.slugify("!@#$%"), "section")
        # Truncation
        long_title = "This Is A Very Long Chapter Title That Exceeds The Maximum Length Allowed"
        self.assertTrue(len(rpg2md.slugify(long_title, max_length=20)) <= 20)

    def test_parse_page_range(self):
        # Valid single page
        self.assertEqual(rpg2md.parse_page_range("5"), (5, 5))
        # Valid page range
        self.assertEqual(rpg2md.parse_page_range("1-10"), (1, 10))
        self.assertEqual(rpg2md.parse_page_range("10-25"), (10, 25))
        # Inverted range auto-correction
        self.assertEqual(rpg2md.parse_page_range("20-10"), (20, 20))
        # All pages
        self.assertEqual(rpg2md.parse_page_range("all"), (1, 9223372036854775807))
        self.assertEqual(rpg2md.parse_page_range(""), (1, 9223372036854775807))
        self.assertEqual(rpg2md.parse_page_range(None), (1, 9223372036854775807))

        # Invalid page range formats should raise ValueError
        with self.assertRaises(ValueError):
            rpg2md.parse_page_range("10-")
        with self.assertRaises(ValueError):
            rpg2md.parse_page_range("-10")
        with self.assertRaises(ValueError):
            rpg2md.parse_page_range("abc")
        with self.assertRaises(ValueError):
            rpg2md.parse_page_range("1-2-3")

    def test_preset_save_and_load(self):
        temp_dir = Path(tempfile.mkdtemp())
        try:
            args = argparse.Namespace(
                vlm="local", vlm_url="http://localhost:11434/v1", vlm_model="llava", vlm_words=5,
                no_images=False, no_headings=False, scan_quality="rough", pipeline="granite-v2",
            )
            saved_file = rpg2md.save_preset(
                name="test_preset", args=args, presets_dir=temp_dir, description="Test preset description"
            )
            self.assertTrue(saved_file.exists())
            data = json.loads(saved_file.read_text(encoding="utf-8"))
            self.assertEqual(data["name"], "test_preset")
            self.assertEqual(data["description"], "Test preset description")
            self.assertEqual(set(data) - {"name", "description"}, set(rpg2md.PRESET_KEYS))
            self.assertEqual(data["pipeline"], "granite-v2")
            for removed in ("ocr", "scale", "naming_scheme", "custom_prefix", "device", "threads"):
                self.assertNotIn(removed, data)

            loaded = rpg2md.load_preset_file(saved_file, argparse.Namespace())
            self.assertEqual(loaded.vlm, "local")
            self.assertEqual(loaded.vlm_url, "http://localhost:11434/v1")
            self.assertEqual(loaded.scan_quality, "rough")
            self.assertEqual(loaded.pipeline, "granite-v2")
            self.assertEqual(rpg2md.read_preset_description(saved_file), "Test preset description")
        finally:
            shutil.rmtree(temp_dir)

    def test_old_preset_keys_ignored_with_note(self):
        temp_dir = Path(tempfile.mkdtemp())
        try:
            preset_file = temp_dir / "old_style.json"
            preset_file.write_text(json.dumps({
                "name": "old_style",
                "pipeline": "granite",
                "naming_scheme": "heading",
                "scale": 2.5,
                "ocr": "easyocr",
                "vlm": "none",
                "no_headings": "auto",
            }), encoding="utf-8")
            with mock.patch("builtins.print") as fake_print:
                ns = rpg2md.load_preset_file(preset_file, argparse.Namespace())
            self.assertEqual(ns.vlm, "none")
            self.assertEqual(ns.no_headings, "auto")
            self.assertEqual(ns.pipeline, "auto")
            for removed in ("naming_scheme", "scale", "ocr"):
                self.assertFalse(hasattr(ns, removed), msg=removed)
            note = " ".join(str(c.args[0]) for c in fake_print.call_args_list)
            self.assertIn("no longer uses", note)
            self.assertIn("ocr", note)
            self.assertNotIn("pipeline", note)

            # Preset values become parser defaults; explicit flags still win
            parser = rpg2md.build_parser()
            parser.set_defaults(**vars(ns))
            self.assertEqual(parser.parse_args([]).vlm, "none")
            self.assertEqual(parser.parse_args(["--vlm", "smolvlm"]).vlm, "smolvlm")
        finally:
            shutil.rmtree(temp_dir)

    def test_no_builtin_presets_required(self):
        """RPG2MD 2.0 ships no built-in presets; the code must not need any."""
        self.assertEqual(rpg2md.list_presets(Path(tempfile.mkdtemp())), [])
        for name in ("default", "digital_rulebook", "vintage_scans", "vintage_scans_v2"):
            self.assertFalse((rpg2md.BASE_DIR / "presets" / f"{name}.json").exists(), msg=name)

    def test_parser_flags(self):
        parser = rpg2md.build_parser()
        args = parser.parse_args([])
        self.assertEqual(args.pipeline, "auto")
        self.assertEqual(args.scale, 3.0)
        self.assertEqual(args.vlm, "smolvlm")
        self.assertEqual(args.vlm_words, 5)
        self.assertIsNone(args.vlm_url)
        self.assertIsNone(args.vlm_model)
        self.assertEqual(args.table_mode, "accurate")
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.scan_quality, "standard")
        for removed in ("--naming-scheme", "--custom-prefix", "--ocr", "--force-ocr", "--ocr-scale"):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                parser.parse_args([removed, "x"])
        for p in ("modular", "granite-v2", "granite-v2-2b"):
            self.assertEqual(parser.parse_args(["--pipeline", p]).pipeline, p)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            parser.parse_args(["--pipeline", "granite"])

    def test_pipeline_labels(self):
        self.assertEqual(rpg2md.get_pipeline_label("modular"), "Docling Layout & Tables")
        self.assertEqual(rpg2md.get_pipeline_label("granite-v2"), "Granite Docling v2 (500M)")
        self.assertEqual(rpg2md.get_pipeline_label("granite-v2-2b"), "Granite Docling v2 (2B)")
        self.assertEqual(rpg2md.get_type_label("modular"), "Digital")
        self.assertEqual(rpg2md.get_type_label("granite-v2"), "Scanned")
        self.assertEqual(rpg2md.get_type_label("granite-v2-2b"), "Rough scan")
        self.assertEqual(rpg2md.pipeline_for("digital"), "modular")
        self.assertEqual(rpg2md.pipeline_for("scanned"), "granite-v2")
        self.assertEqual(rpg2md.pipeline_for("scanned", "rough"), "granite-v2-2b")
        self.assertEqual(rpg2md.pipeline_for("digital", "rough"), "modular")
        self.assertEqual(set(rpg2md.VLM_PIPELINES), {"granite-v2", "granite-v2-2b"})

    def test_models_needed(self):
        names = lambda models: [m["key"] for m in models]
        self.assertEqual(names(rpg2md.models_needed(["modular"], True)), ["layout", "smolvlm"])
        self.assertEqual(names(rpg2md.models_needed(["granite-v2"], False)), ["granite-v2"])
        self.assertEqual(names(rpg2md.models_needed(["modular", "granite-v2-2b"], True)), ["layout", "granite-v2-2b", "smolvlm"])
        catalog = {m["key"]: m for m in rpg2md.get_model_catalog()}
        self.assertEqual(catalog["granite-v2"]["downloads"][0][0], "ibm-granite/granite-docling-v2-500m")
        self.assertEqual(catalog["granite-v2-2b"]["downloads"][0][0], "ibm-granite/granite-docling-v2-2b")
        self.assertFalse(catalog["granite-v2-2b"]["required"])
        with mock.patch.object(rpg2md, "is_mlx_available", return_value=False):
            smol = {m["key"]: m for m in rpg2md.get_model_catalog()}["smolvlm"]
        self.assertEqual(smol["downloads"][0][0], "HuggingFaceTB/SmolVLM-256M-Instruct")

    def test_ensure_models_ready_downloads_only_missing(self):
        with mock.patch.object(rpg2md, "is_model_installed", side_effect=lambda m: m["key"] == "layout"), \
                mock.patch.object(rpg2md, "download_model") as dl:
            rpg2md.ensure_models_ready(["modular", "granite-v2"], captions_builtin=True)
        self.assertEqual([c.args[0]["key"] for c in dl.call_args_list], ["granite-v2", "smolvlm"])

    def test_model_screen_wording(self):
        expected = (
            "Before your first conversion, RPG2MD needs a few small AI models. They download once, are saved on this computer, and everything runs offline after that. Nothing about your PDFs is ever uploaded.\n"
            "\n"
            "Required\n"
            "  • Docling Layout & Tables: approx. 500 MB\n"
            "      For modern PDFs. Converts the headings, text, images, and tables on each page.\n"
            "\n"
            "  • Granite Docling v2 (500M): approx. 1.2 GB\n"
            "      For older PDFs. Scans the books for headings, text, images, and tables on each page.\n"
            "\n"
            "  • SmolVLM (256M): approx. 550 MB\n"
            "      For image captions. Writes a basic caption for each image.\n"
            "\n"
            "Optional\n"
            "  • Granite Docling v2 (2B): up to 6 GB\n"
            "      Slower but more accurate on rough, faded or crooked\n"
            "      scans. Downloaded only if you choose \"Rough scan.\"\n"
            "\n"
            "  [1] Download required now (recommended)\n"
            "  [2] Download required + optional now\n"
            "  [3] Download each model when needed\n"
            "  [4] Quit\n"
        )
        self.assertEqual(rpg2md.render_model_screen(), expected)
        with mock.patch.object(rpg2md, "is_model_installed", side_effect=lambda m: m["key"] != "granite-v2-2b"):
            status = rpg2md.render_model_screen(show_status=True)
        self.assertIn("approx. 500 MB  [Installed]", status)
        self.assertIn("up to 6 GB  [Not downloaded]", status)

    def test_model_screen_choices(self):
        temp_dir = Path(tempfile.mkdtemp())
        try:
            marker = temp_dir / ".first_run_done"
            with mock.patch.object(rpg2md, "FIRST_RUN_MARKER", marker), \
                    mock.patch.object(rpg2md, "download_model") as dl, \
                    mock.patch("builtins.print"):
                with mock.patch("builtins.input", return_value="4"):
                    self.assertEqual(rpg2md.run_model_screen(), 4)
                self.assertFalse(marker.exists())
                with mock.patch("builtins.input", return_value=""):
                    self.assertEqual(rpg2md.run_model_screen(), 1)
                self.assertEqual([c.args[0]["key"] for c in dl.call_args_list], ["layout", "granite-v2", "smolvlm"])
                self.assertTrue(marker.exists())
                dl.reset_mock()
                with mock.patch("builtins.input", return_value="2"):
                    rpg2md.run_model_screen()
                self.assertIn("granite-v2-2b", [c.args[0]["key"] for c in dl.call_args_list])
                dl.reset_mock()
                with mock.patch("builtins.input", side_effect=EOFError):
                    self.assertEqual(rpg2md.run_model_screen(), 3)
                dl.assert_not_called()
        finally:
            shutil.rmtree(temp_dir)

    def test_hf_file_cache_check(self):
        temp_dir = Path(tempfile.mkdtemp())
        try:
            snap = temp_dir / "models--org--repo" / "snapshots" / "abc"
            snap.mkdir(parents=True)
            with mock.patch.object(rpg2md, "_hf_cache_dir", return_value=temp_dir):
                # An empty snapshot (metadata only) does not count as downloaded
                self.assertFalse(rpg2md.is_hf_file_cached("org/repo", "model.safetensors"))
                (snap / "model.safetensors").write_bytes(b"x")
                self.assertTrue(rpg2md.is_hf_file_cached("org/repo", "model.safetensors"))
        finally:
            shutil.rmtree(temp_dir)

    def test_build_converter_granite_v2_engine(self):
        from docling.datamodel.base_models import InputFormat
        args = argparse.Namespace(device="auto", threads=4, no_images=False, scale=3.0, vlm="smolvlm", vlm_words=5)

        def pipeline_options_for(pipeline, mlx_available):
            with mock.patch.object(rpg2md, "is_mlx_available", return_value=mlx_available):
                converter = rpg2md.build_converter(args, pipeline)
            return converter.format_to_options[InputFormat.PDF].pipeline_options

        mlx_opts = pipeline_options_for("granite-v2", True)
        self.assertEqual(mlx_opts.vlm_options.engine_options.engine_type.value, "mlx")
        self.assertEqual(mlx_opts.vlm_options.model_spec.default_repo_id, "ibm-granite/granite-docling-v2-500m")
        # Built-in captions also run on the Granite pipelines
        self.assertTrue(mlx_opts.do_picture_description)
        self.assertIn("5 words", mlx_opts.picture_description_options.prompt)
        self.assertEqual(mlx_opts.images_scale, 3.0)

        two_b = pipeline_options_for("granite-v2-2b", False)
        self.assertEqual(two_b.vlm_options.model_spec.default_repo_id, "ibm-granite/granite-docling-v2-2b")
        self.assertEqual(two_b.vlm_options.engine_options.engine_type.value, "transformers")

        # Explicit CPU never selects MLX
        args.device = "cpu"
        self.assertEqual(pipeline_options_for("granite-v2", True).vlm_options.engine_options.engine_type.value, "transformers")

        args.vlm = "none"
        self.assertFalse(pipeline_options_for("granite-v2", False).do_picture_description)

    def test_build_converter_modular(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import TableFormerMode
        args = argparse.Namespace(
            device="cpu", threads=4, no_images=False, scale=3.0, vlm="smolvlm",
            vlm_words=5, table_mode="accurate", table_images=False,
        )
        opts = rpg2md.build_converter(args, "modular").format_to_options[InputFormat.PDF].pipeline_options
        self.assertFalse(opts.do_ocr)
        self.assertTrue(opts.do_picture_description)
        self.assertEqual(opts.table_structure_options.mode, TableFormerMode.ACCURATE)
        self.assertTrue(opts.heading_hierarchy_options.enabled)
        args.no_images = True
        opts = rpg2md.build_converter(args, "modular").format_to_options[InputFormat.PDF].pipeline_options
        self.assertFalse(opts.do_picture_description)

    def _run_postprocess(self, md_content, raw_files, vlm_mode="none"):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        doc_dir = temp_dir / "TestBook"
        doc_dir.mkdir(parents=True)
        target_assets = doc_dir / "_assets"
        raw_assets = temp_dir / "_raw_assets"
        raw_assets.mkdir(parents=True)
        for name in raw_files:
            (raw_assets / name).write_bytes(name.encode())
        md_path = doc_dir / "TestBook.md"
        md_path.write_text(md_content, encoding="utf-8")
        count = rpg2md.postprocess_assets_and_links(
            md_path=md_path, raw_assets_dir=raw_assets, target_assets_dir=target_assets,
            vlm_mode=vlm_mode, vlm_url=None, vlm_model=None, vlm_words=5,
        )
        return count, md_path.read_text(encoding="utf-8"), target_assets

    def test_postprocess_global_running_number(self):
        md = """![Cover art](raw_img_0.png)

# Combat Rules
Here is an image:
![Combat map](raw_img_1.png)
![Second map](raw_img_2.png)

## Ancient Red Dragon
![Dragon portrait](raw_img_3.png)
"""
        count, updated, assets = self._run_postprocess(md, ["raw_img_0.png", "raw_img_1.png", "raw_img_2.png", "raw_img_3.png"])
        self.assertEqual(count, 4)
        self.assertEqual(sorted(p.name for p in assets.iterdir()), [
            "001_img.png", "002_combat_rules.png", "003_combat_rules.png", "004_ancient_red_dragon.png",
        ])
        self.assertIn("![Cover art](_assets/001_img.png)", updated)
        self.assertIn("![Combat map](_assets/002_combat_rules.png)", updated)
        self.assertIn("![Dragon portrait](_assets/004_ancient_red_dragon.png)", updated)

    def test_image_number_width(self):
        self.assertEqual(rpg2md.image_number_width(1), 3)
        self.assertEqual(rpg2md.image_number_width(999), 3)
        self.assertEqual(rpg2md.image_number_width(1000), 4)
        self.assertEqual(rpg2md.image_number_width(12345), 5)

    def test_postprocess_wide_numbers_sort(self):
        raw = [f"raw_{i:05d}.png" for i in range(1000)]
        md = "# Maps\n" + "\n".join(f"![m]({n})" for n in raw) + "\n"
        count, updated, assets = self._run_postprocess(md, raw)
        names = sorted(p.name for p in assets.iterdir())
        self.assertEqual(count, 1000)
        self.assertEqual(names[0], "0001_maps.png")
        self.assertEqual(names[-1], "1000_maps.png")

    def test_postprocess_no_substring_false_match(self):
        """A link to 'img_1.png' must not match asset 'raw_img_10.png'."""
        count, updated, _ = self._run_postprocess("# Chapter\n![One](img_1.png)\n![Ten](raw_img_10.png)\n", ["raw_img_1.png", "raw_img_10.png"])
        self.assertEqual(count, 2)
        self.assertIn("![Ten](_assets/001_chapter.png)", updated)
        self.assertIn("![One](img_1.png)", updated)

    def test_postprocess_preserves_existing_captions(self):
        """Built-in captions already in the Markdown are kept; empty ones get generic text."""
        count, updated, _ = self._run_postprocess("# Chapter\n![SmolVLM caption here](pic.png)\n![](pic2.png)\n", ["pic.png", "pic2.png"])
        self.assertIn("![SmolVLM caption here](_assets/001_chapter.png)", updated)
        self.assertIn("![RPG Illustration](_assets/002_chapter.png)", updated)

    def test_server_models_and_pick(self):
        class FakeResp:
            def __init__(self, body):
                self.body = body
            def read(self):
                return self.body
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        body = json.dumps({"object": "list", "data": [{"id": "qwen-vl"}, {"id": "llava"}]}).encode()
        with mock.patch("urllib.request.urlopen", return_value=FakeResp(body)) as op:
            models = rpg2md.list_server_models("http://localhost:11434/v1/")
        self.assertEqual(models, ["qwen-vl", "llava"])
        self.assertEqual(op.call_args.args[0].full_url, "http://localhost:11434/v1/models")
        self.assertEqual(rpg2md.pick_server_model(["only-one"], interactive=False), "only-one")
        self.assertIsNone(rpg2md.pick_server_model(["a", "b"], interactive=False))
        with mock.patch("builtins.input", return_value="2"), mock.patch("builtins.print"):
            self.assertEqual(rpg2md.pick_server_model(["a", "b"], interactive=True), "b")

    def test_resolve_caption_server(self):
        args = argparse.Namespace(vlm_url=None, vlm_model=None)
        with mock.patch("builtins.print"):
            self.assertFalse(rpg2md.resolve_caption_server(args, interactive=False))
            args.vlm_url = "http://localhost:8000/v1"
            with mock.patch.object(rpg2md, "list_server_models", return_value=["gemma-vision"]):
                self.assertTrue(rpg2md.resolve_caption_server(args, interactive=False))
            self.assertEqual(args.vlm_model, "gemma-vision")
            args.vlm_model = None
            with mock.patch.object(rpg2md, "list_server_models", side_effect=OSError("refused")):
                self.assertFalse(rpg2md.resolve_caption_server(args, interactive=False))

    def test_clean_caption(self):
        self.assertEqual(rpg2md.clean_caption("This is a map or art of a forest.", 5), "A forest")
        self.assertEqual(rpg2md.clean_caption("The image shows an ancient red dragon breathing fire", 5), "An ancient red dragon breathing")
        self.assertEqual(rpg2md.clean_caption("1. Two boxes on a grid.", 5), "Two boxes on a grid")
        self.assertEqual(rpg2md.clean_caption("", 5), "")
        self.assertEqual(rpg2md.clean_caption("Green triangles<end_of_utterance>", 5), "Green triangles")

    def test_picture_description_sources(self):
        class Desc:
            text = "A red dragon"
        class Meta:
            description = Desc()
        class Item:
            meta = Meta()
            annotations = []
        self.assertEqual(rpg2md.picture_description(Item()), "A red dragon")
        class Ann:
            kind = "description"
            text = "Old style caption"
        class LegacyItem:
            meta = None
            annotations = [Ann()]
        self.assertEqual(rpg2md.picture_description(LegacyItem()), "Old style caption")

    def test_vlm_heading_fallback_keeps_granite_levels(self):
        doc = rpg2md.DoclingDocument(name="t")
        doc.add_heading("Introduction", level=1)
        doc.add_heading("Combat", level=2)
        rpg2md.set_heading_mode(rpg2md.HEADING_MODE_FALLBACK)
        rpg2md.apply_vlm_heading_levels(doc, rpg2md.HEADING_MODE_FALLBACK, Path("missing.pdf"))
        self.assertEqual(rpg2md._heading_report.get("method"), "vlm")
        _, notes = rpg2md.describe_heading_result(doc, rpg2md.HEADING_MODE_FALLBACK)
        self.assertTrue(any("Granite Docling" in n for n in notes))

    def test_headings_setting_normalization(self):
        """Preset no_headings accepts "auto" plus the old boolean true/false values."""
        self.assertEqual(rpg2md.normalize_headings_setting("auto"), "auto")
        self.assertEqual(rpg2md.normalize_headings_setting("AUTO"), "auto")
        self.assertIs(rpg2md.normalize_headings_setting(True), True)
        self.assertIs(rpg2md.normalize_headings_setting(False), False)
        self.assertEqual(rpg2md.normalize_headings_setting(None), "auto")

        temp_dir = Path(tempfile.mkdtemp())
        try:
            for raw, expected in [('"auto"', "auto"), ("true", True), ("false", False)]:
                preset = temp_dir / "p.json"
                preset.write_text('{"no_headings": %s}' % raw, encoding="utf-8")
                ns = rpg2md.load_preset_file(preset, argparse.Namespace())
                if isinstance(expected, bool):
                    self.assertIs(ns.no_headings, expected)
                else:
                    self.assertEqual(ns.no_headings, expected)
        finally:
            shutil.rmtree(temp_dir)

    def test_heading_mode_auto_detection(self):
        """Auto picks bookmarks or the numbering/font fallback; explicit on/off wins."""
        typst = rpg2md.BASE_DIR / ".notes" / "roundtrip" / "roundtrip_sample.pdf"
        nobm = rpg2md.BASE_DIR / ".notes" / "roundtrip" / "roundtrip_sample_nobookmarks.pdf"
        shadow = rpg2md.BASE_DIR / ".notes" / "heading_fix" / "in" / "compare_sample.pdf"

        with mock.patch.object(rpg2md, "pdf_has_bookmarks", side_effect=lambda p: p == "bookmarked") as bm:
            self.assertEqual(rpg2md.resolve_heading_mode("auto", "bookmarked"),
                             ("bookmarks", "Bookmarks found: using heading levels"))
            mode, note = rpg2md.resolve_heading_mode("auto", "plain")
            self.assertEqual(mode, "fallback")
            self.assertTrue(note.startswith("No bookmarks found"))
            # Explicit settings never look at bookmarks
            bm.reset_mock()
            self.assertEqual(rpg2md.resolve_heading_mode(False, "plain")[0], "forced")    # --headings
            self.assertEqual(rpg2md.resolve_heading_mode(True, "bookmarked")[0], "off")   # --no-headings
            bm.assert_not_called()

        # Real PDFs (skipped when the gitignored .notes samples are absent)
        if typst.exists() and nobm.exists() and shadow.exists():
            self.assertTrue(rpg2md.pdf_has_bookmarks(typst))
            self.assertFalse(rpg2md.pdf_has_bookmarks(nobm))
            self.assertFalse(rpg2md.pdf_has_bookmarks(shadow))
        self.assertFalse(rpg2md.pdf_has_bookmarks(Path("/nonexistent/file.pdf")))

    def test_heading_number_depth(self):
        """Section numbers give a depth; years, dice, dates and lower-case continuations do not."""
        depth = rpg2md.heading_number_depth
        self.assertEqual(depth("3 Combat"), 1)
        self.assertEqual(depth("3. Combat"), 1)
        self.assertEqual(depth("3.2 Initiative"), 2)
        self.assertEqual(depth("3.2.1 Surprise"), 3)
        self.assertEqual(depth("10.4.1.2 Deep Section"), 4)
        self.assertEqual(depth("Chapter 3: The Road"), 1)
        self.assertEqual(depth("Appendix A"), 1)
        self.assertEqual(depth("Appendix B.2 Tables"), 2)
        for text in ["Combat", "2024 Rules Update", "1d6 Damage", "12.05.2024 Release", "10 ft. radius",
                     "3 hit points", "1234 Main Street", "Chaptered Lists", "Appendices"]:
            self.assertIsNone(depth(text), text)

    def test_numbering_threshold(self):
        """Numbering needs >= 5 numbered headings, >= 60% share, and at least two depths."""
        usable = rpg2md.numbering_is_usable
        self.assertTrue(usable([1, 2, 2, 1, 2]))
        self.assertTrue(usable([1, 2, 2, 1, 2, None, None]))        # 5/7 = 71%
        self.assertFalse(usable([1, 2, 2, 1]))                      # too few
        self.assertFalse(usable([1, 2, 2, 1, 2, None, None, None, None]))  # 5/9 = 56%
        self.assertFalse(usable([1, 1, 1, 1, 1, 1]))                # one depth: looks like a numbered list
        self.assertFalse(usable([None, None, None]))
        self.assertFalse(usable([]))

    @staticmethod
    def _heading_doc(entries):
        """Build a DoclingDocument from (kind, text, level) entries."""
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import DocItemLabel

        doc = DoclingDocument(name="numbering")
        parent = None
        for kind, text, level in entries:
            if kind == "heading":
                doc.add_heading(text=text, level=level)
            elif kind == "list":
                group = doc.add_list_group()
                doc.add_list_item(text=text, parent=group, enumerated=True, marker=text.split()[0])
            elif kind == "text":
                doc.add_text(label=DocItemLabel.TEXT, text=text)
        return doc

    @staticmethod
    def _levels(doc):
        return [(i.text, i.level) for i, _ in doc.iterate_items() if isinstance(i, rpg2md.SectionHeaderItem)]

    def test_assign_levels_from_numbering(self):
        """Numbered headings take their level from the number's depth; font levels are replaced."""
        doc = self._heading_doc([
            ("heading", "1 Introduction", 2),
            ("heading", "1.1 Scope", 3),
            ("heading", "1.2 Goals", 3),
            ("heading", "2 Rules", 2),
            ("heading", "2.1 Combat", 3),
            ("heading", "2.1.1 Initiative", 4),
        ])
        report = rpg2md.assign_levels_from_numbering(doc)
        self.assertEqual(report["numbered"], 6)
        self.assertEqual([lvl for _, lvl in self._levels(doc)], [1, 2, 2, 1, 2, 3])

    def test_numbering_mixed_headings(self):
        """Unnumbered headings follow the font level of numbered ones, else the previous heading."""
        doc = self._heading_doc([
            ("heading", "Preface", 2),                 # unnumbered, font level 2 -> depth 1
            ("heading", "1 Introduction", 2),
            ("heading", "1.1 Scope", 3),
            ("heading", "Sidebar Title", 3),           # unnumbered, font level 3 -> depth 2
            ("heading", "1.2 Goals", 3),
            ("heading", "2 Rules", 2),
            ("heading", "2.1 Combat", 3),
            ("heading", "Odd Heading", 5),             # unnumbered, unknown font level -> previous level
        ])
        report = rpg2md.assign_levels_from_numbering(doc)
        self.assertEqual(report["numbered"], 5)
        self.assertEqual(report["unnumbered_font_mapped"], 2)
        self.assertEqual(report["unnumbered_nearest"], 1)
        self.assertEqual([lvl for _, lvl in self._levels(doc)], [1, 1, 2, 2, 2, 1, 2, 2])

    def test_numbering_ignores_lists_and_restarting_numbers(self):
        """List items are never promoted, and a mislabeled numbered list falls out of document order."""
        doc = self._heading_doc([
            ("heading", "1 Introduction", 2),
            ("heading", "1.1 Scope", 3),
            ("list", "1. Pick a class", 0),
            ("list", "2. Roll stats", 0),
            ("heading", "2 Rules", 2),
            ("heading", "2.1 Combat", 3),
            ("heading", "2.2 Magic", 3),
            ("heading", "1 Old Quay", 4),               # restarts at 1: a numbered list mislabeled as headings
            ("heading", "2 Lantern Quarter", 4),
            ("heading", "3 Treasure", 2),
            ("heading", "3.1 Gold", 3),
        ])
        report = rpg2md.assign_levels_from_numbering(doc)
        levels = dict(self._levels(doc))
        self.assertEqual(report["numbered"], 7)
        self.assertEqual(levels["1 Introduction"], 1)
        self.assertEqual(levels["2.2 Magic"], 2)
        self.assertEqual(levels["3.1 Gold"], 2)
        # The restarting list is not trusted: it keeps the nearest level instead of becoming depth 1
        for text in ["1 Old Quay", "2 Lantern Quarter"]:
            self.assertEqual(levels[text], 2, text)
        # List items stay list items and are not counted as headings
        from docling_core.types.doc.document import ListItem
        self.assertEqual(len([i for i, _ in doc.iterate_items() if isinstance(i, ListItem)]), 2)
        self.assertEqual(len(self._levels(doc)), 9)

    def test_numbering_not_applied_when_too_sparse(self):
        """A few numbered headings in an unnumbered document leave the font levels untouched."""
        doc = self._heading_doc([
            ("heading", "1 Overview", 2), ("heading", "Heroes", 2), ("heading", "Villains", 2),
            ("heading", "Gear", 3), ("heading", "1.1 Swords", 3), ("heading", "Magic", 2),
            ("heading", "Monsters", 2), ("heading", "Maps", 3),
        ])
        before = self._levels(doc)
        self.assertIsNone(rpg2md.assign_levels_from_numbering(doc))
        self.assertEqual(self._levels(doc), before)

    def test_flat_heading_detection_and_warning(self):
        """Five or more headings on one level are flat; auto mode warns and writes flat ## headings."""
        flat = self._heading_doc([("heading", f"Section {n}", 1) for n in range(6)])
        few = self._heading_doc([("heading", f"Section {n}", 1) for n in range(3)])
        varied = self._heading_doc([("heading", f"Section {n}", 1 + n % 2) for n in range(6)])
        self.assertTrue(rpg2md.is_flat_heading_result(flat))
        self.assertFalse(rpg2md.is_flat_heading_result(few))
        self.assertFalse(rpg2md.is_flat_heading_result(varied))

        rpg2md.set_heading_mode("bookmarks")
        use_levels, notes = rpg2md.describe_heading_result(flat, "bookmarks")
        self.assertFalse(use_levels)
        self.assertEqual(len(notes), 1)
        self.assertIn("flat", notes[0])
        self.assertIn("--headings", notes[0])
        self.assertIn("--no-headings", notes[0])
        self.assertEqual(rpg2md.describe_heading_result(varied, "bookmarks"), (True, []))
        # Explicit flags never warn and never change the output style
        self.assertEqual(rpg2md.describe_heading_result(flat, "forced"), (True, []))
        self.assertEqual(rpg2md.describe_heading_result(flat, "off"), (False, []))

    def test_fallback_method_notes(self):
        """The fallback mode reports whether numbering or font sizes decided the levels."""
        varied = self._heading_doc([("heading", f"Section {n}", 1 + n % 2) for n in range(6)])
        rpg2md.set_heading_mode("fallback")
        rpg2md._heading_report.update(method="numbering", numbered=5, total=6)
        _, notes = rpg2md.describe_heading_result(varied, "fallback")
        self.assertEqual(notes, ["Heading numbering found (5 of 6 headings numbered): using heading levels from numbers"])
        rpg2md._heading_report.clear()
        rpg2md._heading_report.update(method="font")
        _, notes = rpg2md.describe_heading_result(varied, "fallback")
        self.assertEqual(notes, ["No usable heading numbering: using font-size heading levels"])
        rpg2md.set_heading_mode("off")


    def test_heading_level_normalization(self):
        """Headings shift up so the shallowest is level 1; relative gaps are kept."""
        shifted = self._heading_doc([
            ("heading", "Top", 3), ("heading", "Sub", 4), ("heading", "Deep", 6), ("heading", "Sub 2", 4),
        ])
        self.assertEqual(rpg2md.normalize_heading_levels(shifted), 2)
        self.assertEqual([lvl for _, lvl in self._levels(shifted)], [1, 2, 4, 2])

        already = self._heading_doc([("heading", "Top", 1), ("heading", "Orphan-looking", 4)])
        self.assertEqual(rpg2md.normalize_heading_levels(already), 0)
        self.assertEqual([lvl for _, lvl in self._levels(already)], [1, 4])

        self.assertEqual(rpg2md.normalize_heading_levels(self._heading_doc([("text", "Body", 0)])), 0)

    def test_heading_level_normalization_in_result(self):
        """Normalization runs for every true-level output, including bookmarks and --headings, never for flat."""
        def doc():
            return self._heading_doc([("heading", "A", 2), ("heading", "B", 3), ("heading", "C", 2)])

        for mode in ("bookmarks", "fallback", "forced"):
            rpg2md.set_heading_mode(mode)
            d = doc()
            use_levels, notes = rpg2md.describe_heading_result(d, mode)
            self.assertTrue(use_levels, mode)
            self.assertEqual([lvl for _, lvl in self._levels(d)], [1, 2, 1], mode)
            self.assertTrue(any("shifted up by 1" in n for n in notes), mode)

        flat = self._heading_doc([("heading", f"S{n}", 3) for n in range(6)])
        use_levels, _ = rpg2md.describe_heading_result(flat, "bookmarks")
        self.assertFalse(use_levels)
        self.assertEqual([lvl for _, lvl in self._levels(flat)], [3] * 6)

        off = doc()
        self.assertEqual(rpg2md.describe_heading_result(off, "off"), (False, []))
        self.assertEqual([lvl for _, lvl in self._levels(off)], [2, 3, 2])
        rpg2md.set_heading_mode("off")

    # Real ShadowHack heading samples (titles, measured font sizes/fonts, bookmark membership).
    # The source PDF is not stored in the repo; these fixtures stand in for it.
    _SHADOWHACK_FLAT_BOOKMARKS = [
        {"title": "Contents", "level": 0, "page_no": 6},
        {"title": "Sheets & Aids", "level": 0, "page_no": 7},
        {"title": "Characters", "level": 0, "page_no": 9},
        {"title": "Dwarf", "level": 0, "page_no": 10},
        {"title": "Elf", "level": 0, "page_no": 10},
        {"title": "Goblin", "level": 0, "page_no": 10},
        {"title": "Half-Orc", "level": 0, "page_no": 10},
        {"title": "Core Lineages", "level": 0, "page_no": 10},
        {"title": "Alchemist Class", "level": 0, "page_no": 22},
        {"title": "Fighting Talents", "level": 0, "page_no": 35},
        {"title": "Magic", "level": 0, "page_no": 73},
        {"title": "Spellbooks and Canons", "level": 0, "page_no": 74},
        {"title": "Spells", "level": 0, "page_no": 84},
        {"title": "Monsters", "level": 0, "page_no": 135},
        {"title": "Monster Templates", "level": 0, "page_no": 136},
        {"title": "Monster Statistics", "level": 0, "page_no": 142},
    ]
    _SHADOWHACK_HEADINGS = [
        # text, size, font, bookmarked
        ("Contents", 33.15, "/Oldnewspaperfont", True),
        ("Sheets & Aids", 12.34, "/LUBIZL+Montserrat-Bold", True),
        ("Characters", 48.00, "/QGPETH+JSL-Blackletter", True),
        ("Dwarf", 14.10, "/LUBIZL+Montserrat-Bold", True),
        ("Elf", 14.10, "/LUBIZL+Montserrat-Bold", True),
        ("Goblin", 14.10, "/LUBIZL+Montserrat-Bold", True),
        ("Half-Orc", 14.10, "/LUBIZL+Montserrat-Bold", True),
        ("Core Lineages", 33.15, "/Oldnewspaperfont", True),
        ("Alchemist Class", 33.15, "/Oldnewspaperfont", True),
        ("Fighting Talents", 33.15, "/Oldnewspaperfont", True),
        ("One-Handed Melee Style", 12.34, "/LUBIZL+Montserrat-Bold", False),
        ("Magic", 48.00, "/QGPETH+JSL-Blackletter", True),
        ("Spellbooks and Canons", 33.15, "/Oldnewspaperfont", True),
        ("Spells", 33.15, "/Oldnewspaperfont", True),
        ("Abundant Growth", 12.34, "/LUBIZL+Montserrat-Bold", False),
        ("Acid Burst", 12.34, "/LUBIZL+Montserrat-Bold", False),
        ("Monsters", 48.00, "/QGPETH+JSL-Blackletter", True),
        ("Monster Templates", 33.15, "/Oldnewspaperfont", True),
        ("Amphibious", 12.34, "/LUBIZL+Montserrat-Bold", False),
        ("Monster Statistics", 33.15, "/Oldnewspaperfont", True),
        ("Abyssal Devourer", 12.34, "/LUBIZL+Montserrat-Bold", False),
    ]

    def _shadowhack_heading_doc(self, headings=None):
        headings = headings or self._SHADOWHACK_HEADINGS
        doc = self._heading_doc([("heading", text, 1) for text, _, _, _ in headings])
        styles = [
            rpg2md.HeadingVisualStyle(size=size, font_name=font)
            for _, size, font, _ in headings
        ]
        return doc, styles

    def test_flat_bookmark_outline_is_shallow(self):
        """A single-level outline (ShadowHack: 96 bookmarks, all depth 0) is too shallow to trust."""
        self.assertTrue(rpg2md.outline_is_too_shallow(self._SHADOWHACK_FLAT_BOOKMARKS))
        nested = [
            {"title": "Characters", "level": 0},
            {"title": "Dwarf", "level": 1},
            {"title": "Elf", "level": 1},
            {"title": "Magic", "level": 0},
            {"title": "Spells", "level": 1},
        ]
        self.assertFalse(rpg2md.outline_is_too_shallow(nested))
        self.assertFalse(rpg2md.outline_is_too_shallow([]))
        self.assertFalse(rpg2md.outline_is_too_shallow(None))

    def test_flat_bookmarks_blend_with_font_size(self):
        """Flat bookmarks must not dump every bookmarked heading to H1 or unmatched ones to H5/H6."""
        doc, styles = self._shadowhack_heading_doc()
        # Simulate Docling's current bookmark pass: every matched bookmark is H1, unmatched H5/H6.
        for item, (_, _, _, bookmarked) in zip(
            [i for i, _ in doc.iterate_items() if isinstance(i, rpg2md.SectionHeaderItem)],
            self._SHADOWHACK_HEADINGS,
        ):
            item.level = 1 if bookmarked else 5

        changed = rpg2md.refine_heading_levels(
            doc, outline=self._SHADOWHACK_FLAT_BOOKMARKS, styles=styles
        )
        self.assertTrue(changed)
        levels = dict(self._levels(doc))
        used = set(levels.values())
        self.assertTrue(used <= {1, 2, 3, 4}, used)
        self.assertNotIn(5, used)
        self.assertNotIn(6, used)
        # Chapter-sized titles stay at the top; ancestry names sit under Characters.
        self.assertEqual(levels["Characters"], 1)
        self.assertEqual(levels["Magic"], 1)
        self.assertEqual(levels["Monsters"], 1)
        self.assertLess(levels["Characters"], levels["Dwarf"])
        self.assertLess(levels["Characters"], levels["Core Lineages"])
        self.assertEqual(levels["Dwarf"], levels["Elf"])
        self.assertEqual(levels["Spells"], levels["Spellbooks and Canons"])
        self.assertLess(levels["Magic"], levels["Spells"])
        self.assertLess(levels["Spells"], levels["Abundant Growth"])
        self.assertLess(levels["Monsters"], levels["Monster Templates"])
        self.assertLess(levels["Monster Templates"], levels["Amphibious"])
        # No consecutive jump such as H1 straight to H5, or H1 to H3 with nothing between.
        ordered = [lvl for _, lvl in self._levels(doc)]
        for prev, cur in zip(ordered, ordered[1:]):
            self.assertLessEqual(cur, prev + 1, (prev, cur, ordered))

    def test_nested_bookmarks_keep_bookmark_levels(self):
        """A properly nested outline still wins; font ranking must not rewrite those levels."""
        nested = [
            {"title": "Characters", "level": 0, "page_no": 9},
            {"title": "Dwarf", "level": 1, "page_no": 10},
            {"title": "Elf", "level": 1, "page_no": 10},
            {"title": "Core Lineages", "level": 1, "page_no": 10},
            {"title": "Magic", "level": 0, "page_no": 73},
            {"title": "Spells", "level": 1, "page_no": 84},
            {"title": "Abundant Growth", "level": 2, "page_no": 84},
        ]
        headings = [
            ("Characters", 48.00, "/QGPETH+JSL-Blackletter", True),
            ("Dwarf", 14.10, "/LUBIZL+Montserrat-Bold", True),
            ("Elf", 14.10, "/LUBIZL+Montserrat-Bold", True),
            ("Core Lineages", 33.15, "/Oldnewspaperfont", True),
            ("Magic", 48.00, "/QGPETH+JSL-Blackletter", True),
            ("Spells", 33.15, "/Oldnewspaperfont", True),
            ("Abundant Growth", 12.34, "/LUBIZL+Montserrat-Bold", True),
        ]
        doc, styles = self._shadowhack_heading_doc(headings)
        expected = [1, 2, 2, 2, 1, 2, 3]
        for item, level in zip(
            [i for i, _ in doc.iterate_items() if isinstance(i, rpg2md.SectionHeaderItem)],
            expected,
        ):
            item.level = level
        changed = rpg2md.refine_heading_levels(doc, outline=nested, styles=styles)
        self.assertFalse(changed)
        self.assertEqual([lvl for _, lvl in self._levels(doc)], expected)

    def test_unbookmarked_headings_rank_by_font_relative_to_bookmarks(self):
        """Spell and monster names missing from a flat outline follow nearby bookmarked sizes."""
        doc, styles = self._shadowhack_heading_doc()
        rpg2md.refine_heading_levels(
            doc, outline=self._SHADOWHACK_FLAT_BOOKMARKS, styles=styles
        )
        levels = dict(self._levels(doc))
        # Same Montserrat-Bold size as Dwarf, but not bookmarked: still ranked with that cluster,
        # not dropped to the deepest Markdown level.
        self.assertEqual(levels["Abundant Growth"], levels["Acid Burst"])
        self.assertEqual(levels["Amphibious"], levels["Abyssal Devourer"])
        self.assertGreaterEqual(levels["Abundant Growth"], levels["Spells"])
        self.assertLessEqual(levels["Abundant Growth"], 4)
        self.assertLessEqual(levels["One-Handed Melee Style"], 4)
        # Bookmarked Dwarf and unbookmarked spell titles share a font cluster, so they share a
        # rank unless a bookmark hint lifts the bookmarked heading.
        self.assertLessEqual(abs(levels["Dwarf"] - levels["Abundant Growth"]), 1)

    def test_no_bookmark_fallback_still_uses_numbering_then_fonts(self):
        """Without bookmarks the existing numbering rule still decides levels."""
        doc = self._heading_doc([
            ("heading", "1 Introduction", 2),
            ("heading", "1.1 Scope", 3),
            ("heading", "1.2 Goals", 3),
            ("heading", "2 Rules", 2),
            ("heading", "2.1 Combat", 3),
            ("heading", "2.1.1 Initiative", 4),
        ])
        styles = [
            rpg2md.HeadingVisualStyle(size=18.0, font_name="Times-Bold"),
            rpg2md.HeadingVisualStyle(size=14.0, font_name="Times-Bold"),
            rpg2md.HeadingVisualStyle(size=14.0, font_name="Times-Bold"),
            rpg2md.HeadingVisualStyle(size=18.0, font_name="Times-Bold"),
            rpg2md.HeadingVisualStyle(size=14.0, font_name="Times-Bold"),
            rpg2md.HeadingVisualStyle(size=12.0, font_name="Times-Bold"),
        ]
        changed = rpg2md.refine_heading_levels(doc, outline=None, styles=styles)
        self.assertFalse(changed)
        report = rpg2md.assign_levels_from_numbering(doc)
        self.assertEqual(report["numbered"], 6)
        self.assertEqual([lvl for _, lvl in self._levels(doc)], [1, 2, 2, 1, 2, 3])

        # Font-only fallback (no outline, numbering unused): larger type is a higher heading.
        font_doc = self._heading_doc([
            ("heading", "Characters", 1),
            ("heading", "Dwarf", 1),
            ("heading", "Core Lineages", 1),
            ("heading", "Magic", 1),
            ("heading", "Spells", 1),
            ("heading", "Abundant Growth", 1),
        ])
        font_styles = [
            rpg2md.HeadingVisualStyle(size=48.00, font_name="/QGPETH+JSL-Blackletter"),
            rpg2md.HeadingVisualStyle(size=14.10, font_name="/LUBIZL+Montserrat-Bold"),
            rpg2md.HeadingVisualStyle(size=33.15, font_name="/Oldnewspaperfont"),
            rpg2md.HeadingVisualStyle(size=48.00, font_name="/QGPETH+JSL-Blackletter"),
            rpg2md.HeadingVisualStyle(size=33.15, font_name="/Oldnewspaperfont"),
            rpg2md.HeadingVisualStyle(size=12.34, font_name="/LUBIZL+Montserrat-Bold"),
        ]
        self.assertTrue(rpg2md.refine_heading_levels(font_doc, outline=[], styles=font_styles))
        font_levels = dict(self._levels(font_doc))
        self.assertEqual(font_levels["Characters"], 1)
        self.assertEqual(font_levels["Magic"], 1)
        self.assertLess(font_levels["Characters"], font_levels["Core Lineages"])
        self.assertLessEqual(font_levels["Core Lineages"], font_levels["Dwarf"])
        self.assertLess(font_levels["Spells"], font_levels["Abundant Growth"])
        used = set(font_levels.values())
        self.assertTrue(used <= {1, 2, 3, 4})
        ordered = [lvl for _, lvl in self._levels(font_doc)]
        for prev, cur in zip(ordered, ordered[1:]):
            self.assertLessEqual(cur, prev + 1)

    def test_heading_levels_capped_and_gaps_closed(self):
        """Normal output stays in H1-H4 and does not keep unused levels such as H1 then H5."""
        doc = self._heading_doc([
            ("heading", "Part", 1),
            ("heading", "Deep", 5),
            ("heading", "Deeper", 6),
            ("heading", "Also Deep", 5),
        ])
        rpg2md.compact_heading_levels(doc, max_level=4)
        self.assertEqual([lvl for _, lvl in self._levels(doc)], [1, 2, 3, 2])

    def test_granite_forced_headings_use_digital_fonts_when_bookmarks_are_flat(self):
        """--headings on granite-v2 used to leave every heading at H1; digital fonts now rank them."""
        doc = self._heading_doc([
            ("heading", "Characters", 1),
            ("heading", "Dwarf", 1),
            ("heading", "Core Lineages", 1),
            ("heading", "Spells", 1),
            ("heading", "Abundant Growth", 1),
        ])
        styles = [
            rpg2md.HeadingVisualStyle(size=48.00, font_name="/QGPETH+JSL-Blackletter"),
            rpg2md.HeadingVisualStyle(size=14.10, font_name="/LUBIZL+Montserrat-Bold"),
            rpg2md.HeadingVisualStyle(size=33.15, font_name="/Oldnewspaperfont"),
            rpg2md.HeadingVisualStyle(size=33.15, font_name="/Oldnewspaperfont"),
            rpg2md.HeadingVisualStyle(size=12.34, font_name="/LUBIZL+Montserrat-Bold"),
        ]
        outline = [
            {"title": "Characters", "level": 0},
            {"title": "Dwarf", "level": 0},
            {"title": "Core Lineages", "level": 0},
            {"title": "Spells", "level": 0},
        ]
        with mock.patch.object(rpg2md, "read_pdf_outline", return_value=outline), \
             mock.patch.object(rpg2md, "pdf_has_digital_font_layer", return_value=True), \
             mock.patch.object(rpg2md, "heading_styles_from_pdf", return_value=styles), \
             mock.patch(
                 "docling.models.stages.heading_hierarchy.heading_hierarchy_model.HeadingHierarchyModel.assign_heading_levels",
                 side_effect=lambda document, parsed_pages=None, outline=None: document,
             ):
            rpg2md.apply_vlm_heading_levels(doc, rpg2md.HEADING_MODE_FORCED, Path("shadowhack.pdf"))
        levels = dict(self._levels(doc))
        self.assertEqual(levels["Characters"], 1)
        self.assertLess(levels["Characters"], levels["Dwarf"])
        self.assertLess(levels["Spells"], levels["Abundant Growth"])
        self.assertTrue(set(levels.values()) <= {1, 2, 3, 4})
        self.assertGreater(len(set(levels.values())), 1)

    def test_granite_forced_headings_on_scan_keep_bookmark_pass_only(self):
        """A scanned PDF has no digital fonts, so Granite keeps the bookmark/numbering pass."""
        doc = self._heading_doc([
            ("heading", "Characters", 1),
            ("heading", "Dwarf", 1),
        ])
        outline = [{"title": "Characters", "level": 0}, {"title": "Dwarf", "level": 0}]

        def assign_all_h1(document, parsed_pages=None, outline=None):
            for item, _ in document.iterate_items():
                if isinstance(item, rpg2md.SectionHeaderItem):
                    item.level = 1
            return document

        with mock.patch.object(rpg2md, "read_pdf_outline", return_value=outline), \
             mock.patch.object(rpg2md, "pdf_has_digital_font_layer", return_value=False), \
             mock.patch.object(rpg2md, "heading_styles_from_pdf") as styles, \
             mock.patch(
                 "docling.models.stages.heading_hierarchy.heading_hierarchy_model.HeadingHierarchyModel.assign_heading_levels",
                 side_effect=assign_all_h1,
             ):
            rpg2md.apply_vlm_heading_levels(doc, rpg2md.HEADING_MODE_FORCED, Path("scan.pdf"))
        styles.assert_not_called()
        self.assertEqual([lvl for _, lvl in self._levels(doc)], [1, 1])

    def test_cleanup_markdown_text_unmapped_glyphs(self):
        clean = rpg2md.cleanup_markdown_text
        self.assertEqual(clean("| Introduction\x08\ufffd\ufffd\ufffd\ufffd | 5 |"), "| Introduction | 5 |")
        self.assertEqual(clean("Back!\x08\ufffd\ufffd\ufffd6"), "Back! 6")
        self.assertEqual(clean("a\x03b\x07c\td\n"), "abc\td\n")

    def test_cleanup_markdown_text(self):
        """Decode leaked HTML entities and drop soft hyphens, but not in code or table pipes."""
        clean = rpg2md.cleanup_markdown_text
        self.assertEqual(clean("the future of D&amp;D!"), "the future of D&D!")
        self.assertEqual(clean("(&lt;30% practicing) &gt; x"), "(<30% practicing) > x")
        self.assertEqual(clean("&quot;q&quot; &#169;"), '"q" \u00a9')
        self.assertEqual(clean("unknown &notanentity; stays"), "unknown &notanentity; stays")
        # Code blocks and inline code untouched
        self.assertEqual(clean("`a &amp; b`"), "`a &amp; b`")
        self.assertEqual(clean("```\n&amp;\n```"), "```\n&amp;\n```")
        # Table pipes stay escaped
        self.assertEqual(clean("| a &#124; b | D&amp;D |"), "| a &#124; b | D&D |")
        self.assertEqual(clean("| a &#x7C; b |"), "| a &#x7C; b |")
        # Soft hyphen plus stray space at a line break
        self.assertEqual(clean("they built breakwa\u00ad ters, warehouses"), "they built breakwaters, warehouses")
        self.assertEqual(clean("breakwa\u00adters"), "breakwaters")
        self.assertEqual(clean("`x\u00ad y`"), "`x\u00ad y`")

    def test_true_heading_levels_serializer(self):
        """With --headings, Markdown headings use '#' x SectionHeaderItem.level; a title stays '#'."""
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import ImageRefMode

        doc = DoclingDocument(name="headings")
        doc.add_title(text="Book Title")
        for level in range(1, 7):
            doc.add_heading(text=f"Level {level}", level=level)

        temp_dir = Path(tempfile.mkdtemp())
        try:
            default_md = temp_dir / "default.md"
            doc.save_as_markdown(filename=default_md, artifacts_dir=temp_dir / "a", image_mode=ImageRefMode.PLACEHOLDER)
            true_md = temp_dir / "true.md"
            rpg2md.save_markdown_true_heading_levels(
                doc=doc, filename=true_md, artifacts_dir=temp_dir / "b", image_mode=ImageRefMode.PLACEHOLDER
            )
            default_heads = [l for l in default_md.read_text(encoding="utf-8").splitlines() if l.startswith("#")]
            true_heads = [l for l in true_md.read_text(encoding="utf-8").splitlines() if l.startswith("#")]
        finally:
            shutil.rmtree(temp_dir)

        # Docling default: level + 1 hashes, levels 5 and 6 both ######
        self.assertEqual(default_heads, ["# Book Title", "## Level 1", "### Level 2", "#### Level 3",
                                         "##### Level 4", "###### Level 5", "###### Level 6"])
        # True levels: '#' x level, clamped to 6; title stays '#'
        self.assertEqual(true_heads, ["# Book Title", "# Level 1", "## Level 2", "### Level 3",
                                      "#### Level 4", "##### Level 5", "###### Level 6"])


class TestNoImagesMarkdown(unittest.TestCase):
    """--no-images / Keep images? No must omit pictures without leaving placeholders or extra blanks."""

    def _save(self, doc, image_mode, true_levels=False):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        md_path = temp_dir / "out.md"
        rpg2md.save_markdown(
            doc=doc,
            filename=md_path,
            artifacts_dir=temp_dir / "assets",
            image_mode=image_mode,
            true_levels=true_levels,
        )
        return md_path.read_text(encoding="utf-8")

    def _doc_with_pictures(self):
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import DocItemLabel

        doc = DoclingDocument(name="no-images")
        doc.add_heading(text="Combat", level=1)
        doc.add_text(label=DocItemLabel.TEXT, text="Roll initiative.")
        doc.add_picture()
        doc.add_text(label=DocItemLabel.TEXT, text="Then attack.")
        doc.add_picture()
        doc.add_picture()
        doc.add_heading(text="Loot", level=1)
        doc.add_picture()
        doc.add_text(label=DocItemLabel.TEXT, text="Take the gold.")
        return doc

    def test_no_images_omits_placeholders(self):
        from docling_core.types.doc import ImageRefMode

        md = self._save(self._doc_with_pictures(), ImageRefMode.PLACEHOLDER)
        self.assertNotIn("<!-- image -->", md)
        self.assertNotIn("![", md)

    def test_no_images_keeps_normal_spacing_around_removed_pictures(self):
        from docling_core.types.doc import ImageRefMode

        md = self._save(self._doc_with_pictures(), ImageRefMode.PLACEHOLDER)
        self.assertEqual(
            md,
            "## Combat\n\nRoll initiative.\n\nThen attack.\n\n## Loot\n\nTake the gold.",
        )
        self.assertNotIn("\n\n\n", md)

    def test_no_images_pictures_at_start_and_end(self):
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import DocItemLabel, ImageRefMode

        doc = DoclingDocument(name="edges")
        doc.add_picture()
        doc.add_text(label=DocItemLabel.TEXT, text="Body text.")
        doc.add_picture()
        md = self._save(doc, ImageRefMode.PLACEHOLDER)
        self.assertEqual(md, "Body text.")
        self.assertNotIn("<!-- image -->", md)

    def test_no_images_preserves_lists_tables_and_code(self):
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import DocItemLabel, ImageRefMode, TableCell, TableData

        doc = DoclingDocument(name="blocks")
        group = doc.add_list_group()
        doc.add_list_item(text="Sword", parent=group)
        doc.add_picture()
        doc.add_list_item(text="Shield", parent=group)
        cells = [
            TableCell(text="A", start_row_offset_idx=0, end_row_offset_idx=1,
                      start_col_offset_idx=0, end_col_offset_idx=1, column_header=True),
            TableCell(text="B", start_row_offset_idx=0, end_row_offset_idx=1,
                      start_col_offset_idx=1, end_col_offset_idx=2, column_header=True),
            TableCell(text="1", start_row_offset_idx=1, end_row_offset_idx=2,
                      start_col_offset_idx=0, end_col_offset_idx=1),
            TableCell(text="2", start_row_offset_idx=1, end_row_offset_idx=2,
                      start_col_offset_idx=1, end_col_offset_idx=2),
        ]
        doc.add_picture()
        doc.add_table(data=TableData(num_rows=2, num_cols=2, table_cells=cells))
        doc.add_picture()
        doc.add_code(text="print('hi')")
        doc.add_picture()
        doc.add_text(label=DocItemLabel.TEXT, text="After code.")
        md = self._save(doc, ImageRefMode.PLACEHOLDER)
        self.assertNotIn("<!-- image -->", md)
        self.assertNotIn("\n\n\n", md)
        self.assertEqual(
            md,
            "- Sword\n- Shield\n\n|   A |   B |\n|-----|-----|\n|   1 |   2 |\n\n```\nprint('hi')\n```\n\nAfter code.",
        )

    def test_no_images_true_heading_levels_also_omit_placeholders(self):
        from docling_core.types.doc import ImageRefMode

        md = self._save(self._doc_with_pictures(), ImageRefMode.PLACEHOLDER, true_levels=True)
        self.assertNotIn("<!-- image -->", md)
        self.assertEqual(
            md,
            "# Combat\n\nRoll initiative.\n\nThen attack.\n\n# Loot\n\nTake the gold.",
        )

    def test_keeping_images_still_writes_markdown_images(self):
        from PIL import Image
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import DocItemLabel, ImageRef, ImageRefMode

        doc = DoclingDocument(name="keep-images")
        doc.add_text(label=DocItemLabel.TEXT, text="Before.")
        doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (8, 8), (200, 40, 40)), dpi=72))
        doc.add_text(label=DocItemLabel.TEXT, text="After.")
        md = self._save(doc, ImageRefMode.REFERENCED)
        self.assertIn("Before.", md)
        self.assertIn("After.", md)
        self.assertRegex(md, r"!\[Image\]\([^)]+\.png\)")
        self.assertNotIn("<!-- image -->", md)


def _build_pdf(pages):
    """Build a tiny PDF. pages: list of dicts with optional 'image' (True = page-sized image) and
    'text' (render mode int, or None for no text). Returns bytes."""
    objects = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    img_data = bytes([200, 180, 150]) * (4 * 4)
    image = add(b"<< /Type /XObject /Subtype /Image /Width 4 /Height 4 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length "
                + str(len(img_data)).encode() + b" >>\nstream\n" + img_data + b"\nendstream")
    page_ids = []
    pages_placeholder = add(b"")  # filled below
    for p in pages:
        ops = b""
        if p.get("image"):
            ops += b"q 612 0 0 792 0 0 cm /Im1 Do Q\n"
        if p.get("text") is not None:
            ops += b"BT /F1 24 Tf " + str(p["text"]).encode() + b" Tr 72 700 Td (Chapter One: Combat Rules) Tj ET\n"
        content = add(b"<< /Length " + str(len(ops)).encode() + b" >>\nstream\n" + ops + b"endstream")
        page_ids.append(add(
            b"<< /Type /Page /Parent " + str(pages_placeholder).encode() + b" 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 " + str(font).encode() + b" 0 R >> /XObject << /Im1 " + str(image).encode()
            + b" 0 R >> >> /Contents " + str(content).encode() + b" 0 R >>"
        ))
    kids = b" ".join(str(i).encode() + b" 0 R" for i in page_ids)
    objects[pages_placeholder - 1] = b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(page_ids)).encode() + b" >>"
    catalog = add(b"<< /Type /Catalog /Pages " + str(pages_placeholder).encode() + b" 0 R >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root " + str(catalog).encode() + b" 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n"
    return bytes(out)


class TestPdfTypeDetection(unittest.TestCase):

    def _detect(self, pages):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        pdf = temp_dir / "t.pdf"
        pdf.write_bytes(_build_pdf(pages))
        return rpg2md.detect_pdf_type(pdf)

    def test_classify_page_objects(self):
        area = 612 * 792
        self.assertEqual(rpg2md.classify_page_objects(area, [], []), "blank")
        self.assertEqual(rpg2md.classify_page_objects(area, [area], []), "scan")
        self.assertEqual(rpg2md.classify_page_objects(area, [area], [3, 3]), "scan")
        self.assertEqual(rpg2md.classify_page_objects(area, [area], [3, 0]), "digital")
        self.assertEqual(rpg2md.classify_page_objects(area, [area * 0.3], []), "digital")
        self.assertEqual(rpg2md.classify_page_objects(area, [], [0]), "digital")

    def test_classify_pdf_pages(self):
        self.assertEqual(rpg2md.classify_pdf_pages(["scan", "scan", "digital"]), "scanned")
        self.assertEqual(rpg2md.classify_pdf_pages(["digital", "digital", "scan"]), "digital")
        self.assertEqual(rpg2md.classify_pdf_pages(["blank", "scan"]), "scanned")
        self.assertEqual(rpg2md.classify_pdf_pages(["blank"]), "digital")
        self.assertEqual(rpg2md.classify_pdf_pages([]), "digital")

    def test_detect_digital_text(self):
        self.assertEqual(self._detect([{"text": 0}, {"text": 0}]), "digital")

    def test_detect_digital_text_over_background_art(self):
        """Visible text over a page-sized background image is still a digital PDF."""
        self.assertEqual(self._detect([{"image": True, "text": 0}] * 2), "digital")

    def test_detect_image_only_scan(self):
        self.assertEqual(self._detect([{"image": True}] * 3), "scanned")

    def test_detect_ocr_text_layer_scan(self):
        """An invisible OCR text layer (render mode 3) over the page image counts as scanned."""
        self.assertEqual(self._detect([{"image": True, "text": 3}] * 3), "scanned")

    def test_detect_unreadable_defaults_to_digital(self):
        self.assertEqual(rpg2md.detect_pdf_type(Path("/nonexistent/file.pdf")), "digital")


class TestStoreWatermarkRemoval(unittest.TestCase):
    WM = "Brian Umberger (Order #28754527)"

    def test_detects_line_repeated_on_most_pages(self):
        pages = [[self.WM, f"{n} PROWLERS PARAGONS"] for n in range(1, 11)]
        self.assertEqual(rpg2md.find_watermark_lines(pages), [self.WM])

    def test_running_headers_with_page_numbers_are_not_watermarks(self):
        pages = [[f"{n} PROWLERS PARAGONS", f"PROWLERS PARAGONS {n + 1}"] for n in range(1, 11)]
        self.assertEqual(rpg2md.find_watermark_lines(pages), [])

    def test_page_numbers_alone_are_ignored(self):
        for label in ("12", "- 7 -", "Page 3", "iv", "12 / 195"):
            self.assertEqual(rpg2md.find_watermark_lines([[label]] * 6), [], label)

    def test_thresholds(self):
        # Fewer than half the pages: not a watermark.
        pages = [[self.WM] if n < 4 else [f"Chapter {n}"] for n in range(10)]
        self.assertEqual(rpg2md.find_watermark_lines(pages), [])
        # Exactly half the pages is enough.
        pages = [[self.WM] if n < 5 else [f"Chapter {n}"] for n in range(10)]
        self.assertEqual(rpg2md.find_watermark_lines(pages), [self.WM])
        # At least 3 pages, even in a short PDF.
        self.assertEqual(rpg2md.find_watermark_lines([[self.WM]] * 2), [])
        self.assertEqual(rpg2md.find_watermark_lines([[self.WM]] * 3), [self.WM])

    def test_counted_once_per_page_and_whitespace_normalized(self):
        pages = [[self.WM, "  Brian   Umberger (Order #28754527) "]] * 2 + [[], [], []]
        self.assertEqual(rpg2md.find_watermark_lines(pages), [])
        pages = [["Brian   Umberger (Order #28754527)"]] * 4 + [[]]
        self.assertEqual(rpg2md.find_watermark_lines(pages), [self.WM])

    def test_scanned_pdf_without_text_and_unreadable_pdf(self):
        self.assertEqual(rpg2md.find_watermark_lines([[], [], [], []]), [])
        self.assertEqual(rpg2md.detect_store_watermarks(Path("/nonexistent/file.pdf")), [])

    def test_remove_standalone_lines_and_collapse_blanks(self):
        md = f"{self.WM}\n\n# Title\n\nText.\n\n![Image](_assets/001_img.png)\n\n{self.WM}\n\n# NEXT\n"
        out, removed = rpg2md.remove_watermark_lines(md, [self.WM])
        self.assertEqual(out, "# Title\n\nText.\n\n![Image](_assets/001_img.png)\n\n# NEXT\n")
        self.assertEqual(removed, {self.WM: 2})

    def test_remove_at_end_of_file(self):
        md = f"DESCRIPTION\n\n{self.WM}\n\nPROWLERS\n"
        out, removed = rpg2md.remove_watermark_lines(md, [self.WM])
        self.assertEqual(out, "DESCRIPTION\n\nPROWLERS\n")
        md = f"DESCRIPTION\n\n{self.WM}\n"
        self.assertEqual(rpg2md.remove_watermark_lines(md, [self.WM])[0], "DESCRIPTION\n")

    def test_partial_matches_and_other_lines_are_kept(self):
        md = f"Thanks to B.A. Umberger and others.\nPurchased by {self.WM} today.\n{self.WM} extra\n"
        out, removed = rpg2md.remove_watermark_lines(md, [self.WM])
        self.assertEqual(out, md)
        self.assertEqual(removed, {})

    def test_tables_only_when_row_is_only_the_watermark(self):
        md = f"| A | B |\n|---|---|\n| {self.WM} |  |\n| x | {self.WM} |\n"
        out, removed = rpg2md.remove_watermark_lines(md, [self.WM])
        self.assertEqual(out, f"| A | B |\n|---|---|\n| x | {self.WM} |\n")
        self.assertEqual(removed, {self.WM: 1})

    def test_code_blocks_left_alone_and_blank_runs_elsewhere_kept(self):
        fence = chr(96) * 3
        md = f"A\n\n\n\nB\n\n{fence}\n{self.WM}\n{fence}\n\n{self.WM}\n\nC\n"
        out, removed = rpg2md.remove_watermark_lines(md, [self.WM])
        self.assertEqual(out, f"A\n\n\n\nB\n\n{fence}\n{self.WM}\n{fence}\n\nC\n")
        self.assertEqual(removed, {self.WM: 1})

    def test_no_watermarks_changes_nothing(self):
        md = "A\n\n\n\nB\n"
        self.assertEqual(rpg2md.remove_watermark_lines(md, []), (md, {}))

    def test_console_label_hides_order_number(self):
        self.assertEqual(rpg2md.format_watermark_for_console(self.WM), "Brian Umberger (Order #…)")
        self.assertEqual(rpg2md.format_watermark_for_console("Licensed to Jane"), "Licensed to Jane")


def _build_watermark_pdf(pages: int = 4, watermark: str = "Brian Umberger (Order #28754527)"):
    """Tiny PDF: each page has body text, a page number and the watermark at the bottom.
    Page 2 also has the same watermark text at the top."""
    objects = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_placeholder = add(b"")
    escaped = watermark.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    kids = []
    for i in range(pages):
        ops = (f"BT /F1 10 Tf 72 700 Td (Chapter text on page {i + 1}) Tj ET\n"
               f"BT /F1 8 Tf 560 15 Td ({i + 1}) Tj ET\n"
               f"BT /F1 6 Tf 5 5 Td ({escaped}) Tj ET\n").encode()
        if i == 1:
            ops += f"BT /F1 6 Tf 5 780 Td ({escaped}) Tj ET\n".encode()
        content = add(b"<< /Length " + str(len(ops)).encode() + b" >>\nstream\n" + ops + b"endstream")
        kids.append(add(
            b"<< /Type /Page /Parent " + str(pages_placeholder).encode() + b" 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 " + str(font).encode() + b" 0 R >> >> /Contents "
            + str(content).encode() + b" 0 R >>"
        ))
    objects[pages_placeholder - 1] = (b"<< /Type /Pages /Kids [" + b" ".join(str(k).encode() + b" 0 R" for k in kids)
                                      + b"] /Count " + str(pages).encode() + b" >>")
    catalog = add(b"<< /Type /Catalog /Pages " + str(pages_placeholder).encode() + b" 0 R >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root " + str(catalog).encode()
            + b" 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n")
    return bytes(out)


class TestWatermarkObjectRemoval(unittest.TestCase):
    WM = "Brian Umberger (Order #28754527)"

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp_dir)
        self.pdf = self.temp_dir / "book.pdf"
        self.pdf.write_bytes(_build_watermark_pdf())

    def _page_texts(self, path):
        import pypdfium2
        doc = pypdfium2.PdfDocument(str(path))
        try:
            texts = []
            for i in range(len(doc)):
                page = doc[i]
                tp = page.get_textpage()
                texts.append(tp.get_text_range())
                tp.close()
                page.close()
            return texts
        finally:
            doc.close()

    def test_detects_watermark_in_synthetic_pdf(self):
        self.assertEqual(rpg2md.detect_store_watermarks(self.pdf), [self.WM])

    def test_removes_watermark_objects_in_edge_strips_only(self):
        dest = self.temp_dir / "clean.pdf"
        pages, boxes = rpg2md.make_pdf_without_watermark_objects(self.pdf, [self.WM], dest)
        self.assertEqual(pages, {self.WM: 4})
        self.assertEqual(sorted(boxes), [1, 2, 3, 4])
        self.assertEqual(len(boxes[2]), 2)  # bottom and top
        texts = self._page_texts(dest)
        self.assertTrue(all(self.WM not in t for t in texts))
        for i, t in enumerate(texts, 1):
            self.assertIn(f"Chapter text on page {i}", t)
            self.assertIn(str(i), t)
        # Original PDF untouched.
        self.assertEqual(self.pdf.read_bytes(), _build_watermark_pdf())

    def test_other_text_is_not_removed(self):
        dest = self.temp_dir / "clean.pdf"
        pages, boxes = rpg2md.make_pdf_without_watermark_objects(self.pdf, ["Something else"], dest)
        self.assertEqual(pages, {})
        self.assertFalse(dest.exists())

    def test_unreadable_pdf_raises_for_fallback(self):
        with self.assertRaises(Exception):
            rpg2md.make_pdf_without_watermark_objects(self.temp_dir / "missing.pdf", [self.WM], self.temp_dir / "x.pdf")

    def test_image_cleaning_without_boxes_changes_nothing(self):
        self.assertEqual(rpg2md.clean_watermarks_from_images(None, self.temp_dir, self.pdf, {}), 0)


def _pdf_escape(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_styled_pdf(pages):
    """Build a digital PDF. pages: list of lines; each line is a list of (text, basefont) runs."""
    objects = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_ids = {}
    page_ids = []
    pages_placeholder = add(b"")
    for lines in pages:
        ops = []
        y = 720
        used = []
        for line in lines:
            x = 72
            for text, basefont in line:
                if basefont not in font_ids:
                    font_ids[basefont] = add(
                        b"<< /Type /Font /Subtype /Type1 /BaseFont /" + basefont.encode() + b" >>"
                    )
                used.append(basefont)
                ops.append(
                    f"BT /F{font_ids[basefont]} 12 Tf {x} {y} Td ({_pdf_escape(text)}) Tj ET"
                )
                x += max(8, len(text) * 7)
            y -= 18
        content_ops = ("\n".join(ops) + "\n").encode()
        content = add(b"<< /Length " + str(len(content_ops)).encode() + b" >>\nstream\n" + content_ops + b"endstream")
        fonts = b" ".join(
            b"/F" + str(font_ids[name]).encode() + b" " + str(font_ids[name]).encode() + b" 0 R"
            for name in dict.fromkeys(used)
        )
        page_ids.append(add(
            b"<< /Type /Page /Parent " + str(pages_placeholder).encode() + b" 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << " + fonts + b" >> >> /Contents " + str(content).encode() + b" 0 R >>"
        ))
    kids = b" ".join(str(i).encode() + b" 0 R" for i in page_ids)
    objects[pages_placeholder - 1] = b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(len(page_ids)).encode() + b" >>"
    catalog = add(b"<< /Type /Catalog /Pages " + str(pages_placeholder).encode() + b" 0 R >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root " + str(catalog).encode() + b" 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n"
    return bytes(out)


def _save_doc_markdown(doc):
    temp_dir = Path(tempfile.mkdtemp())
    try:
        md_path = temp_dir / "out.md"
        from docling_core.types.doc import ImageRefMode
        rpg2md.save_markdown(doc, md_path, temp_dir / "assets", ImageRefMode.PLACEHOLDER)
        return md_path.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(temp_dir)


class TestFontNameStyle(unittest.TestCase):
    """Font-name bold/italic detection, including the RPG book samples and the Blackletter trap."""

    def test_subset_prefix_and_bold_names(self):
        for name in (
            "/AEDLIR+ArialNarrow-Bold",
            "/AGUUSY+Montserrat-Bold",
            "/UWNFUC+Arial-BoldMT",
            "Helvetica-Bold",
            "Times-BoldItalic",
        ):
            bold, italic = rpg2md.font_name_style(name)
            self.assertTrue(bold, name)
            if "Italic" in name or "Oblique" in name:
                self.assertTrue(italic, name)

    def test_italic_names(self):
        for name in (
            "/FEECWD+MontserratItalic-Italic",
            "/OLSTAK+ArialNarrow-Italic",
            "Helvetica-Oblique",
        ):
            bold, italic = rpg2md.font_name_style(name)
            self.assertFalse(bold, name)
            self.assertTrue(italic, name)

    def test_black_weight_is_bold_blackletter_is_not(self):
        self.assertEqual(rpg2md.font_name_style("/SIGRXN+Montserrat-Black"), (True, False))
        self.assertEqual(rpg2md.font_name_style("/BZERRH+JSL-Blackletter"), (False, False))
        self.assertEqual(rpg2md.font_name_style("JSL-Blackletter"), (False, False))

    def test_regular_and_medium_are_not_bold(self):
        for name in (
            "/HCIZBB+Montserrat-Medium",
            "/NGMTVR+ArialNarrow",
            "/VWCBNJ+Montserrat-Regular",
            "/Oldnewspaperfont",
            "Helvetica",
        ):
            self.assertEqual(rpg2md.font_name_style(name), (False, False), name)

    def test_bold_italic_combined(self):
        self.assertEqual(rpg2md.font_name_style("Helvetica-BoldOblique"), (True, True))
        self.assertEqual(rpg2md.font_name_style("/ABCDEF+Arial-BoldItalicMT"), (True, True))


class TestDigitalFontStyleOverlay(unittest.TestCase):
    """Recover **bold**, *italic* and ***bold italic*** from digital PDF font spans."""

    def _pdf(self, pages):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        path = temp_dir / "styled.pdf"
        path.write_bytes(_build_styled_pdf(pages))
        return path

    def test_parse_char_cells_from_synthetic_pdf(self):
        pdf = self._pdf([[
            [("Hello ", "Helvetica"), ("Bold", "Helvetica-Bold"), (" world", "Helvetica")],
        ]])
        pages = rpg2md.extract_pdf_font_spans(pdf)
        text = "".join(ch for ch, _b, _i in pages[1])
        self.assertIn("Hello Bold world", text.replace("  ", " "))
        styles = {(ch, bold, italic) for ch, bold, italic in pages[1] if ch.strip()}
        self.assertIn(("B", True, False), styles)
        self.assertIn(("H", False, False), styles)

    def test_mixed_inline_runs_in_paragraph(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("Roll ", "Helvetica"), ("2d6", "Helvetica-Bold"), (" and add ", "Helvetica"),
             ("Strength", "Helvetica-Oblique"), (".", "Helvetica")],
        ]])
        doc = DoclingDocument(name="mixed")
        doc.add_text(label=DocItemLabel.TEXT, text="Roll 2d6 and add Strength.")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("Roll **2d6** and add *Strength*.", md)
        self.assertNotIn("**2d6****", md)

    def test_bold_italic_and_adjacent_same_style_merge(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("A ", "Helvetica"), ("critical", "Helvetica-BoldOblique"), (" hit", "Helvetica-BoldOblique")],
        ]])
        doc = DoclingDocument(name="bi")
        doc.add_text(label=DocItemLabel.TEXT, text="A critical hit")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("A ***critical hit***", md)
        self.assertNotIn("***critical****** hit***", md)
        self.assertNotIn("**critical****", md)

    def test_trims_spaces_outside_markers(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("Say ", "Helvetica"), ("hello", "Helvetica-Bold"), (" now", "Helvetica")],
        ]])
        doc = DoclingDocument(name="spaces")
        doc.add_text(label=DocItemLabel.TEXT, text="Say hello now")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("Say **hello** now", md)
        self.assertNotIn("** hello**", md)
        self.assertNotIn("**hello **", md)

    def test_headings_and_code_are_not_wrapped(self):
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("Combat Rules", "Helvetica-Bold")],
            [("print('hi')", "Helvetica-Bold")],
        ]])
        doc = DoclingDocument(name="skip")
        doc.add_heading(text="Combat Rules", level=1)
        doc.add_code(text="print('hi')")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("## Combat Rules", md)
        self.assertNotIn("## **Combat Rules**", md)
        self.assertIn("print('hi')", md)
        self.assertNotIn("**print('hi')**", md)

    def test_list_items_and_table_cells(self):
        from docling_core.types.doc.document import DoclingDocument, TableCell, TableData

        pdf = self._pdf([[
            [("Take the ", "Helvetica"), ("sword", "Helvetica-Bold")],
            [("AC", "Helvetica"), (" 16", "Helvetica-Bold")],
        ]])
        doc = DoclingDocument(name="blocks")
        group = doc.add_list_group()
        doc.add_list_item(text="Take the sword", parent=group)
        cells = [
            TableCell(text="AC", start_row_offset_idx=0, end_row_offset_idx=1,
                      start_col_offset_idx=0, end_col_offset_idx=1, column_header=True),
            TableCell(text="16", start_row_offset_idx=0, end_row_offset_idx=1,
                      start_col_offset_idx=1, end_col_offset_idx=2, column_header=True),
        ]
        doc.add_table(data=TableData(num_rows=1, num_cols=2, table_cells=cells))
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("- Take the **sword**", md)
        self.assertIn("**16**", md)

    def test_hyphenation_and_line_wrap_keep_text(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("The dragon is ", "Helvetica"), ("dan-", "Helvetica-Bold")],
            [("gerous", "Helvetica-Bold"), (" in melee.", "Helvetica")],
        ]])
        doc = DoclingDocument(name="hyphen")
        doc.add_text(label=DocItemLabel.TEXT, text="The dragon is dangerous in melee.")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("dangerous", md)
        self.assertNotIn("dan-", md)
        # Either the bold span is recovered or the sentence stays plain; text is never dropped.
        self.assertRegex(md, r"The dragon is (\*\*dangerous\*\*|dangerous) in melee\.")

    def test_unmatched_text_falls_back_to_plain(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("Completely different words", "Helvetica-Bold")],
        ]])
        doc = DoclingDocument(name="miss")
        original = "This sentence is not in the PDF at all."
        doc.add_text(label=DocItemLabel.TEXT, text=original)
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn(original, md)
        self.assertNotIn("**", md)

    def test_ligature_mismatch_does_not_drop_text(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("The ﬁnal blow", "Helvetica-Bold")],
        ]])
        doc = DoclingDocument(name="liga")
        doc.add_text(label=DocItemLabel.TEXT, text="The final blow")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("final blow", md)

    def test_end_to_end_modular_conversion_recovers_styles(self):
        """Digital PDF through Docling Layout & Tables, then the font-span overlay."""
        if not rpg2md.is_model_installed(rpg2md.get_model("layout")):
            self.skipTest("Docling Layout & Tables model is not installed")
        pdf = self._pdf([[
            [("The ", "Helvetica"), ("guard", "Helvetica-Bold"), (" draws a ", "Helvetica"),
             ("silver", "Helvetica-Oblique"), (" blade.", "Helvetica")],
        ]])
        args = argparse.Namespace(
            device="cpu", threads=2, no_images=True, scale=1.0, vlm="none", vlm_words=5,
            table_mode="none", table_images=False, vlm_url=None, vlm_model=None,
            pages=None, overwrite=True, no_headings=True,
        )
        converter = rpg2md.build_converter(args, "modular")
        out_dir = pdf.parent / "out"
        out_dir.mkdir()
        ok = rpg2md.convert_single_pdf(pdf, out_dir, converter, args, pipeline="modular")
        self.assertTrue(ok)
        md = (out_dir / "styled" / "styled.md").read_text(encoding="utf-8")
        self.assertIn("**guard**", md)
        self.assertIn("*silver*", md)
        self.assertNotIn("<!-- image -->", md)


def _convert_args():
    return argparse.Namespace(
        overwrite=True, pages=None, no_headings=True, no_images=True,
        vlm="none", vlm_url=None, vlm_model=None, vlm_words=5,
    )


def _granite_prov(page_no, bbox, origin="TOPLEFT"):
    from docling_core.types.doc import ProvenanceItem
    from docling_core.types.doc.base import BoundingBox, CoordOrigin

    coord = CoordOrigin.TOPLEFT if origin == "TOPLEFT" else CoordOrigin.BOTTOMLEFT
    return ProvenanceItem(
        page_no=page_no,
        bbox=BoundingBox(l=bbox[0], t=bbox[1], r=bbox[2], b=bbox[3], coord_origin=coord),
        charspan=(0, 0),
    )


class TestFontStyleAllPipelines(unittest.TestCase):
    """Bold/italic recovery on every pipeline when the PDF still has digital font metadata."""

    PAGE_W = 612
    PAGE_H = 792

    def _pdf(self, pages, name="styled.pdf"):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        path = temp_dir / name
        path.write_bytes(_build_styled_pdf(pages))
        return path

    def _scan_pdf(self, pages, name="scan.pdf"):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        path = temp_dir / name
        path.write_bytes(_build_pdf(pages))
        return path

    def _line_box_bottomleft(self, line_index, text, x=72):
        y = 720 - line_index * 18
        width = max(8, len(text) * 7)
        return (x, y - 4, x + width, y + 12)

    def _to_topleft(self, box):
        l, b, r, t = box
        return (l, self.PAGE_H - t, r, self.PAGE_H - b)

    def _doc_with_text(self, text, prov=None, formatting=None, name="granite"):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.base import Size
        from docling_core.types.doc.document import DoclingDocument

        doc = DoclingDocument(name=name)
        doc.add_page(page_no=1, size=Size(width=self.PAGE_W, height=self.PAGE_H))
        doc.add_text(label=DocItemLabel.TEXT, text=text, prov=prov, formatting=formatting)
        return doc

    def _convert_mocked(self, pdf, pipeline, doc):
        class Result:
            document = doc

        converter = mock.Mock()
        converter.convert.return_value = Result()
        out_dir = pdf.parent / f"out-{pipeline}"
        out_dir.mkdir()
        with mock.patch("builtins.print"):
            ok = rpg2md.convert_single_pdf(pdf, out_dir, converter, _convert_args(), pipeline=pipeline)
        self.assertTrue(ok)
        return (out_dir / pdf.stem / f"{pdf.stem}.md").read_text(encoding="utf-8")

    def test_visible_digital_text_detects_fonts_and_skips_scans(self):
        digital = self._pdf([[
            [("The ", "Helvetica"), ("guard", "Helvetica-Bold")],
        ]])
        scan = self._scan_pdf([{"image": True}] * 2)
        ocr = self._scan_pdf([{"image": True, "text": 3}] * 2)
        self.assertTrue(rpg2md.pdf_has_digital_font_layer(digital))
        self.assertFalse(rpg2md.pdf_has_digital_font_layer(scan))
        self.assertFalse(rpg2md.pdf_has_digital_font_layer(ocr))

    def test_granite_v2_digital_pdf_recovers_styles_with_topleft_bbox(self):
        """Digital PDF forced through granite-v2, with DocLang TOPLEFT provenance."""
        line = "The guard draws a silver blade."
        pdf = self._pdf([[
            [("The ", "Helvetica"), ("guard", "Helvetica-Bold"), (" draws a ", "Helvetica"),
             ("silver", "Helvetica-Oblique"), (" blade.", "Helvetica")],
        ]])
        box = self._to_topleft(self._line_box_bottomleft(0, line))
        doc = self._doc_with_text(line, prov=_granite_prov(1, box, "TOPLEFT"))
        md = self._convert_mocked(pdf, "granite-v2", doc)
        self.assertIn("**guard**", md)
        self.assertIn("*silver*", md)
        self.assertNotIn("****", md)

    def test_granite_v2_2b_recovers_styles_with_shifted_vlm_bbox(self):
        """Slightly shifted Granite boxes still recover bold/italic on the 2B pipeline."""
        phrase = "Attack with sword"
        pdf = self._pdf([
            [[(phrase, "Helvetica")]],
            [[(phrase, "Helvetica-Bold")]],
        ])
        # Same phrase on page 2 is bold. A shifted TOPLEFT box must still pick that line,
        # not the regular first occurrence on page 1.
        box = self._to_topleft(self._line_box_bottomleft(0, phrase))
        shifted = (box[0] - 10, box[1] - 8, box[2] + 12, box[3] + 9)
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.base import Size
        from docling_core.types.doc.document import DoclingDocument

        doc = DoclingDocument(name="shift")
        doc.add_page(page_no=1, size=Size(width=self.PAGE_W, height=self.PAGE_H))
        doc.add_page(page_no=2, size=Size(width=self.PAGE_W, height=self.PAGE_H))
        doc.add_text(label=DocItemLabel.TEXT, text=phrase, prov=_granite_prov(1, self._to_topleft(self._line_box_bottomleft(0, phrase))))
        doc.add_text(label=DocItemLabel.TEXT, text=phrase, prov=_granite_prov(2, shifted))
        md = self._convert_mocked(pdf, "granite-v2-2b", doc)
        self.assertIn(phrase, md)
        self.assertIn(f"**{phrase}**", md)
        self.assertEqual(md.count(f"**{phrase}**"), 1)

    def test_granite_bbox_picks_the_styled_duplicate_on_the_same_page(self):
        phrase = "Attack with sword"
        pdf = self._pdf([[
            [(phrase, "Helvetica")],
            [(phrase, "Helvetica-Bold")],
        ]])
        regular = self._to_topleft(self._line_box_bottomleft(0, phrase))
        bold = self._to_topleft(self._line_box_bottomleft(1, phrase))
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.base import Size
        from docling_core.types.doc.document import DoclingDocument

        doc = DoclingDocument(name="dup")
        doc.add_page(page_no=1, size=Size(width=self.PAGE_W, height=self.PAGE_H))
        # The VLM item is the second (bold) occurrence. Text-only matching would
        # take the first regular line; the Granite bbox has to select the bold one.
        doc.add_text(label=DocItemLabel.TEXT, text=phrase, prov=_granite_prov(1, bold))
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn(f"**{phrase}**", md)
        self.assertNotIn(f"***{phrase}***", md)

    def test_missing_bbox_and_dummy_bbox_fall_back_to_text_matching(self):
        from docling_core.types.doc import DocItemLabel, ProvenanceItem
        from docling_core.types.doc.base import BoundingBox, Size
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._pdf([[
            [("Roll ", "Helvetica"), ("2d6", "Helvetica-Bold"), (" now.", "Helvetica")],
        ]])
        doc = DoclingDocument(name="nobox")
        doc.add_page(page_no=1, size=Size(width=self.PAGE_W, height=self.PAGE_H))
        doc.add_text(label=DocItemLabel.TEXT, text="Roll 2d6 now.")
        dummy = ProvenanceItem(
            page_no=1,
            bbox=BoundingBox(l=0, t=0, r=0, b=0),
            charspan=(0, 0),
        )
        doc.add_text(label=DocItemLabel.TEXT, text="Roll 2d6 now.", prov=dummy)
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertEqual(md.count("Roll **2d6** now."), 2)

    def test_bottomleft_modular_bbox_still_matches(self):
        line = "The guard waits."
        pdf = self._pdf([[
            [("The ", "Helvetica"), ("guard", "Helvetica-Bold"), (" waits.", "Helvetica")],
        ]])
        box = self._line_box_bottomleft(0, line)
        doc = self._doc_with_text(line, prov=_granite_prov(1, box, "BOTTOMLEFT"), name="modular")
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("The **guard** waits.", md)

    def test_doclang_formatting_is_not_double_wrapped(self):
        from docling_core.types.doc.common.formatting import Formatting

        pdf = self._pdf([[
            [("Hold the line", "Helvetica-Bold")],
        ]])
        box = self._to_topleft(self._line_box_bottomleft(0, "Hold the line"))
        doc = self._doc_with_text(
            "Hold the line",
            prov=_granite_prov(1, box),
            formatting=Formatting(bold=True, underline=True),
        )
        rpg2md.apply_digital_font_styles(doc, pdf)
        item = next(item for item, _ in doc.iterate_items() if getattr(item, "text", None) == "Hold the line" or getattr(item, "children", None))
        md = _save_doc_markdown(doc)
        self.assertIn("Hold the line", md.replace("*", ""))
        self.assertNotIn("****Hold the line****", md)
        self.assertNotIn("**Hold the line**Hold", md)
        # Existing DocLang underline is kept when bold is already present.
        styled = [it for it, _ in doc.iterate_items() if getattr(it, "formatting", None)]
        self.assertTrue(styled)
        self.assertTrue(styled[0].formatting.bold)
        self.assertTrue(styled[0].formatting.underline)

    def test_doclang_inline_children_are_left_alone(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.common.formatting import Formatting
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc.base import Size

        pdf = self._pdf([[
            [("Roll ", "Helvetica"), ("2d6", "Helvetica-Bold")],
        ]])
        doc = DoclingDocument(name="inline")
        doc.add_page(page_no=1, size=Size(width=self.PAGE_W, height=self.PAGE_H))
        parent = doc.add_text(label=DocItemLabel.TEXT, text="")
        inline = doc.add_inline_group(parent=parent)
        doc.add_text(label=DocItemLabel.TEXT, text="Roll ", parent=inline)
        doc.add_text(label=DocItemLabel.TEXT, text="2d6", parent=inline, formatting=Formatting(bold=True))
        rpg2md.apply_digital_font_styles(doc, pdf)
        md = _save_doc_markdown(doc)
        self.assertIn("Roll **2d6**", md)
        self.assertNotIn("****2d6****", md)
        self.assertEqual(md.count("**2d6**"), 1)

    def test_pure_scan_noops_without_extracting_font_spans(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        pdf = self._scan_pdf([{"image": True}] * 2)
        doc = DoclingDocument(name="scan")
        doc.add_text(label=DocItemLabel.TEXT, text="The guard draws a blade.")
        with mock.patch.object(rpg2md, "extract_pdf_font_spans") as extract:
            styled = rpg2md.apply_digital_font_styles(doc, pdf)
            md = self._convert_mocked(pdf, "granite-v2", doc)
        self.assertEqual(styled, 0)
        extract.assert_not_called()
        self.assertIn("The guard draws a blade.", md)
        self.assertNotIn("**", md)
        self.assertNotIn("❌", md)

    def test_ocr_layer_scan_noops_without_extracting_font_spans(self):
        pdf = self._scan_pdf([{"image": True, "text": 3}] * 2)
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.document import DoclingDocument

        doc = DoclingDocument(name="ocr")
        doc.add_text(label=DocItemLabel.TEXT, text="Chapter One: Combat Rules")
        with mock.patch.object(rpg2md, "extract_pdf_font_spans") as extract:
            md = self._convert_mocked(pdf, "granite-v2-2b", doc)
        extract.assert_not_called()
        self.assertIn("Chapter One: Combat Rules", md)
        self.assertNotIn("**", md)

    def test_modular_digital_pdf_still_recovers_styles(self):
        line = "The guard draws a silver blade."
        pdf = self._pdf([[
            [("The ", "Helvetica"), ("guard", "Helvetica-Bold"), (" draws a ", "Helvetica"),
             ("silver", "Helvetica-Oblique"), (" blade.", "Helvetica")],
        ]])
        box = self._line_box_bottomleft(0, line)
        doc = self._doc_with_text(line, prov=_granite_prov(1, box, "BOTTOMLEFT"), name="modular")
        md = self._convert_mocked(pdf, "modular", doc)
        self.assertIn("**guard**", md)
        self.assertIn("*silver*", md)


class TestConversionProgressBar(unittest.TestCase):
    """TTY progress bar vs plain non-TTY lines, with no ANSI carriage-return spam."""

    def test_tty_bar_includes_page_counts(self):
        line = rpg2md.format_conversion_progress(
            completed=42, total=234, message="Converting with Docling Layout & Tables",
            elapsed_s=75, tty=True,
        )
        self.assertIn("42/234", line)
        self.assertIn("Converting with Docling Layout & Tables", line)
        self.assertTrue(any(ch in line for ch in "█#="))
        self.assertNotIn("\x1b", line)

    def test_non_tty_line_has_no_ansi_or_bar_art(self):
        line = rpg2md.format_conversion_progress(
            completed=42, total=234, message="Converting with Docling Layout & Tables",
            elapsed_s=75, tty=False,
        )
        self.assertIn("42/234", line)
        self.assertNotIn("\r", line)
        self.assertNotIn("\x1b", line)
        self.assertNotIn("█", line)

    def test_progress_status_tty_rewrites_one_line(self):
        buf = []

        class FakeOut:
            def isatty(self):
                return True
            def write(self, s):
                buf.append(s)
            def flush(self):
                pass

        with mock.patch("sys.stdout", FakeOut()):
            status = rpg2md.ConversionProgress("Converting with Docling Layout & Tables")
            status.set_pages(0, 10)
            status.set_pages(3, 10)
            status.close()
        written = "".join(buf)
        self.assertIn("\r", written)
        self.assertIn("3/10", written)
        self.assertNotIn("\x1b[", written)

    def test_progress_status_non_tty_prints_plain_lines(self):
        printed = []

        class FakeOut:
            def isatty(self):
                return False
            def write(self, s):
                printed.append(s)
            def flush(self):
                pass

        with mock.patch("sys.stdout", FakeOut()), mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(str(x) for x in a) + "\n")):
            status = rpg2md.ConversionProgress("Converting with Granite Docling v2 (500M)")
            status.set_pages(1, 4)
            status.set_pages(4, 4)
            status.close()
        written = "".join(printed)
        self.assertNotIn("\r", written)
        self.assertNotIn("\x1b", written)
        self.assertIn("1/4", written)
        self.assertIn("4/4", written)

    def test_progress_callback_updates_from_docling_page_events(self):
        from docling.datamodel.progress import PageCompletedProgress

        status = rpg2md.ConversionProgress("Converting")
        event = PageCompletedProgress(
            document_index=1, document_name="book.pdf", page_no=2,
            success=True, completed_pages=2, total_pages=9,
        )
        status.on_docling_progress(event)
        self.assertEqual(status.completed, 2)
        self.assertEqual(status.total, 9)
        status.close()


class TestNoImagesBothPipelines(unittest.TestCase):
    """--no-images must omit <!-- image --> on both modular and granite-v2 conversion paths."""

    def _convert_with_pictures(self, pipeline):
        from docling_core.types.doc.document import DoclingDocument
        from docling_core.types.doc import DocItemLabel

        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        pdf = temp_dir / "book.pdf"
        pdf.write_bytes(_build_pdf([{"text": 0}]))

        doc = DoclingDocument(name="book")
        doc.add_heading(text="Combat", level=1)
        doc.add_text(label=DocItemLabel.TEXT, text="Roll initiative.")
        doc.add_picture()
        doc.add_text(label=DocItemLabel.TEXT, text="Then attack.")

        class Result:
            document = doc

        converter = mock.Mock()
        converter.convert.return_value = Result()
        args = argparse.Namespace(
            overwrite=True, pages=None, no_headings=True, no_images=True,
            vlm="none", vlm_url=None, vlm_model=None, vlm_words=5,
        )
        out_dir = temp_dir / "out"
        out_dir.mkdir()
        with mock.patch("builtins.print"):
            ok = rpg2md.convert_single_pdf(pdf, out_dir, converter, args, pipeline=pipeline)
        self.assertTrue(ok)
        return (out_dir / "book" / "book.md").read_text(encoding="utf-8")

    def test_modular_no_images_omits_placeholder(self):
        md = self._convert_with_pictures("modular")
        self.assertNotIn("<!-- image -->", md)
        self.assertNotIn("![", md)
        self.assertIn("Roll initiative.", md)
        self.assertIn("Then attack.", md)

    def test_granite_v2_no_images_omits_placeholder(self):
        md = self._convert_with_pictures("granite-v2")
        self.assertNotIn("<!-- image -->", md)
        self.assertNotIn("![", md)
        self.assertIn("Roll initiative.", md)
        self.assertIn("Then attack.", md)

    def test_granite_v2_path_uses_save_markdown(self):
        source = Path(rpg2md.__file__).read_text(encoding="utf-8")
        convert_src = source.split("def convert_single_pdf", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("save_markdown(", convert_src)
        self.assertIn("ImageRefMode.PLACEHOLDER", convert_src)
        self.assertNotIn("save_as_markdown", convert_src)
        self.assertNotIn("export_to_markdown", convert_src)
        save_src = source.split("def save_markdown(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn('image_placeholder = "" if image_mode == ImageRefMode.PLACEHOLDER', save_src)

    def test_build_converter_granite_v2_honors_no_images(self):
        from docling.datamodel.base_models import InputFormat
        args = argparse.Namespace(device="cpu", threads=2, no_images=True, scale=3.0, vlm="smolvlm", vlm_words=5)
        opts = rpg2md.build_converter(args, "granite-v2").format_to_options[InputFormat.PDF].pipeline_options
        self.assertFalse(opts.generate_picture_images)
        self.assertFalse(opts.do_picture_description)


class TestForcedPipelineLabelsAndGraniteProgress(unittest.TestCase):
    """Forced --pipeline must report the detected PDF type, and Granite must drive the page bar."""

    def _pdf(self):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        pdf = temp_dir / "book.pdf"
        pdf.write_bytes(_build_pdf([{"text": 0}, {"text": 0}]))
        return temp_dir, pdf

    def _convert(self, pipeline, pdf_type, progress_events=None):
        from docling_core.types.doc.document import DoclingDocument
        from docling.datamodel.progress import PageCompletedProgress

        temp_dir, pdf = self._pdf()
        doc = DoclingDocument(name="book")
        doc.add_heading(text="Combat", level=1)

        class Result:
            document = doc

        def fake_convert(source, page_range=None, progress_callback=None, **kwargs):
            if progress_callback and progress_events:
                for completed, total in progress_events:
                    progress_callback(PageCompletedProgress(
                        document_index=1, document_name=pdf.name, page_no=completed,
                        success=True, completed_pages=completed, total_pages=total,
                    ))
            return Result()

        converter = mock.Mock()
        converter.convert.side_effect = fake_convert
        args = argparse.Namespace(
            overwrite=True, pages=None, no_headings=True, no_images=True,
            vlm="none", vlm_url=None, vlm_model=None, vlm_words=5,
            pipeline=pipeline,
        )
        out_dir = temp_dir / "out"
        out_dir.mkdir()
        printed = []
        with mock.patch.object(rpg2md, "detect_pdf_type", return_value=pdf_type), \
             mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(str(x) for x in a))):
            ok = rpg2md.convert_single_pdf(pdf, out_dir, converter, args, pipeline=pipeline)
        self.assertTrue(ok)
        converter.convert.assert_called()
        self.assertIn("progress_callback", converter.convert.call_args.kwargs)
        return "\n".join(printed)

    def test_forced_granite_on_digital_pdf_prints_detected_type_and_pipeline(self):
        output = self._convert("granite-v2", rpg2md.PDF_DIGITAL)
        self.assertIn("Type: Digital", output)
        self.assertNotIn("Type: Scanned", output)
        self.assertIn("Pipeline: granite-v2 (Granite Docling v2 (500M))", output)

    def test_forced_granite_2b_on_scanned_pdf_prints_detected_type_and_pipeline(self):
        output = self._convert("granite-v2-2b", rpg2md.PDF_SCANNED)
        self.assertIn("Type: Scanned", output)
        self.assertIn("Pipeline: granite-v2-2b (Granite Docling v2 (2B))", output)

    def test_granite_v2_progress_callback_updates_page_bar(self):
        output = self._convert("granite-v2", rpg2md.PDF_DIGITAL, progress_events=[(1, 2), (2, 2)])
        self.assertIn("1/2", output)
        self.assertIn("2/2", output)
        self.assertIn("Converting with Granite Docling v2 (500M)", output)

    def test_granite_v2_2b_progress_callback_updates_page_bar(self):
        output = self._convert("granite-v2-2b", rpg2md.PDF_SCANNED, progress_events=[(1, 2), (2, 2)])
        self.assertIn("1/2", output)
        self.assertIn("2/2", output)

    def test_vlm_pipeline_emits_page_completed_progress(self):
        source = Path(rpg2md.__file__).resolve().parent / ".venv/lib/python3.12/site-packages/docling/pipeline/vlm_pipeline.py"
        if not source.exists():
            import docling.pipeline.vlm_pipeline as vlm
            source = Path(vlm.__file__)
        text = source.read_text(encoding="utf-8")
        self.assertIn("page_completed", text)
        convert_src = Path(rpg2md.__file__).read_text(encoding="utf-8").split("def convert_single_pdf", 1)[1]
        self.assertIn("progress_callback=progress.on_docling_progress", convert_src)


def _build_shadowhack_footer_pdf(pages: int = 8, offset: int = -4, skip_pdf_pages=()):
    """Tiny PDF modeled on ShadowHack: even printed numbers at the bottom left, odd at the bottom right.

    PDF page N carries printed number N + offset, except skipped PDF pages which have no footer.
    """
    objects = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    pages_placeholder = add(b"")
    kids = []
    skip = set(skip_pdf_pages)
    for i in range(pages):
        pdf_page = i + 1
        printed = pdf_page + offset
        ops = f"BT /F1 11 Tf 36 520 Td (Body text on PDF page {pdf_page}.) Tj ET\n".encode()
        if pdf_page not in skip and printed > 0:
            x = 33 if printed % 2 == 0 else 378
            ops += f"BT /F1 9 Tf {x} 24 Td ({printed}) Tj ET\n".encode()
        content = add(b"<< /Length " + str(len(ops)).encode() + b" >>\nstream\n" + ops + b"endstream")
        kids.append(add(
            b"<< /Type /Page /Parent " + str(pages_placeholder).encode() + b" 0 R /MediaBox [0 0 419.5 595.3] "
            b"/Resources << /Font << /F1 " + str(font).encode() + b" 0 R >> >> /Contents "
            + str(content).encode() + b" 0 R >>"
        ))
    objects[pages_placeholder - 1] = (b"<< /Type /Pages /Kids [" + b" ".join(str(k).encode() + b" 0 R" for k in kids)
                                      + b"] /Count " + str(pages).encode() + b" >>")
    catalog = add(b"<< /Type /Catalog /Pages " + str(pages_placeholder).encode() + b" 0 R >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root " + str(catalog).encode()
            + b" 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n")
    return bytes(out)


class TestRunningPageNumberRemoval(unittest.TestCase):
    """Running page numbers that leak into body text are stripped on every pipeline."""

    PAGE_W = 419.5
    PAGE_H = 595.3

    def _prov(self, page_no, bbox, origin="BOTTOMLEFT"):
        return _granite_prov(page_no, bbox, origin)

    def _footer_box(self, printed, origin="BOTTOMLEFT"):
        # ShadowHack: even numbers at the left, odd at the right, y ~ 22-31.
        if printed % 2 == 0:
            box = (33.0, 22.0, 42.0, 31.0)
        else:
            box = (376.0, 22.0, 388.0, 31.0)
        if origin == "TOPLEFT":
            l, b, r, t = box
            return (l, self.PAGE_H - t, r, self.PAGE_H - b)
        return box

    def _header_box(self, origin="BOTTOMLEFT"):
        box = (200.0, 560.0, 220.0, 572.0)
        if origin == "TOPLEFT":
            l, b, r, t = box
            return (l, self.PAGE_H - t, r, self.PAGE_H - b)
        return box

    def _body_box(self, origin="BOTTOMLEFT"):
        box = (36.0, 400.0, 200.0, 414.0)
        if origin == "TOPLEFT":
            l, b, r, t = box
            return (l, self.PAGE_H - t, r, self.PAGE_H - b)
        return box

    def _doc(self, pages, origin="BOTTOMLEFT", label=None, name="book"):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.base import Size
        from docling_core.types.doc.document import DoclingDocument

        item_label = label or DocItemLabel.TEXT
        doc = DoclingDocument(name=name)
        for page_no, spec in pages.items():
            doc.add_page(page_no=page_no, size=Size(width=self.PAGE_W, height=self.PAGE_H))
            if spec.get("header") is not None:
                doc.add_text(
                    label=item_label, text=str(spec["header"]),
                    prov=self._prov(page_no, spec.get("header_box") or self._header_box(origin), origin),
                )
            for text in spec.get("body", []):
                doc.add_text(
                    label=DocItemLabel.TEXT, text=text,
                    prov=self._prov(page_no, self._body_box(origin), origin),
                )
            if spec.get("footer") is not None:
                footer = spec["footer"]
                printed = footer if isinstance(footer, int) else None
                box = spec.get("footer_box") or (
                    self._footer_box(printed, origin) if printed is not None else self._footer_box(2, origin)
                )
                doc.add_text(
                    label=item_label, text=str(footer),
                    prov=self._prov(page_no, box, origin),
                )
        return doc

    def _markdown(self, doc):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        md_path = temp_dir / "out.md"
        rpg2md.strip_running_page_numbers(doc)
        rpg2md.save_markdown(
            doc=doc, filename=md_path, artifacts_dir=temp_dir / "assets",
            image_mode=__import__("docling_core.types.doc", fromlist=["ImageRefMode"]).ImageRefMode.PLACEHOLDER,
        )
        return md_path.read_text(encoding="utf-8")

    def _convert_mocked(self, pipeline, doc, pdf_bytes=None):
        temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, temp_dir)
        pdf = temp_dir / "ShadowHack.pdf"
        pdf.write_bytes(pdf_bytes or _build_shadowhack_footer_pdf())

        class Result:
            document = doc

        converter = mock.Mock()
        converter.convert.return_value = Result()
        out_dir = temp_dir / "out"
        out_dir.mkdir()
        with mock.patch("builtins.print"):
            ok = rpg2md.convert_single_pdf(pdf, out_dir, converter, _convert_args(), pipeline=pipeline)
        self.assertTrue(ok)
        return (out_dir / "ShadowHack" / "ShadowHack.md").read_text(encoding="utf-8")

    def test_footer_numbers_removed(self):
        pages = {
            n: {"body": [f"Rules on page {n}."], "footer": n - 4}
            for n in range(5, 11)
        }
        md = self._markdown(self._doc(pages))
        for n in range(5, 11):
            self.assertIn(f"Rules on page {n}.", md)
            self.assertNotRegex(md, rf"(?m)^\*\*{n - 4}\*\*$")
            self.assertNotRegex(md, rf"(?m)^{n - 4}$")

    def test_header_numbers_removed(self):
        pages = {
            n: {"header": n - 4, "body": [f"Chapter text {n}."]}
            for n in range(5, 10)
        }
        md = self._markdown(self._doc(pages))
        for n in range(5, 10):
            self.assertIn(f"Chapter text {n}.", md)
            self.assertNotRegex(md, rf"(?m)^{n - 4}$")

    def test_page_n_style_removed(self):
        pages = {
            n: {"body": [f"Spell list {n}."], "footer": f"Page {n - 4}"}
            for n in range(5, 10)
        }
        md = self._markdown(self._doc(pages))
        self.assertNotIn("Page 1", md)
        self.assertNotIn("Page 5", md)
        self.assertIn("Spell list 5.", md)

    def test_offset_and_skipped_pages_handled(self):
        # Printed = PDF - 4. PDF pages 7 and 9 have no footer (skipped).
        pages = {}
        for n in range(5, 12):
            spec = {"body": [f"Entry {n}."]}
            if n not in (7, 9):
                spec["footer"] = n - 4
            pages[n] = spec
        md = self._markdown(self._doc(pages))
        for n in range(5, 12):
            self.assertIn(f"Entry {n}.", md)
        for printed in (1, 2, 3, 4, 6, 7):
            self.assertNotRegex(md, rf"(?m)^{printed}$")

    def test_real_numbers_kept_in_body_tables_and_stat_blocks(self):
        from docling_core.types.doc import DocItemLabel, TableCell, TableData
        from docling_core.types.doc.base import Size
        from docling_core.types.doc.document import DoclingDocument

        doc = DoclingDocument(name="keep")
        for n in range(5, 10):
            doc.add_page(page_no=n, size=Size(width=self.PAGE_W, height=self.PAGE_H))
            doc.add_text(
                label=DocItemLabel.TEXT, text=f"Encounter {n}.",
                prov=self._prov(n, self._body_box()),
            )
            doc.add_text(
                label=DocItemLabel.TEXT, text=str(n - 4),
                prov=self._prov(n, self._footer_box(n - 4)),
            )
        # Lone body numbers that must survive: stat block, heading, list, mid-page text.
        doc.add_heading(text="12", level=2)
        doc.add_text(label=DocItemLabel.TEXT, text="12", prov=self._prov(6, self._body_box()))
        doc.add_text(
            label=DocItemLabel.TEXT,
            text="AC 15, HP 12, ATK 1 bite (1d6), LV 2",
            prov=self._prov(6, (36.0, 360.0, 300.0, 374.0)),
        )
        group = doc.add_list_group()
        doc.add_list_item(text="12", parent=group, prov=self._prov(6, (48.0, 330.0, 70.0, 342.0)))
        data = TableData(
            num_rows=2, num_cols=2,
            table_cells=[
                TableCell(text="Gear Slots", start_row_offset_idx=0, end_row_offset_idx=1,
                          start_col_offset_idx=0, end_col_offset_idx=1, column_header=True),
                TableCell(text="Cost", start_row_offset_idx=0, end_row_offset_idx=1,
                          start_col_offset_idx=1, end_col_offset_idx=2, column_header=True),
                TableCell(text="12", start_row_offset_idx=1, end_row_offset_idx=2,
                          start_col_offset_idx=0, end_col_offset_idx=1),
                TableCell(text="7", start_row_offset_idx=1, end_row_offset_idx=2,
                          start_col_offset_idx=1, end_col_offset_idx=2),
            ],
        )
        doc.add_table(data=data, prov=self._prov(8, (36.0, 200.0, 380.0, 280.0)))
        # Discounted Total 7 sitting in the body, same digits as an earlier footer.
        doc.add_text(label=DocItemLabel.TEXT, text="Discounted Total",
                     prov=self._prov(8, (36.0, 180.0, 160.0, 192.0)))
        doc.add_text(label=DocItemLabel.TEXT, text="7",
                     prov=self._prov(8, (36.0, 160.0, 50.0, 172.0)))

        md = self._markdown(doc)
        self.assertRegex(md, r"(?m)^#+ 12$")
        self.assertRegex(md, r"(?m)^12$")
        self.assertIn("AC 15, HP 12, ATK 1 bite (1d6), LV 2", md)
        self.assertIn("- 12", md)
        self.assertRegex(md, r"\|\s*12\s*\|\s*7\s*\|")
        self.assertIn("Discounted Total", md)
        self.assertRegex(md, r"(?m)^7$")
        for printed in (1, 2, 3, 4, 5):
            # Footer numbers themselves are gone; body 7 and table 12/7 stay.
            if printed != 7:
                self.assertNotRegex(md, rf"(?m)^{printed}$")

    def test_granite_style_topleft_text_labels_lose_footer_numbers(self):
        from docling_core.types.doc import DocItemLabel

        pages = {
            n: {"body": [f"Scan text {n}."], "footer": n - 4}
            for n in range(5, 11)
        }
        doc = self._doc(pages, origin="TOPLEFT", label=DocItemLabel.TEXT, name="granite")
        md = self._convert_mocked("granite-v2", doc)
        for n in range(5, 11):
            self.assertIn(f"Scan text {n}.", md)
            self.assertNotRegex(md, rf"(?m)^{n - 4}$")

    def test_granite_v2_2b_also_strips_running_page_numbers(self):
        from docling_core.types.doc import DocItemLabel

        pages = {
            n: {"body": [f"Rough scan {n}."], "footer": f"Page {n}"}
            for n in range(1, 6)
        }
        doc = self._doc(pages, origin="TOPLEFT", label=DocItemLabel.TEXT, name="granite-2b")
        md = self._convert_mocked("granite-v2-2b", doc, pdf_bytes=_build_shadowhack_footer_pdf(pages=5, offset=0))
        for n in range(1, 6):
            self.assertIn(f"Rough scan {n}.", md)
            self.assertNotIn(f"Page {n}", md)

    def test_modular_convert_strips_mislabeled_footer_text(self):
        pages = {
            n: {"body": [f"Modular {n}."], "footer": n - 4}
            for n in range(5, 10)
        }
        md = self._convert_mocked("modular", self._doc(pages))
        self.assertIn("Modular 5.", md)
        self.assertNotRegex(md, r"(?m)^1$")
        self.assertNotRegex(md, r"(?m)^5$")

    def test_bold_wrapped_footer_numbers_are_removed(self):
        pages = {
            n: {"body": [f"Styled {n}."], "footer": f"**{n - 4}**"}
            for n in range(5, 9)
        }
        md = self._markdown(self._doc(pages))
        self.assertIn("Styled 5.", md)
        self.assertNotIn("**1**", md)
        self.assertNotIn("**4**", md)

    def test_fallback_without_bbox_uses_page_sequence(self):
        from docling_core.types.doc import DocItemLabel
        from docling_core.types.doc.base import Size
        from docling_core.types.doc.document import DoclingDocument

        from docling_core.types.doc import ProvenanceItem
        from docling_core.types.doc.base import BoundingBox

        dummy = lambda page_no: ProvenanceItem(
            page_no=page_no, bbox=BoundingBox(l=0, t=0, r=0, b=0), charspan=(0, 0),
        )
        doc = DoclingDocument(name="nobox")
        for n in range(5, 10):
            doc.add_page(page_no=n, size=Size(width=self.PAGE_W, height=self.PAGE_H))
            doc.add_text(label=DocItemLabel.TEXT, text=f"Plain {n}.", prov=dummy(n))
            doc.add_text(label=DocItemLabel.TEXT, text=str(n - 4), prov=dummy(n))
        md = self._markdown(doc)
        self.assertIn("Plain 5.", md)
        self.assertNotRegex(md, r"(?m)^1$")
        self.assertNotRegex(md, r"(?m)^5$")


class TestWizardPipelineQuestion(unittest.TestCase):
    """Advanced Setup can pick --pipeline; Auto stays the default and still asks about scans."""

    PIPELINE_PROMPT = "Pipeline:"
    PIPELINE_OPTIONS = (
        "Auto (detect each PDF)",
        "Digital (Docling Layout & Tables)",
        "Granite Docling v2 (500M)",
        "Granite Docling v2 (2B), Rough scan",
    )

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp_dir)
        self.input_dir = self.temp_dir / "_input"
        self.output_dir = self.temp_dir / "_output"
        self.presets_dir = self.temp_dir / "presets"
        self.input_dir.mkdir()
        self.output_dir.mkdir()
        self.presets_dir.mkdir()
        (self.input_dir / "scan.pdf").write_bytes(_build_pdf([{"image": True}]))

    def _args(self, **kwargs):
        ns = argparse.Namespace(
            file=None, pipeline="auto", scan_quality="standard",
            vlm="smolvlm", vlm_url=None, vlm_model=None, vlm_words=5,
            no_images=False, no_headings="auto", pages=None, overwrite=False,
        )
        for key, value in kwargs.items():
            setattr(ns, key, value)
        return ns

    def _run_wizard(self, answers, pdf_type=None, args=None, hardware_kind=None):
        args = args or self._args()
        pdf_type = rpg2md.PDF_SCANNED if pdf_type is None else pdf_type
        remaining = list(answers)
        printed = []

        def fake_input(prompt=""):
            printed.append(str(prompt))
            if not remaining:
                raise AssertionError(f"Wizard asked for more input than the test provided: {prompt!r}\n" + "\n".join(printed))
            return remaining.pop(0)

        with mock.patch.object(rpg2md, "get_presets_dir", return_value=self.presets_dir), \
             mock.patch.object(rpg2md, "detect_pdf_type", return_value=pdf_type), \
             mock.patch.object(rpg2md, "is_model_installed", return_value=True), \
             mock.patch("builtins.input", side_effect=fake_input), \
             mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(str(x) for x in a))):
            new_args, plan = rpg2md.run_interactive_wizard(
                args, self.input_dir, self.output_dir, hardware_kind or rpg2md.HW_CPU
            )
        self.assertEqual(remaining, [], msg="Wizard did not consume every scripted answer")
        return new_args, plan, "\n".join(printed)

    def _advanced_answers(self, pipeline_choice="", scan_choice="1", save_preset="n", preset_name="", preset_desc=""):
        answers = ["2", pipeline_choice]
        if scan_choice is not None:
            answers.append(scan_choice)
        answers.extend(["1", "", "1", save_preset])
        if save_preset.lower() in ("y", "yes"):
            answers.extend([preset_name, preset_desc])
        answers.append("")
        return answers

    def test_advanced_pipeline_menu_choices_map_to_cli_pipelines(self):
        expected = {
            "1": "auto",
            "2": "modular",
            "3": "granite-v2",
            "4": "granite-v2-2b",
        }
        for choice, pipeline in expected.items():
            with self.subTest(choice=choice, pipeline=pipeline):
                scan_choice = "1" if pipeline == "auto" else None
                args, plan, output = self._run_wizard(self._advanced_answers(choice, scan_choice=scan_choice))
                self.assertIn(self.PIPELINE_PROMPT, output)
                for idx, label in enumerate(self.PIPELINE_OPTIONS, 1):
                    self.assertIn(f"[{idx}] {label}", output)
                self.assertEqual(args.pipeline, pipeline)
                if pipeline == "auto":
                    self.assertEqual(plan[0][1], "granite-v2")
                else:
                    self.assertEqual(plan[0][1], pipeline)

    def test_pipeline_defaults_to_auto(self):
        parser_args = rpg2md.build_parser().parse_args([])
        self.assertEqual(parser_args.pipeline, "auto")

        args, plan, output = self._run_wizard(["1", "1", "1", "n", ""])
        self.assertNotIn(self.PIPELINE_PROMPT, output)
        self.assertEqual(args.pipeline, "auto")
        self.assertEqual(plan[0][1], "granite-v2")

        args, plan, output = self._run_wizard(self._advanced_answers("", scan_choice="1"))
        self.assertIn(self.PIPELINE_PROMPT, output)
        self.assertIn("Choice [DEFAULT=1]:", output)
        self.assertEqual(args.pipeline, "auto")
        self.assertEqual(plan[0][1], "granite-v2")

    def test_ready_to_convert_summary_shows_chosen_pipeline(self):
        args, _plan, output = self._run_wizard(self._advanced_answers("3", scan_choice=None))
        self.assertEqual(args.pipeline, "granite-v2")
        self.assertIn("-- Ready to Convert", output)
        self.assertIn("  Pipeline    : granite-v2 (Granite Docling v2 (500M))", output)

        args, _plan, output = self._run_wizard(self._advanced_answers("2", scan_choice=None), pdf_type=rpg2md.PDF_DIGITAL)
        self.assertIn("  Pipeline    : modular (Docling Layout & Tables)", output)

        args, _plan, output = self._run_wizard(self._advanced_answers("4", scan_choice=None))
        self.assertIn("  Pipeline    : granite-v2-2b (Granite Docling v2 (2B))", output)

        args, _plan, output = self._run_wizard(["1", "1", "1", "n", ""])
        self.assertEqual(args.pipeline, "auto")
        self.assertIn("  Pipeline    : auto (detect each PDF)", output)

    def test_preset_saves_and_loads_pipeline_and_old_preset_defaults_to_auto(self):
        args, _plan, _output = self._run_wizard(
            self._advanced_answers("3", scan_choice=None, save_preset="y", preset_name="granite_run", preset_desc="Force Granite")
        )
        saved = self.presets_dir / "granite_run.json"
        self.assertTrue(saved.exists())
        data = json.loads(saved.read_text(encoding="utf-8"))
        self.assertEqual(data["pipeline"], "granite-v2")
        self.assertIn("pipeline", rpg2md.PRESET_KEYS)

        loaded = rpg2md.load_preset_file(saved, argparse.Namespace())
        self.assertEqual(loaded.pipeline, "granite-v2")

        old_preset = self.presets_dir / "old_no_pipeline.json"
        old_preset.write_text(json.dumps({
            "name": "old_no_pipeline",
            "vlm": "none",
            "no_headings": "auto",
            "scan_quality": "standard",
        }), encoding="utf-8")
        loaded_old = rpg2md.load_preset_file(old_preset, argparse.Namespace(pipeline="auto"))
        self.assertEqual(loaded_old.pipeline, "auto")
        self.assertEqual(loaded_old.vlm, "none")

        parser = rpg2md.build_parser()
        parser.set_defaults(**{k: v for k, v in vars(loaded_old).items() if v is not None or k in ("vlm_url", "vlm_model")})
        self.assertEqual(parser.parse_args([]).pipeline, "auto")
        self.assertEqual(parser.parse_args(["--pipeline", "modular"]).pipeline, "modular")

    def test_forced_pipeline_skips_scanned_pdf_question(self):
        for choice, pipeline in (("2", "modular"), ("3", "granite-v2"), ("4", "granite-v2-2b")):
            with self.subTest(choice=choice, pipeline=pipeline):
                args, plan, output = self._run_wizard(self._advanced_answers(choice, scan_choice=None))
                self.assertEqual(args.pipeline, pipeline)
                self.assertEqual(plan[0][1], pipeline)
                self.assertNotIn("Scanned PDF detected. Choose a scan setting:", output)

    def test_auto_pipeline_still_asks_scanned_pdf_question(self):
        args, plan, output = self._run_wizard(
            self._advanced_answers("1", scan_choice="2"),
            hardware_kind=rpg2md.HW_CUDA,
        )
        self.assertEqual(args.pipeline, "auto")
        self.assertIn("Scanned PDF detected. Choose a scan setting:", output)
        self.assertEqual(args.scan_quality, "rough")
        self.assertEqual(plan[0][1], "granite-v2-2b")

        args, plan, output = self._run_wizard(["1", "1", "1", "n", ""])
        self.assertIn("Scanned PDF detected. Choose a scan setting:", output)
        self.assertEqual(args.pipeline, "auto")
        self.assertEqual(plan[0][1], "granite-v2")

    def test_cli_pipeline_flag_still_forces_plan_in_standard_setup(self):
        args, plan, output = self._run_wizard(
            ["1", "1", "n", ""],
            args=self._args(pipeline="granite-v2"),
        )
        self.assertNotIn(self.PIPELINE_PROMPT, output)
        self.assertNotIn("Scanned PDF detected. Choose a scan setting:", output)
        self.assertEqual(args.pipeline, "granite-v2")
        self.assertEqual(plan[0][1], "granite-v2")
        self.assertIn("  Pipeline    : granite-v2 (Granite Docling v2 (500M))", output)


if __name__ == "__main__":
    unittest.main()

