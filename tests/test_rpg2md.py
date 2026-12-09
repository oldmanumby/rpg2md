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
            class DummyArgs:
                pipeline = "modular"
                scale = 3.0
                no_images = False
                naming_scheme = "heading"
                custom_prefix = "rpg"
                vlm = "smolvlm"
                vlm_url = "http://127.0.0.1:8888/v1"
                vlm_model = "test-model"
                vlm_words = 5
                ocr = "apple"
                ocr_scale = 3.0
                force_ocr = False
                table_mode = "accurate"
                table_images = False
                no_headings = False
                device = "auto"
                threads = 8

            args = DummyArgs()
            saved_file = rpg2md.save_preset(
                name="test_preset",
                args=args,
                presets_dir=temp_dir,
                description="Test preset description"
            )

            self.assertTrue(saved_file.exists())
            data = json.loads(saved_file.read_text(encoding="utf-8"))
            self.assertEqual(data["name"], "test_preset")
            self.assertEqual(data["description"], "Test preset description")
            self.assertEqual(data["ocr"], "apple")

            # Test loading into a blank Namespace
            target_ns = argparse.Namespace()
            loaded_args = rpg2md.load_preset_file(saved_file, target_ns)
            self.assertEqual(getattr(loaded_args, "ocr", None), "apple")
            self.assertEqual(getattr(loaded_args, "naming_scheme", None), "heading")
            self.assertEqual(getattr(loaded_args, "scale", None), 3.0)
        finally:
            shutil.rmtree(temp_dir)

    def test_cli_preset_preloading(self):
        temp_dir = Path(tempfile.mkdtemp())
        try:
            preset_file = temp_dir / "custom_test.json"
            preset_file.write_text(json.dumps({
                "name": "custom_test",
                "naming_scheme": "heading",
                "scale": 2.5,
                "pipeline": "granite",
                "vlm": "none"
            }), encoding="utf-8")

            # Simulate main() CLI preloading into an empty Namespace
            temp_ns = argparse.Namespace()
            temp_ns = rpg2md.load_preset_file(preset_file, temp_ns)

            self.assertEqual(getattr(temp_ns, "naming_scheme", None), "heading")
            self.assertEqual(getattr(temp_ns, "scale", None), 2.5)
            self.assertEqual(getattr(temp_ns, "pipeline", None), "granite")
            self.assertEqual(getattr(temp_ns, "vlm", None), "none")

            # Verify parser.set_defaults behaves as expected
            parser = argparse.ArgumentParser()
            parser.add_argument("--naming-scheme", default="sequential")
            parser.add_argument("--scale", type=float, default=3.0)
            parser.add_argument("--pipeline", default="modular")
            parser.set_defaults(**vars(temp_ns))

            parsed = parser.parse_args([])
            self.assertEqual(parsed.naming_scheme, "heading")
            self.assertEqual(parsed.scale, 2.5)
            self.assertEqual(parsed.pipeline, "granite")
        finally:
            shutil.rmtree(temp_dir)

    def test_pipeline_labels(self):
        self.assertEqual(rpg2md.get_pipeline_label("modular"), "Modular Pipeline")
        self.assertEqual(rpg2md.get_pipeline_label("granite"), "IBM Granite Docling VLM (258M)")
        self.assertEqual(rpg2md.get_pipeline_label("vlm"), "IBM Granite Docling VLM (258M)")
        self.assertEqual(rpg2md.get_pipeline_label("granite-v2"), "IBM Granite Docling v2 VLM (500M)")
        self.assertIn("granite-v2", rpg2md.VLM_PIPELINES)
        self.assertNotIn("modular", rpg2md.VLM_PIPELINES)

    def test_vintage_scans_v2_preset(self):
        preset_file = rpg2md.get_presets_dir() / "vintage_scans_v2.json"
        self.assertTrue(preset_file.exists())
        loaded = rpg2md.load_preset_file(preset_file, argparse.Namespace())
        self.assertEqual(loaded.pipeline, "granite-v2")
        self.assertEqual(loaded.naming_scheme, "heading")
        # The original 258M preset must stay on the existing Granite pipeline
        original = rpg2md.load_preset_file(rpg2md.get_presets_dir() / "vintage_scans.json", argparse.Namespace())
        self.assertEqual(original.pipeline, "granite")

    def test_ensure_models_ready_granite_v2(self):
        args = argparse.Namespace(pipeline="granite-v2", no_images=False, vlm="none", ocr="none")
        with mock.patch.object(rpg2md, "prefetch_hf_model") as prefetch:
            rpg2md.ensure_models_ready(args)
        repos = [c.args[0] for c in prefetch.call_args_list]
        self.assertEqual(repos, ["ibm-granite/granite-docling-v2-500m"])

    def test_ensure_models_ready_granite_258m_prefers_mlx_weights(self):
        args = argparse.Namespace(pipeline="granite", device="auto", no_images=False, vlm="none", ocr="none")
        with mock.patch.object(rpg2md, "is_mlx_available", return_value=True), \
                mock.patch.object(rpg2md, "prefetch_hf_model") as prefetch:
            rpg2md.ensure_models_ready(args)
        self.assertEqual([c.args[0] for c in prefetch.call_args_list], ["ibm-granite/granite-docling-258M-mlx"])

        with mock.patch.object(rpg2md, "is_mlx_available", return_value=False), \
                mock.patch.object(rpg2md, "prefetch_hf_model") as prefetch:
            rpg2md.ensure_models_ready(args)
        self.assertEqual([c.args[0] for c in prefetch.call_args_list], ["ibm-granite/granite-docling-258M"])

    def test_build_converter_granite_v2_engine(self):
        from docling.datamodel.base_models import InputFormat
        args = argparse.Namespace(pipeline="granite-v2", device="auto", threads=4, no_images=False, scale=2.0)

        def vlm_options_for(mlx_available):
            with mock.patch.object(rpg2md, "is_mlx_available", return_value=mlx_available):
                converter = rpg2md.build_converter(args)
            return converter.format_to_options[InputFormat.PDF].pipeline_options.vlm_options

        mlx_opts = vlm_options_for(True)
        self.assertEqual(mlx_opts.engine_options.engine_type.value, "mlx")
        self.assertEqual(mlx_opts.model_spec.default_repo_id, "ibm-granite/granite-docling-v2-500m")

        # Falls back to Transformers when MLX is unavailable
        fallback_opts = vlm_options_for(False)
        self.assertEqual(fallback_opts.engine_options.engine_type.value, "transformers")

        # Explicit CPU never selects MLX
        args.device = "cpu"
        with mock.patch.object(rpg2md, "is_mlx_available", return_value=True):
            cpu_opts = rpg2md.build_converter(args).format_to_options[InputFormat.PDF].pipeline_options.vlm_options
        self.assertEqual(cpu_opts.engine_options.engine_type.value, "transformers")

    def test_build_converter_force_ocr_mode(self):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import OcrMode
        args = argparse.Namespace(
            pipeline="modular", device="cpu", threads=4, no_images=True, scale=1.0, vlm="none",
            vlm_words=5, ocr="docling", ocr_scale=2.0, force_ocr=True, table_mode="fast",
            table_images=False, no_headings=False,
        )
        opts = rpg2md.build_converter(args).format_to_options[InputFormat.PDF].pipeline_options
        self.assertEqual(opts.ocr_options.mode, OcrMode.FULL_PAGE)
        args.force_ocr = False
        opts = rpg2md.build_converter(args).format_to_options[InputFormat.PDF].pipeline_options
        self.assertEqual(opts.ocr_options.mode, OcrMode.DEFAULT)

    def test_postprocess_assets_and_links(self):
        temp_dir = Path(tempfile.mkdtemp())
        try:
            doc_dir = temp_dir / "TestBook"
            doc_dir.mkdir(parents=True, exist_ok=True)
            target_assets = doc_dir / "_assets"
            raw_assets = temp_dir / "_raw_assets"
            raw_assets.mkdir(parents=True, exist_ok=True)

            # Create dummy images
            (raw_assets / "raw_img_1.png").write_bytes(b"dummy1")
            (raw_assets / "raw_img_2.png").write_bytes(b"dummy2")

            # Create markdown with headings and references
            md_path = doc_dir / "TestBook.md"
            md_content = """# Combat Rules
Here is an image:
![Combat map](raw_img_1.png)

## Monster Lore
Here is another image:
![Dragon portrait](raw_img_2.png)
"""
            md_path.write_text(md_content, encoding="utf-8")

            # Run post-processing with heading-based naming
            count = rpg2md.postprocess_assets_and_links(
                md_path=md_path,
                raw_assets_dir=raw_assets,
                target_assets_dir=target_assets,
                naming_scheme="heading",
                custom_prefix="img",
                vlm_mode="none",
                vlm_url="http://127.0.0.1:8888/v1",
                vlm_model="test",
                vlm_words=5
            )

            self.assertEqual(count, 2)
            self.assertTrue((target_assets / "combat_rules_001.png").exists())
            self.assertTrue((target_assets / "monster_lore_001.png").exists())

            # Verify markdown links were rewritten
            updated_md = md_path.read_text(encoding="utf-8")
            self.assertIn("![Combat map](_assets/combat_rules_001.png)", updated_md)
            self.assertIn("![Dragon portrait](_assets/monster_lore_001.png)", updated_md)
        finally:
            shutil.rmtree(temp_dir)

    def test_postprocess_no_substring_false_match(self):
        """A link to 'img_1.png' must not match asset 'raw_img_10.png'."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            doc_dir = temp_dir / "TestBook"
            doc_dir.mkdir(parents=True)
            target_assets = doc_dir / "_assets"
            raw_assets = temp_dir / "_raw_assets"
            raw_assets.mkdir(parents=True)

            (raw_assets / "raw_img_1.png").write_bytes(b"a")
            (raw_assets / "raw_img_10.png").write_bytes(b"b")

            md_path = doc_dir / "TestBook.md"
            md_path.write_text(
                "# Chapter\n![One](img_1.png)\n![Ten](raw_img_10.png)\n",
                encoding="utf-8",
            )

            count = rpg2md.postprocess_assets_and_links(
                md_path=md_path,
                raw_assets_dir=raw_assets,
                target_assets_dir=target_assets,
                naming_scheme="sequential",
                custom_prefix="img",
                vlm_mode="none",
                vlm_url="http://127.0.0.1:8888/v1",
                vlm_model="test",
                vlm_words=5,
            )

            self.assertEqual(count, 2)
            updated_md = md_path.read_text(encoding="utf-8")
            # 'img_1.png' matched nothing, so it keeps its original reference;
            # only the exact-basename match is rewritten.
            self.assertIn("![Ten](_assets/", updated_md)
            self.assertIn("![One](img_1.png)", updated_md)
        finally:
            shutil.rmtree(temp_dir)

    def test_postprocess_preserves_existing_captions(self):
        """Non-local VLM modes must keep existing alt-text instead of clobbering it."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            doc_dir = temp_dir / "TestBook"
            doc_dir.mkdir(parents=True)
            target_assets = doc_dir / "_assets"
            raw_assets = temp_dir / "_raw_assets"
            raw_assets.mkdir(parents=True)

            (raw_assets / "pic.png").write_bytes(b"x")

            md_path = doc_dir / "TestBook.md"
            md_path.write_text(
                "# Chapter\n![SmolVLM caption here](pic.png)\n![](pic2_missing.png)\n",
                encoding="utf-8",
            )

            rpg2md.postprocess_assets_and_links(
                md_path=md_path,
                raw_assets_dir=raw_assets,
                target_assets_dir=target_assets,
                naming_scheme="sequential",
                custom_prefix="img",
                vlm_mode="none",
                vlm_url="http://127.0.0.1:8888/v1",
                vlm_model="test",
                vlm_words=5,
            )

            updated_md = md_path.read_text(encoding="utf-8")
            self.assertIn("![SmolVLM caption here](_assets/img_001.png)", updated_md)
        finally:
            shutil.rmtree(temp_dir)

    def test_heading_hierarchy_stage_enabled_in_pipeline(self):
        """The modular pipeline is built with the heading-hierarchy stage enabled; it is switched per document."""
        from docling.datamodel.base_models import InputFormat

        base = dict(
            pipeline="modular", device="cpu", threads=4, no_images=True, scale=1.0, vlm="none",
            vlm_words=5, ocr="none", ocr_scale=2.0, force_ocr=False, table_mode="fast",
            table_images=False,
        )
        args = argparse.Namespace(**base)
        opts = rpg2md.build_converter(args).format_to_options[InputFormat.PDF].pipeline_options
        self.assertTrue(opts.heading_hierarchy_options.enabled)

        # Built-in presets use bookmark auto-detection
        for preset in sorted((rpg2md.BASE_DIR / "presets").glob("*.json")):
            data = json.loads(preset.read_text(encoding="utf-8"))
            self.assertEqual(data.get("no_headings"), "auto", msg=f"{preset.name} should use no_headings=auto")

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
        """Auto uses heading levels only when the PDF has bookmarks; explicit on/off wins."""
        typst = rpg2md.BASE_DIR / ".notes" / "roundtrip" / "roundtrip_sample.pdf"
        nobm = rpg2md.BASE_DIR / ".notes" / "roundtrip" / "roundtrip_sample_nobookmarks.pdf"
        shadow = rpg2md.BASE_DIR / ".notes" / "heading_fix" / "in" / "compare_sample.pdf"

        with mock.patch.object(rpg2md, "pdf_has_bookmarks", side_effect=lambda p: p == "bookmarked") as bm:
            self.assertEqual(rpg2md.resolve_heading_mode("auto", "bookmarked"),
                             (True, "Bookmarks found: using heading levels"))
            self.assertEqual(rpg2md.resolve_heading_mode("auto", "plain"),
                             (False, "No bookmarks found: keeping flat ## headings"))
            # Explicit settings never look at bookmarks
            bm.reset_mock()
            self.assertTrue(rpg2md.resolve_heading_mode(False, "plain")[0])    # --headings
            self.assertFalse(rpg2md.resolve_heading_mode(True, "bookmarked")[0])  # --no-headings
            bm.assert_not_called()

        # Real PDFs (skipped when the gitignored .notes samples are absent)
        if typst.exists() and nobm.exists() and shadow.exists():
            self.assertTrue(rpg2md.pdf_has_bookmarks(typst))
            self.assertFalse(rpg2md.pdf_has_bookmarks(nobm))
            self.assertFalse(rpg2md.pdf_has_bookmarks(shadow))
        self.assertFalse(rpg2md.pdf_has_bookmarks(Path("/nonexistent/file.pdf")))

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



if __name__ == "__main__":
    unittest.main()
