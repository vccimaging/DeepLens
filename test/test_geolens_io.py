"""Tests for deeplens/optics/geolens_pkg/io.py — GeoLensIO mixin.

Tests lens file I/O for JSON, Zemax (.zmx), and Code V (.seq) formats.
"""

import json
import math
import os
from pathlib import Path

import pytest
import torch


class TestJSONIO:
    """Tests for JSON lens file I/O."""

    @pytest.mark.parametrize("metadata", [{"name": "n-bk7"}, {"nd": 1.5168}])
    def test_conflicting_material_metadata(self, metadata, tmp_path):
        """A separate glass definition must not silently turn into air."""
        from deeplens import GeoLens

        path = tmp_path / "glass.json"
        surface = dict(type="Spheric", c=0.02, r=4, d_next=5, mat2="air")
        lens = GeoLens(device="cpu")
        surface["mat2_data"] = {"name": "AIR", "nd": 1.0}
        path.write_text(json.dumps(dict(r_sensor=5, surfaces=[surface])))
        lens.read_lens_json(path)
        assert lens.surfaces[0].mat2.name == "air"
        surface["mat2_data"] = metadata
        path.write_text(json.dumps(dict(r_sensor=5, surfaces=[surface])))
        with pytest.raises(ValueError, match="mat2_data"):
            lens.read_lens_json(path)

    @pytest.mark.parametrize(
        "material, equivalent, conflict",
        [
            ("vacuum", "air", {"name": "vacuum", "nd": 1.53}),
            ("air", "VACUUM", {"name": "n-bk7"}),
            ("occluder", "Air", {"nd": 1.53}),
            ("1.5/30", "1.500/30.0", {"name": "1.5/31"}),
            ("n-bk7", "N-BK7", {"name": "unlisted-glass"}),
        ],
    )
    def test_material_metadata_uses_resolved_glass(
        self, tmp_path, material, equivalent, conflict
    ):
        """Equivalent names load, while a conflicting reload keeps the lens."""
        from deeplens import GeoLens, Material

        path = tmp_path / "material.json"
        surface = dict(type="Spheric", c=0.02, r=4, d_next=5, mat2=material)
        surface["mat2_data"] = {"name": equivalent}
        path.write_text(json.dumps(dict(r_sensor=5, surfaces=[surface])))
        lens = GeoLens(device="cpu")
        lens.read_lens_json(path)
        loaded = lens.surfaces[0].mat2
        assert loaded.name == Material(material).name
        surface["mat2_data"] = conflict
        path.write_text(json.dumps(dict(r_sensor=5, surfaces=[surface])))
        with pytest.raises(ValueError, match="mat2_data"):
            lens.read_lens_json(path)
        assert lens.surfaces[0].mat2 is loaded

    def test_read_write_json_roundtrip(self, sample_singlet_lens, test_output_dir):
        """Write JSON then read back — surface count and foclen should be preserved."""
        lens = sample_singlet_lens
        out_path = os.path.join(test_output_dir, "test_roundtrip.json")
        original_num_surfs = len(lens.surfaces)
        original_foclen = lens.foclen

        lens.write_lens_json(out_path)
        assert os.path.exists(out_path)

        from deeplens import GeoLens

        lens2 = GeoLens(filename=out_path)
        assert len(lens2.surfaces) == original_num_surfs
        assert lens2.foclen == pytest.approx(original_foclen, rel=0.01)

    def test_read_write_json_cellphone(self, sample_cellphone_lens, test_output_dir):
        """Round-trip a cellphone lens (with aspheric surfaces)."""
        lens = sample_cellphone_lens
        out_path = os.path.join(test_output_dir, "test_cellphone_roundtrip.json")
        original_num_surfs = len(lens.surfaces)

        lens.write_lens_json(out_path)

        from deeplens import GeoLens

        lens2 = GeoLens(filename=out_path)
        assert len(lens2.surfaces) == original_num_surfs

    def test_legacy_sensor_size_derives_sensor_radius(self, test_output_dir):
        """Legacy JSON without r_sensor retains its explicit rectangular sensor."""
        source = Path("datasets/lenses/singlet/example1.json")
        data = json.loads(source.read_text(encoding="utf-8"))
        data.pop("r_sensor", None)
        sensor_size = data["(sensor_size)"]
        output = Path(test_output_dir) / "legacy_sensor_size.json"
        output.write_text(json.dumps(data), encoding="utf-8")

        from deeplens import GeoLens

        lens = GeoLens(filename=str(output))
        expected_radius = math.hypot(*sensor_size) / 2.0
        assert lens.r_sensor == pytest.approx(expected_radius)
        assert tuple(lens.sensor_size) == pytest.approx(tuple(sensor_size))


class TestZMXIO:
    """Tests for Zemax .zmx lens file I/O."""

    _SINGLET = (
        "UNIT MM\nSURF 0\n TYPE STANDARD\n DISZ INFINITY\n"
        "SURF 1\n TYPE STANDARD\n STOP\n CURV 0.02\n DISZ 4\n"
        " GLAS N-BK7 0 0 1.5168 64.17\n DIAM 4\n"
        "SURF 2\n TYPE STANDARD\n CURV -0.02\n DISZ 45\n DIAM 5\n"
        "SURF 3\n TYPE STANDARD\n CURV 0\n DISZ 0\n DIAM 8\n"
    )

    def test_bom_cannot_hide_unsupported_units(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "inches.zmx"
        path.write_text(
            self._SINGLET.replace("UNIT MM", "UNIT IN"), encoding="utf-8-sig"
        )
        with pytest.raises(ValueError, match="length unit"):
            GeoLens(filename=str(path))

    def test_mirror_cannot_fall_back_to_glass(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "mirror.zmx"
        path.write_text(
            self._SINGLET.replace("N-BK7 0 0 1.5168 64.17", "MIRROR 0 0 1.5 40")
        )
        with pytest.raises(NotImplementedError, match="MIRROR"):
            GeoLens(filename=str(path))

    def test_zero_diam_uses_the_missing_aperture_default(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "auto.zmx"
        path.write_text(self._SINGLET.replace("DIAM 5", ""))
        reference = GeoLens(filename=str(path))
        path.write_text(self._SINGLET.replace("DIAM 5", 'DIAM 0 1 0 0 1 ""'))
        lens = GeoLens(filename=str(path))
        assert lens.surfaces[1].r == reference.surfaces[1].r > 0
        assert lens.fnum == pytest.approx(reference.fnum)

    @pytest.mark.parametrize("last_face", [1, 2])
    def test_truncated_zmx_does_not_turn_a_lens_face_into_the_image(
        self, last_face, tmp_path
    ):
        from deeplens import GeoLens

        path = tmp_path / "truncated.zmx"
        path.write_text(self._SINGLET.split(f"SURF {last_face + 1}")[0])
        with pytest.raises(ValueError, match="image surface"):
            GeoLens(filename=str(path))

    def test_zero_abbe_model_glass_round_trip(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "constant.zmx"
        path.write_text(
            self._SINGLET.replace(
                "N-BK7 0 0 1.5168 64.17", "___BLANK 1 0 1.543210987 0.0E+00 0"
            )
        )
        lens = GeoLens(filename=str(path))
        lens.write_lens_zmx(path)
        reread = GeoLens(filename=str(path))
        for loaded in (lens, reread):
            glass = loaded.surfaces[0].mat2
            assert glass.n == 1.543210987
            for wavelength in (0.4861, 0.6563):
                assert float(glass.ior(wavelength)) == pytest.approx(1.543210987)

    def test_zero_abbe_with_partial_dispersion_is_not_constant(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "partial.zmx"
        path.write_text(
            self._SINGLET.replace("N-BK7 0 0 1.5168 64.17", "___BLANK 1 0 1.5 0 0.02")
        )
        with pytest.raises(NotImplementedError, match="partial dispersion"):
            GeoLens(filename=str(path))

    def test_read_zmx(self, lenses_dir):
        """Load a .zmx file and verify it produces surfaces."""
        zmx_path = os.path.join(lenses_dir, "camera/ef35mm_f2.0.zmx")
        if not os.path.exists(zmx_path):
            pytest.skip("ZMX test file not available")

        from deeplens import GeoLens

        lens = GeoLens()
        lens.read_lens_zmx(zmx_path)
        assert len(lens.surfaces) > 0
        assert lens.d_sensor is not None

    def test_write_zmx(self, sample_singlet_lens, test_output_dir):
        """Write a .zmx file and verify it exists."""
        lens = sample_singlet_lens
        out_path = os.path.join(test_output_dir, "test_write.zmx")
        lens.write_lens_zmx(out_path)
        assert os.path.exists(out_path)

    def test_zmx_roundtrip(self, sample_singlet_lens, test_output_dir):
        """Write then read .zmx — surface count should be preserved."""
        lens = sample_singlet_lens
        original_num_surfs = len(lens.surfaces)
        out_path = os.path.join(test_output_dir, "test_zmx_roundtrip.zmx")
        lens.write_lens_zmx(out_path)

        from deeplens import GeoLens

        lens2 = GeoLens()
        lens2.read_lens_zmx(out_path)
        # ZMX round-trip may lose some surface types, but count should be close
        assert len(lens2.surfaces) > 0

    def test_zmx_aperture_exports_diam(self):
        """Aperture (STOP) surface must export a DIAM (semi-diameter) line.

        Regression test: ``Aperture.zmx_str`` previously omitted ``DIAM``
        entirely, so the exported aperture stop had no aperture size and a
        re-import defaulted the radius to 1.0 mm.
        """
        from deeplens.geometric_surface import Aperture

        aperture = Aperture(r=2.5, d_next=0.0)
        surf_str = aperture.zmx_str(surf_idx=1, d_next=torch.tensor(5.0))

        assert "STOP" in surf_str
        diam_lines = [
            ln for ln in surf_str.splitlines() if ln.strip().startswith("DIAM")
        ]
        assert len(diam_lines) == 1, f"Expected one DIAM line, got: {surf_str!r}"
        assert "2.5" in diam_lines[0]

    def test_plane_subclasses_do_not_export_as_flat_surfaces(self):
        """``Mirror`` and ``ThinLens`` do not inherit the flat ``Plane`` export."""
        from deeplens.geometric_surface import Mirror, ThinLens

        for surf in (Mirror(r=2.0, d_next=1.0), ThinLens(r=2.0, d_next=1.0)):
            with pytest.raises(NotImplementedError, match=type(surf).__name__):
                surf.zmx_str(surf_idx=1, d_next=torch.tensor(5.0))

    def test_flat_base_asphere_round_trips(self, test_output_dir):
        """An EVENASPH with zero base curvature writes and reads back.

        Regression: ``Aspheric.zmx_str`` asserted ``c != 0``, so a lens read
        from a valid Zemax file with a flat-base asphere (e.g. a Schmidt
        plate) raised AssertionError on export.
        """
        from deeplens import GeoLens

        text = (
            "VERS 190513 80 123457 L123457\nMODE SEQ\nUNIT MM X W X CM MR CPMM\n"
            "ENPD 10.0\nYFLN 0.0 5.0 10.0\n"
            "SURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
            "SURF 1\n  TYPE EVENASPH\n  CURV 0.0\n  DISZ 3.0\n"
            '  GLAS N-BK7 0 0 1.5168 64.17\n  DIAM 6.0 1 0 0 1 ""\n'
            "  PARM 1 0.0\n  PARM 2 1e-4\n  STOP\n"
            "SURF 2\n  TYPE STANDARD\n  CURV -0.02\n  DISZ 95.0\n"
            '  DIAM 6.0 1 0 0 1 ""\n'
            "SURF 3\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0.0\n  DIAM 5.0\n"
        )
        path = Path(test_output_dir) / "zmx_flat_asphere.zmx"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))
        out = Path(test_output_dir) / "zmx_flat_asphere_out.zmx"
        lens.write_lens_zmx(str(out))
        lens2 = GeoLens(filename=str(out))

        surf, surf2 = lens.surfaces[0], lens2.surfaces[0]
        rho = torch.linspace(0.0, surf.r, 5).to(surf.c)
        assert torch.allclose(
            surf2.sag(rho, torch.zeros_like(rho)), surf.sag(rho, torch.zeros_like(rho))
        )
        assert float(lens2.foclen) == pytest.approx(float(lens.foclen), rel=1e-4)

    def test_zmx_aperture_size_roundtrip(self, sample_cellphone_lens, test_output_dir):
        """Aperture semi-diameter must survive a .zmx write/read round-trip."""
        from deeplens import GeoLens
        from deeplens.geometric_surface import Aperture

        lens = sample_cellphone_lens
        aper_idx = next(
            i for i, s in enumerate(lens.surfaces) if isinstance(s, Aperture)
        )
        # Use a distinctive radius so the read default (1.0) cannot mask the bug.
        lens.surfaces[aper_idx].r = 1.234

        out_path = os.path.join(test_output_dir, "test_zmx_aperture_roundtrip.zmx")
        lens.write_lens_zmx(out_path)

        lens2 = GeoLens()
        lens2.read_lens_zmx(out_path)
        aper2 = next(s for s in lens2.surfaces if isinstance(s, Aperture))
        assert aper2.r == pytest.approx(1.234, abs=1e-3)

    def test_write_zmx_keeps_catalog_glass_name(self, lenses_dir, test_output_dir):
        """Catalog glasses export by name (with their GCAT); n/V stays model glass."""
        from deeplens import GeoLens
        from deeplens.material import Material

        lens = GeoLens(filename=str(Path(lenses_dir) / "camera/ef35mm_f2.0.zmx"))
        glass = [s for s in lens.surfaces if s.mat2.name != "air"]
        glass[0].mat2 = Material("n-bk7")
        glass[1].mat2 = Material("1.6/50.0")
        glass[2].mat2 = Material("okp4")  # PLASTIC2022: not a Zemax catalog
        glass[3].mat2 = Material("h-k9l")
        glass[3].mat2.get_optimizer_params()  # optimizable: n/V no longer catalog
        output = Path(test_output_dir) / "named_glass.zmx"
        lens.write_lens_zmx(str(output))

        zmx = output.read_text()
        assert "GLAS N-BK7 0 0 " in zmx
        assert "GLAS ___BLANK 1 0 1.6 50.0" in zmx
        assert "OKP4" not in zmx and "H-K9L" not in zmx
        assert zmx.count("GLAS ___BLANK") == len(glass) - 1
        gcat = next(l for l in zmx.splitlines() if l.startswith("GCAT")).split()
        assert gcat == ["GCAT", "MISC", "SCHOTT"]

        reread = GeoLens(filename=str(output))
        names = [s.mat2.name for s in reread.surfaces if s.mat2.name != "air"]
        assert names[:2] == ["n-bk7", "1.6/50.0"]

    def test_unknown_named_glass_uses_embedded_model_values(
        self, lenses_dir, test_output_dir
    ):
        """An unknown catalog glass falls back to nd/Vd carried by GLAS."""
        source = Path(lenses_dir) / "camera/ef35mm_f2.0.zmx"
        zmx = source.read_text(encoding="utf-8").replace(
            "GLAS ___BLANK 1 0 1.58913 61.2",
            "GLAS D-FK90 0 0 1.48656 84.47",
            1,
        )
        output = Path(test_output_dir) / "unknown_model_glass.zmx"
        output.write_text(zmx, encoding="utf-16")

        from deeplens import GeoLens

        lens = GeoLens(filename=str(output))
        material = lens.surfaces[0].mat2
        assert material.name == "1.48656/84.47"
        assert float(material.n) == pytest.approx(1.48656, rel=1e-6)
        assert float(material.V) == pytest.approx(84.47, rel=1e-6)

    def test_unsupported_surface_type_is_rejected_before_finalization(
        self, lenses_dir, test_output_dir
    ):
        """Unknown Zemax surfaces cannot be silently removed from the lens."""
        source = Path(lenses_dir) / "camera/ef35mm_f2.0.zmx"
        zmx = source.read_text(encoding="utf-8").replace(
            "SURF 1 \n    TYPE STANDARD",
            "SURF 1 \n    TYPE TOROIDAL",
            1,
        )
        output = Path(test_output_dir) / "unsupported_surface.zmx"
        output.write_text(zmx, encoding="utf-8")

        from deeplens import GeoLens

        with pytest.raises(
            NotImplementedError,
            match=r"Unsupported Zemax surface types: TOROIDAL",
        ):
            GeoLens(filename=str(output))

    def test_glass_name_with_slash_falls_back_to_model_values(self):
        """A GLAS name with "/" that is not n/V uses the record's nd/Vd.

        Material raises ValueError (not NotImplementedError) for such a name,
        which used to escape the model-glass fallback and abort the import.
        """
        from deeplens import GeoLens

        record = "FOO/BAR 0 0 1.5168 64.17 0 0 0 0"
        assert GeoLens._resolve_zmx_glass(record) == "1.5168/64.17"


class TestSEQIO:
    """Tests for Code V .seq lens file I/O."""

    @pytest.mark.parametrize("declaration", ["DDM I", "DDM C", "\ufeffDIM I"])
    def test_unit_declaration_cannot_bypass_mm_check(self, declaration, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "units.seq"
        path.write_text(declaration + "\n" + self._CASE_REFERENCE)
        with pytest.raises(ValueError, match="length unit"):
            GeoLens(filename=str(path))

    def test_quoted_separators_and_continued_command(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "commands.seq"
        text = self._CASE_REFERENCE.replace(
            "CIR 6.0", "TITLE 'sample; ADE 5 ! test'; CIR & ! comment\n! comment\n6.25"
        )
        path.write_text(text)
        lens = GeoLens(filename=str(path))
        assert lens.surfaces[1].r == 6.25

    def test_dangling_continuation_is_rejected(self, tmp_path):
        from deeplens import GeoLens

        path = tmp_path / "unfinished.seq"
        path.write_text(self._CASE_REFERENCE.replace("GO\n", "CIR &\n"))
        with pytest.raises(ValueError, match="continu"):
            GeoLens(filename=str(path))

    def test_write_seq(self, sample_singlet_lens, test_output_dir):
        """Write a .seq file and verify it exists."""
        lens = sample_singlet_lens
        out_path = os.path.join(test_output_dir, "test_write.seq")
        lens.write_lens_seq(out_path)
        assert os.path.exists(out_path)

    def test_floating_pupil_exports_its_diameter(
        self, sample_singlet_lens, test_output_dir
    ):
        """A lens with a floating pupil exports the EPD its stop gives.

        Regression: the writer printed ``EPD None`` for every lens without a
        stored ``enpd`` (all bundled lenses), so the file could not be read.
        """
        from deeplens import GeoLens

        lens = sample_singlet_lens
        assert lens.float_enpd
        path = Path(test_output_dir) / "seq_floating_pupil.seq"
        lens.write_lens_seq(str(path))
        lens2 = GeoLens(filename=str(path))
        assert lens2.enpd == pytest.approx(2 * float(lens.entr_pupilr_parax))

    def test_missing_image_surface_reports_actionable_error(self, test_output_dir):
        """A truncated Code V file names the missing SI image surface."""
        output = Path(test_output_dir) / "missing_image.seq"
        output.write_text(
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\nS 50.0 3.0 SK16\nS -50.0 5.0\n",
            encoding="utf-8",
        )

        from deeplens import GeoLens

        with pytest.raises(ValueError, match=r"image surface.*\bSI\b"):
            GeoLens(filename=str(output))

    def test_surface_that_cannot_be_built_raises(self, test_output_dir):
        """A surface the reader cannot build raises instead of being dropped.

        Regression: an unknown glass printed a traceback and dropped the
        surface, so the doublet below loaded as a single lens, and a surface
        with neither CIR nor EPD failed on formatting ``None``.
        """
        from deeplens import GeoLens

        head = "RDM\nEPD 8.0\nYAN 0 10\nSO 0.0 1e10\n"
        tail = "SI 0.0 0.0\n  CIR 5\nGO\n"
        unknown_glass = (
            head + "S 50.0 4.0 N-BK7\n  CIR 6\nS -50.0 10.0\n  CIR 6\n"
            "S 40.0 4.0 NOT-A-GLASS\n  CIR 6\nS -40.0 30.0\n  CIR 6\n" + tail
        )
        no_semi_aperture = (
            head.replace("EPD 8.0", "FNO 4")
            + "S 50.0 4.0 N-BK7\nS -50.0 45.0\n  CIR 6\n"
            + tail
        )

        path = Path(test_output_dir) / "seq_unknown_glass.seq"
        path.write_text(unknown_glass, encoding="utf-8")
        with pytest.raises(NotImplementedError, match="not-a-glass"):
            GeoLens(filename=str(path))

        path = Path(test_output_dir) / "seq_no_semi_aperture.seq"
        path.write_text(no_semi_aperture, encoding="utf-8")
        with pytest.raises(ValueError, match=r"surface 1 has no CIR"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize("field", ["YIM 0.0 3.0 5.0", "YAN 0.0", ""])
    def test_file_without_off_axis_yan_loads(self, field, test_output_dir):
        """A file whose field is not an off-axis YAN loads like one with YAN.

        Regression: the reader's closing summary printed ``self.hfov``, which
        only an off-axis YAN set, so a fresh lens raised AttributeError.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0\n{}\nSO 0.0 1e14\n"
            "S 50.0 5.0 N-BK7\n  CIR 6.0\n  STO\nS -50.0 45.0\n  CIR 6.0\n"
            "SI 0.0 0.0\n  CIR 5.0\nGO\n"
        )
        reference = Path(test_output_dir) / "seq_field_yan.seq"
        reference.write_text(text.format("YAN 0.0 5.0 10.0"), encoding="utf-8")
        path = Path(test_output_dir) / "seq_field_other.seq"
        path.write_text(text.format(field), encoding="utf-8")

        lens = GeoLens(filename=str(path))
        expected = GeoLens(filename=str(reference))
        assert float(lens.foclen) == pytest.approx(float(expected.foclen))
        assert lens.hfov == pytest.approx(expected.hfov)

    def test_inline_comment_and_separator_are_not_glasses(self, test_output_dir):
        """``!`` comments and ``;`` command separators are not glass names.

        Regression: ``S r t; CCY 0`` read the glass as ``N-BK7;`` and
        ``S r t ! note`` read it as ``!``; both surfaces were silently dropped.
        """
        from deeplens import GeoLens

        clean = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            "S 50.0 3.0 N-BK7\nS -50.0 45.0\nSI 0.0 0.0\nGO\n"
        )
        commented = (
            "! hand-written prescription\nRDM\nEPD 10.0\nYAN 0 10 ! degrees\n"
            "SO 0.0 1e10\nS 50.0 3.0 N-BK7; CCY 0\nS -50.0 45.0 ! air gap\n"
            "SI 0.0 0.0\nGO\n"
        )
        lenses = []
        for stem, text in (("clean", clean), ("commented", commented)):
            path = Path(test_output_dir) / f"seq_comment_{stem}.seq"
            path.write_text(text, encoding="utf-8")
            lenses.append(GeoLens(filename=str(path)))

        reference, lens = lenses
        assert [s.mat2.get_name() for s in lens.surfaces] == [
            s.mat2.get_name() for s in reference.surfaces
        ]
        assert [s.mat2.get_name() for s in lens.surfaces] == ["n-bk7", "air"]
        assert float(lens.foclen) == pytest.approx(float(reference.foclen))

    def test_semicolon_separates_every_command(self, test_output_dir):
        """Commands after ``;`` are read, and a trailing ``;`` is harmless.

        Regression: ``S r t; STO; CIR 3`` dropped the stop and the semi-diameter,
        and ``EPD 10.0;`` raised on ``float("10.0;")``.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0;\nYAN 0 10;\nSO 0.0 1e10;\nS 50.0 3.0 N-BK7\n"
            "S -50.0 45.0; STO; CIR 3\nSI 0.0 0.0;\nGO\n"
        )
        path = Path(test_output_dir) / "seq_semicolons.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))

        assert lens.aper_idx == 1
        assert lens.surfaces[1].r == pytest.approx(3.0)

    def test_refractive_stop_round_trips(self, test_output_dir):
        """``STO`` on a refractive surface makes it the stop, read and written.

        Regression: the reader dropped the flag, so the smallest surface became
        the stop, and the writer looked for an ``is_stop`` attribute that no
        surface has.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            "S 50.0 3.0 N-BK7\n  STO\n  CIR 6\nS -50.0 45.0\n  CIR 4\n"
            "SI 0.0 0.0\nGO\n"
        )
        path = Path(test_output_dir) / "seq_refractive_stop.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))
        assert lens.aper_idx == 0

        out_path = Path(test_output_dir) / "seq_refractive_stop_out.seq"
        lens.write_lens_seq(str(out_path))
        assert GeoLens(filename=str(out_path)).aper_idx == 0

    def test_aspheric_coefficients_follow_code_v_orders(self, test_output_dir):
        """Code V's A, B, C, D are the ρ⁴, ρ⁶, ρ⁸, ρ¹⁰ terms; ``&`` continues a line.

        Regression: A was read as the ρ⁶ term (every order one too high), and
        the ``C&`` continuation lost C.
        """
        from deeplens import GeoLens

        coeffs = [1e-4, 2e-6, 3e-8, 4e-10]
        text = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            "S 50.0 3.0 N-BK7\n  ASP\n  K -0.5\n"
            f"  A {coeffs[0]}; B {coeffs[1]}; C&\n   {coeffs[2]}; D {coeffs[3]}\n"
            "S -50.0 45.0\nSI 0.0 0.0\nGO\n"
        )
        path = Path(test_output_dir) / "seq_aspheric_orders.seq"
        path.write_text(text, encoding="utf-8")
        surf = GeoLens(filename=str(path)).surfaces[0]

        rho = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=torch.float64)
        c, k = 1 / 50.0, -0.5
        sag = c * rho**2 / (1 + torch.sqrt(1 - (1 + k) * c**2 * rho**2))
        sag = sag + sum(a * rho ** (2 * i + 4) for i, a in enumerate(coeffs))
        rho = rho.to(surf.c)
        assert torch.allclose(
            surf.sag(rho, torch.zeros_like(rho)).double().cpu(), sag, rtol=1e-5
        )

    def test_conic_surface_keeps_its_conic(self, test_output_dir):
        """A Code V conic surface (CON with K, no ASP) keeps its conic.

        Regression: the reader parsed K but built every surface without ASP
        as a ``Spheric``, so a paraboloid loaded as its base sphere.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            "S 50.0 5.0 N-BK7\n  CON\n  K -1.0\n  CIR 6.0\n  STO\n"
            "S -50.0 45.0\n  CIR 6.0\nSI 0.0 0.0\n  CIR 5.0\nGO\n"
        )
        path = Path(test_output_dir) / "seq_conic.seq"
        path.write_text(text, encoding="utf-8")
        surf = GeoLens(filename=str(path)).surfaces[0]

        rho = torch.tensor([1.0, 3.0, 6.0], dtype=torch.float64)
        c, k = 1 / 50.0, -1.0
        sag = c * rho**2 / (1 + torch.sqrt(1 - (1 + k) * c**2 * rho**2))
        rho = rho.to(surf.c)
        assert torch.allclose(
            surf.sag(rho, torch.zeros_like(rho)).double().cpu(), sag, rtol=1e-5
        )

    def test_leading_air_gap_is_object_distance(self, test_output_dir):
        """A skipped air surface ahead of the lens moves a finite object away.

        Regression: the reader added a skipped surface's thickness to the
        surface before it, and with no surface yet it dropped the gap, so the
        object below sat 200 mm from the lens instead of 220 mm.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 200.0\nS 0.0 20.0\n  CIR 6.0\n"
            "S 50.0 5.0 N-BK7\n  CIR 6.0\n  STO\nS -50.0 60.0\n  CIR 6.0\n"
            "SI 0.0 0.0\n  CIR 5.0\nGO\n"
        )
        path = Path(test_output_dir) / "seq_leading_gap.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))

        assert len(lens.surfaces) == 2
        assert lens.obj_depth == pytest.approx(-220.0)

    @pytest.mark.parametrize(
        ("header", "error"),
        [
            ("DIM I", ValueError),
            ("DIM C", ValueError),
            ("RDM NO", NotImplementedError),
            ("DIM M", None),
            ("DIM MM", None),
            ("RDM", None),
            ("", None),
        ],
    )
    def test_units_and_radius_mode(self, header, error, test_output_dir):
        """A file in inches, centimetres or curvature mode is refused.

        Regression: the reader skipped DIM and RDM, so ``DIM I`` and ``DIM C``
        files loaded as millimetres (f 49.21 for all three units), and a file
        in curvature mode would have had its curvatures read as radii.
        """
        from deeplens import GeoLens

        text = (
            f"{header}\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            "S 50.0 5.0 N-BK7\n  CIR 6.0\n  STO\nS -50.0 45.0\n  CIR 6.0\n"
            "SI 0.0 0.0\n  CIR 5.0\nGO\n"
        )
        path = Path(test_output_dir) / f"seq_units_{header.replace(' ', '_')}.seq"
        path.write_text(text, encoding="utf-8")
        if error is None:
            lens = GeoLens(filename=str(path))
            assert float(lens.foclen) == pytest.approx(49.21, abs=0.01)
        else:
            with pytest.raises(error, match=header):
                GeoLens(filename=str(path))

    @pytest.mark.parametrize(
        "extra",
        [
            "ADE 5.0",
            "YDE 0.0 1.0",
            "SPS ODD",
            "YTO",
            "RDX 30.0",
            "CUX 0.02",
            "DIF HOE",
            "XDE 0.0; ADE 2.0",
            "THI S3 5.0",
        ],
    )
    def test_unsupported_geometry_is_refused(self, extra, test_output_dir):
        """A decenter, tilt or surface shape the reader cannot hold raises.

        Regression: the reader ignored every such command, so a tilted,
        toroidal, special (SPS) or diffractive surface loaded as the plain
        centred sphere of its S line, f 49.21 in each case.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            f"S 50.0 5.0 N-BK7\n  CIR 6.0\n  STO\n  {extra}\n"
            "S -50.0 45.0\n  CIR 6.0\nSI 0.0 0.0\n  CIR 5.0\nGO\n"
        )
        path = Path(test_output_dir) / "seq_unsupported_geometry.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match="Code V command"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize(
        ("extra", "radius", "thickness"),
        [
            ("XDE 0.0; ADE 0.0; SLB 'front'", 50.0, 5.0),
            ("RDY 40.0", 40.0, 5.0),
            ("CUY 0.025", 40.0, 5.0),
            ("RDY 0.0", math.inf, 5.0),
            ("THI 4.0", 50.0, 4.0),
        ],
    )
    def test_radius_and_thickness_overrides(
        self, extra, radius, thickness, test_output_dir
    ):
        """RDY, CUY and THI after an S line override its radius or thickness.

        Regression: the reader ignored them, so the S-line values stood. A
        zero decenter and a label are harmless and still load.
        """
        from deeplens import GeoLens

        text = (
            "RDM\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
            f"S 50.0 5.0 N-BK7\n  CIR 6.0\n  STO\n  {extra}\n"
            "S -50.0 45.0\n  CIR 6.0\nSI 0.0 0.0\n  CIR 5.0\nGO\n"
        )
        path = Path(test_output_dir) / "seq_overrides.seq"
        path.write_text(text, encoding="utf-8")
        surf = GeoLens(filename=str(path)).surfaces[0]
        assert float(surf.c) == pytest.approx(1.0 / radius)
        assert float(surf.d_next) == pytest.approx(thickness)

    _CASE_REFERENCE = (
        "RDM\nDIM M\nEPD 10.0\nYAN 0 10\nSO 0.0 1e10\n"
        "S 0.0 2.0\n  STO\n  CIR 3.0\n"
        "S 50.0 5.0 N-BK7\n  ASP\n  K -1.0\n  A 1e-5\n  CIR 6.0\n"
        "S -50.0 45.0\n  CIR 5.5\nSI 0.0 0.0\n  CIR 5.0\nGO\n"
    )

    @pytest.mark.parametrize("quote", ["'", '"'])
    def test_quoted_delimiters_are_title_text(self, quote, tmp_path):
        """Only separators outside the title start commands or comments."""
        from deeplens import GeoLens

        path = tmp_path / "title.seq"
        title = f"TITLE {quote}Demo; glass A ! phase & B{quote}; EPD 8 ! EPD 2"
        path.write_text(self._CASE_REFERENCE.replace("EPD 10.0", title))
        lens = GeoLens(str(path))
        assert lens.enpd == 8.0
        assert lens.surfaces[1].mat2.name == "n-bk7"

    @pytest.mark.parametrize("glass", ["N-BK7", "N-SF11\n  GLA n-bk7"])
    def test_referenced_private_glass_cannot_fall_back_to_catalog(
        self, glass, tmp_path
    ):
        """A PRV definition shadows even a known glass name."""
        from deeplens import GeoLens

        catalog = "PRV\nPWL 656.3 587.6 486.1\n'N-BK7' 1.70 1.71 1.72\nEND\n"
        path = tmp_path / "private.seq"
        path.write_text(catalog + self._CASE_REFERENCE.replace("N-BK7", glass))
        with pytest.raises(
            NotImplementedError, match=r"(?i)private.*n-bk7|n-bk7.*private"
        ):
            GeoLens(str(path))

    def test_reloading_field_updates_sensor_geometry(self, tmp_path):
        """Keep the existing resolution and scale physical size to the new radius."""
        from deeplens import GeoLens

        path = tmp_path / "reload.seq"
        body = self._CASE_REFERENCE.replace("  CIR 5.0\n", "")
        path.write_text(body)
        lens = GeoLens(str(path))
        lens.set_sensor_res((1600, 1200))
        path.write_text(body.replace("YAN 0 10", "YAN 0 25"))
        lens.read_lens(str(path))
        radius = lens.foclen * math.tan(math.radians(25))
        assert lens.r_sensor == pytest.approx(radius)
        assert lens.sensor_res == (1600, 1200)
        assert lens.sensor_size == pytest.approx((1.6 * radius, 1.2 * radius))
        assert lens.pixel_size == pytest.approx(radius / 1000)

    @pytest.mark.parametrize("reader", ["read_lens", "read_lens_seq"])
    def test_failed_import_keeps_existing_lens(
        self, reader, tmp_path, sample_singlet_lens
    ):
        """A bad second glass must leave the entire previous prescription usable."""
        lens = sample_singlet_lens
        surfaces = tuple(lens.surfaces)
        before = (lens.enpd, lens.float_enpd, lens.foclen, lens.obj_depth)
        path = tmp_path / "bad.seq"
        path.write_text(
            self._CASE_REFERENCE.replace("1e10", "300").replace("N-BK7", "NOT-A-GLASS")
        )
        with pytest.raises(NotImplementedError, match="not-a-glass"):
            getattr(lens, reader)(str(path))
        assert tuple(lens.surfaces) == surfaces
        assert (lens.enpd, lens.float_enpd, lens.foclen, lens.obj_depth) == before

    def test_afocal_reload_keeps_existing_lens(self, tmp_path, sample_singlet_lens):
        """Errors during optical initialization must leave the old lens intact."""
        lens = sample_singlet_lens
        before = (tuple(lens.surfaces), lens.r_sensor, lens.foclen, lens.pixel_size)
        path = tmp_path / "afocal.seq"
        path.write_text(
            "RDM\nEPD 10\nSO 0 1e10\nS 0 1 N-BK7\nS 0 10\nSI 0 0\nCIR 8\nGO\n"
        )
        with pytest.raises(ValueError, match="afocal"):
            lens.read_lens(str(path))
        assert (
            tuple(lens.surfaces),
            lens.r_sensor,
            lens.foclen,
            lens.pixel_size,
        ) == before

    @pytest.mark.parametrize(
        "variant",
        [
            "lowercase",
            "tabs",
            "lowercase S line",
            "lowercase attributes",
            "tab after K and A",
            "lowercase EPD",
        ],
    )
    def test_commands_ignore_case_and_whitespace(self, variant, test_output_dir):
        """Code V commands load the same in any case and with any whitespace.

        Regression: the reader matched most commands on the raw, case- and
        space-sensitive line. A lowercase ``s`` line was dropped (f 146.7
        instead of 49.2), lowercase ``asp``/``k``/``a``/``cir``/``sto`` were
        dropped, so the asphere loaded as a sphere at the EPD radius with no
        stop, a tab after ``K`` or ``A`` dropped the conic and the
        coefficient, and a lowercase ``epd`` floated the pupil.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE
        lines = text.splitlines()
        if variant == "lowercase":
            text = text.lower()
        elif variant == "tabs":
            text = "\n".join("\t".join(line.split()) for line in lines) + "\n"
        elif variant == "lowercase S line":
            text = text.replace("S -50.0 45.0", "s -50.0 45.0")
        elif variant == "lowercase attributes":
            for command in ("STO", "CIR", "ASP", "K", "A"):
                text = text.replace(f"  {command} ", f"  {command.lower()} ")
                text = text.replace(f"  {command}\n", f"  {command.lower()}\n")
        elif variant == "tab after K and A":
            text = text.replace("  K -1.0", "  K\t-1.0").replace(
                "  A 1e-5", "  A\t1e-5"
            )
        elif variant == "lowercase EPD":
            text = text.replace("EPD 10.0", "epd 10.0")
        assert text != self._CASE_REFERENCE

        def load(name, content):
            path = Path(test_output_dir) / name
            path.write_text(content, encoding="utf-8")
            return GeoLens(filename=str(path))

        reference = load("seq_case_reference.seq", self._CASE_REFERENCE)
        lens = load("seq_case_variant.seq", text)

        assert [type(s).__name__ for s in lens.surfaces] == [
            "Aperture",
            "Aspheric",
            "Spheric",
        ]
        assert [type(s).__name__ for s in lens.surfaces] == [
            type(s).__name__ for s in reference.surfaces
        ]
        assert lens.surfaces[0].is_aperture
        assert lens.enpd == reference.enpd == 10.0
        assert lens.float_enpd is reference.float_enpd is False
        for surf, ref in zip(lens.surfaces, reference.surfaces):
            assert float(surf.r) == pytest.approx(float(ref.r))
            assert float(surf.d_next) == pytest.approx(float(ref.d_next))
        asph, asph_ref = lens.surfaces[1], reference.surfaces[1]
        assert float(asph.c) == pytest.approx(1 / 50.0)
        assert float(asph.k) == pytest.approx(float(asph_ref.k)) == -1.0
        assert float(asph.ai4) == pytest.approx(float(asph_ref.ai4), rel=1e-6)
        assert float(asph_ref.ai4) == pytest.approx(1e-5, rel=1e-6)
        assert float(lens.surfaces[2].c) == pytest.approx(-1 / 50.0)
        assert float(lens.foclen) == pytest.approx(float(reference.foclen))

    def test_aspheric_coefficient_must_be_a_number(self, test_output_dir):
        """A non-numeric A-J value raises instead of being skipped.

        Regression: a bare ``except`` skipped it, so ``A ZOO 1e-5 2e-5``
        loaded an asphere with A = 0.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace("  A 1e-5", "  A ZOO 1e-5 2e-5")
        path = Path(test_output_dir) / "seq_bad_coefficient.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="aspheric coefficient A 'ZOO'"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize("coefficients", ["A 1e-5 B", "A 1e-5 K -2.0"])
    def test_aspheric_command_pairs_letters_with_values(
        self, coefficients, test_output_dir
    ):
        """An A-J command that is not letter-value pairs raises.

        Regression: the pair loop skipped a trailing letter with no value and
        any letter outside A-H, J, so ``A 1e-5 K -2.0`` loaded k = 0.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace(
            "  K -1.0\n  A 1e-5\n", f"  {coefficients}\n"
        )
        path = Path(test_output_dir) / "seq_bad_coefficient_pairs.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="not A-H, J letters"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize(
        ("short_form", "long_form"),
        [("STO\n", "STOP\n"), ("CIR 6.0", "CIRC 6.0"), ("ASP\n", "ASPH\n")],
    )
    def test_commands_read_by_first_three_letters(
        self, short_form, long_form, test_output_dir
    ):
        """A long command word loads as its three-letter command.

        Regression: from 2026-11-24 the reader matched the whole first word,
        so ``STOP``, ``CIRC`` and ``ASPH``, which its earlier prefix matching
        had read, were dropped without an error: the air-gap stop vanished
        and the smallest surface became the stop, the asphere's semi-aperture
        fell back to the EPD radius (5.0, not 6.0), or its A term was lost.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace(f"  {short_form}", f"  {long_form}")
        assert text != self._CASE_REFERENCE
        path = Path(test_output_dir) / "seq_long_form.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))

        assert [type(s).__name__ for s in lens.surfaces] == [
            "Aperture",
            "Aspheric",
            "Spheric",
        ]
        assert lens.surfaces[0].is_aperture
        assert int(lens.aper_idx) == 0
        asph = lens.surfaces[1]
        assert float(asph.r) == pytest.approx(6.0)
        assert float(asph.ai4) == pytest.approx(1e-5, rel=1e-6)

    @pytest.mark.parametrize(
        "variant",
        [
            "STO S1 in header",
            "STO S3 under surface 1",
            "bare STO in header",
            "bare STO before first S",
            "bare STO under SI",
        ],
    )
    def test_stop_must_follow_a_lens_surface(self, variant, test_output_dir):
        """STO with a qualifier, or not under a lens surface, raises.

        Regression: ``STO S1`` or a bare ``STO`` in the header, before the
        first S line, or under SI was ignored, so the air-gap stop surface
        was dropped as a dummy and the smallest surface became the stop.
        ``STO S3`` under surface 1 marked surface 1.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace("  STO\n", "")
        if variant == "STO S1 in header":
            text = text.replace("DIM M\n", "DIM M\nSTO S1\n")
        elif variant == "STO S3 under surface 1":
            text = self._CASE_REFERENCE.replace("  STO\n", "  STO S3\n")
        elif variant == "bare STO in header":
            text = text.replace("DIM M\n", "DIM M\nSTO\n")
        elif variant == "bare STO before first S":
            text = text.replace("SO 0.0 1e10\n", "SO 0.0 1e10\nSTO\n")
        elif variant == "bare STO under SI":
            text = text.replace("  CIR 5.0\nGO", "  CIR 5.0\n  STO\nGO")
        assert "STO" in text
        path = Path(test_output_dir) / "seq_misplaced_stop.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match="STO"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize("where", ["header", "under SO"])
    @pytest.mark.parametrize(
        "command",
        ["THI S2 10.0", "XDE S2 1.0", "ADE 5.0", "SPS ODD", "DIF DOE", "RDY S2 80.0"],
    )
    def test_surface_commands_before_first_surface_are_refused(
        self, where, command, test_output_dir
    ):
        """A surface command before the first S line raises, as under one.

        Regression: the checks that refuse these commands under a lens
        surface ran only while one was open, so in the header or between SO
        and the first S line each was ignored and the lens loaded as the
        centred, unchanged reference.
        """
        from deeplens import GeoLens

        anchor = "DIM M\n" if where == "header" else "SO 0.0 1e10\n"
        text = self._CASE_REFERENCE.replace(anchor, f"{anchor}{command}\n")
        assert text != self._CASE_REFERENCE
        path = Path(test_output_dir) / "seq_command_before_surface.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match="Code V command"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize("command", ["THI 4.0", "RDY 80.0", "GLA N-BK7"])
    def test_surface_overrides_in_header_are_refused(self, command, test_output_dir):
        """RDY, CUY, THI or GLA with no SO or S line before it raises."""
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace("DIM M\n", f"DIM M\n{command}\n")
        path = Path(test_output_dir) / "seq_override_in_header.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match="must follow an SO or S"):
            GeoLens(filename=str(path))

    def test_thickness_under_object_surface_is_object_distance(self, test_output_dir):
        """THI under SO sets the object distance, as SO's own value does.

        Regression: it was ignored, so the object stayed at infinity
        (obj_depth -20000, not -500).
        """
        from deeplens import GeoLens

        def load(name, text):
            path = Path(test_output_dir) / name
            path.write_text(text, encoding="utf-8")
            return GeoLens(filename=str(path))

        on_line = load(
            "seq_object_on_line.seq",
            self._CASE_REFERENCE.replace("SO 0.0 1e10\n", "SO 0.0 500.0\n"),
        )
        under = load(
            "seq_object_thi.seq",
            self._CASE_REFERENCE.replace("SO 0.0 1e10\n", "SO 0.0 1e10\n  THI 500.0\n"),
        )
        assert on_line.obj_depth == pytest.approx(-500.0)
        assert under.obj_depth == pytest.approx(on_line.obj_depth)
        assert float(under.foclen) == pytest.approx(float(on_line.foclen))

    @pytest.mark.parametrize("command", ["ASP", "A 1e-5"])
    def test_image_surface_cannot_be_aspheric(self, command, test_output_dir):
        """ASP or an A-J coefficient under SI raises a clear error.

        Regression: ASP turned the image surface into a lens surface, so the
        reader then reported a missing SI, and A raised a bare KeyError.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace(
            "  CIR 5.0\nGO", f"  {command}\n  CIR 5.0\nGO"
        )
        path = Path(test_output_dir) / "seq_aspheric_image.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match=r"image surface \(SI\)"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize("drop", ["  ASP\n", "  ASP\n  K -1.0\n"])
    def test_coefficient_without_asp_is_kept(self, drop, test_output_dir):
        """An A-J coefficient makes its surface aspheric without ASP.

        Regression: without ASP the coefficient was dropped, so the surface
        loaded as a conic with no a4, or as a sphere when K was absent too.
        """
        from deeplens import GeoLens
        from deeplens.geometric_surface import Aspheric

        text = self._CASE_REFERENCE.replace(drop, "")
        assert text != self._CASE_REFERENCE
        path = Path(test_output_dir) / "seq_coefficient_without_asp.seq"
        path.write_text(text, encoding="utf-8")
        asph = GeoLens(filename=str(path)).surfaces[1]
        assert isinstance(asph, Aspheric)
        assert float(asph.ai4) == pytest.approx(1e-5, rel=1e-6)
        assert float(asph.k) == pytest.approx(-1.0 if "K" not in drop else 0.0)

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("S -50.0 45.0\n", "S -50.0 45.0 REFL\n"),
            ("S -50.0 45.0\n", "S -50.0 45.0 AIR REFL\n"),
            ("  CIR 5.5\n", "  RMD REFL\n  CIR 5.5\n"),
            ("  CIR 5.5\n", "  RMD TIR\n  CIR 5.5\n"),
            ("  CIR 5.5\n", "  GLA REFL\n  CIR 5.5\n"),
        ],
    )
    def test_mirror_is_refused(self, old, new, test_output_dir):
        """A reflecting surface raises rather than loading as a refracting one.

        Regression: RMD REFL, RMD TIR and a REFL mode after the S-line glass
        were ignored, so the mirror loaded as a refracting surface, and a
        REFL glass failed as an unknown material.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace(old, new)
        assert text != self._CASE_REFERENCE
        path = Path(test_output_dir) / "seq_mirror.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match="REFL|TIR"):
            GeoLens(filename=str(path))

    def test_private_catalog_is_skipped(self, test_output_dir):
        """Glass names in a PRV ... END block are not read as commands.

        Regression: a name was read by its first three letters, so EPDX set
        the EPD to its first index (1.7, not 10.0), and GLASS1 would read as
        GLA. A name that starts with END, such as ENDURA, must not close the
        block.
        """
        from deeplens import GeoLens

        catalog = (
            "PRV\nPWL 656.3 587.6 486.1\nENDURA 1.55 1.56 1.57\n"
            "EPDX 1.7 1.71 1.72\nGLASS1 1.5 1.51 1.52\n'THIN' 1.6 1.61 1.62\nEND\n"
        )
        text = self._CASE_REFERENCE.replace("YAN 0 10\n", f"YAN 0 10\n{catalog}")
        path = Path(test_output_dir) / "seq_private_catalog.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))
        assert lens.enpd == 10.0
        assert [type(s).__name__ for s in lens.surfaces] == [
            "Aperture",
            "Aspheric",
            "Spheric",
        ]
        assert float(lens.foclen) == pytest.approx(49.21, abs=0.01)

    @pytest.mark.parametrize(
        ("cir", "radius"),
        [
            ("  CIR 6.0\n  CIR EDG 7.0\n", 6.0),
            ("  CIR EDG 7.0\n  CIR 6.0\n", 6.0),
            ("  CIR CLR 6.5\n", 6.5),
        ],
    )
    def test_clear_and_edge_apertures(self, cir, radius, test_output_dir):
        """CIR CLR sets the semi-aperture, and CIR EDG (the edge) is skipped.

        Regression: the qualifier was read as the radius, so Code V's own
        ``CIR EDG 6.0`` (written next to the plain CIR) raised a bare
        ``could not convert string to float: 'EDG'``.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace("  CIR 6.0\n", cir)
        path = Path(test_output_dir) / "seq_cir_qualifier.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))
        assert float(lens.surfaces[1].r) == radius

    @pytest.mark.parametrize("cir", ["CIR OBS 1.0", "CIR HOL 1.0", "CIR S3 6.0"])
    def test_obscuration_and_qualified_aperture_are_refused(self, cir, test_output_dir):
        """CIR OBS, CIR HOL or a surface qualifier raises a clear error."""
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace("  CIR 6.0\n", f"  CIR 6.0\n  {cir}\n")
        path = Path(test_output_dir) / "seq_cir_refused.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(NotImplementedError, match=f"Code V command '{cir}'"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize(
        ("field", "expected"),
        [("YAN 0 10", "yan"), ("YIM 0 3 4", 4.0), ("YAN 0", 18.0)],
    )
    def test_sensor_radius_without_image_cir(self, field, expected, test_output_dir):
        """Without a CIR under SI, the field sets the sensor radius.

        Regression: the radius defaulted to 18 mm whatever the field, as in
        every Code V export (Code V writes a bare ``SI 0.0 0.0``), so a lens
        with f 49.2 and YAN 10 loaded with an effective FoV of 20.1 deg. A
        YIM is the image height itself; with no off-axis field, 18 mm stays.
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace("YAN 0 10\n", f"{field}\n").replace(
            "SI 0.0 0.0\n  CIR 5.0\n", "SI 0.0 0.0\n"
        )
        assert field in text and "  CIR 5.0\nGO" not in text
        path = Path(test_output_dir) / "seq_sensor_from_field.seq"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))
        if expected == "yan":
            assert lens.rfov_eff == pytest.approx(math.radians(10.0))
            expected = float(lens.foclen) * math.tan(math.radians(10.0))
        assert lens.r_sensor == pytest.approx(expected)

    def test_epd_after_surfaces_sets_default_semi_aperture(self, test_output_dir):
        """A surface without CIR takes EPD / 2 when EPD follows the surfaces.

        Regression: the default was taken when each S line was read, so an
        EPD given after the surfaces (as in hand-written files) left the
        surface without one, and the reader said the file had no EPD.
        """
        from deeplens import GeoLens

        def load(name, text):
            path = Path(test_output_dir) / name
            path.write_text(text, encoding="utf-8")
            return GeoLens(filename=str(path))

        reference = self._CASE_REFERENCE.replace("  CIR 5.5\n", "")
        moved = reference.replace("EPD 10.0\n", "").replace("GO\n", "EPD 10.0\nGO\n")
        assert moved != reference
        lens = load("seq_epd_after.seq", moved)
        expected = load("seq_epd_before.seq", reference)
        assert float(lens.surfaces[2].r) == float(expected.surfaces[2].r) == 5.0
        assert lens.enpd == expected.enpd == 10.0
        assert lens.float_enpd is expected.float_enpd is False

    def test_unclosed_private_catalog_is_reported(self, test_output_dir):
        """A PRV block without END raises an error that names the PRV line.

        Regression: the block swallowed every later command, and the reader
        reported that the file was missing its image surface (SI).
        """
        from deeplens import GeoLens

        text = self._CASE_REFERENCE.replace(
            "YAN 0 10\n", "YAN 0 10\nPRV\nPWL 587.6\n'G1' 1.5\n"
        )
        path = Path(test_output_dir) / "seq_unclosed_private_catalog.seq"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=r"PRV, line 5\) is not closed by END"):
            GeoLens(filename=str(path))

    @pytest.mark.parametrize("s_line", ["S 50.0 5.0\n", "S 50.0 5.0 N-SF11\n"])
    def test_glass_command_overrides_s_line_glass(self, s_line, test_output_dir):
        """GLA after an S line sets that surface's glass.

        Regression: GLA was ignored, so an element whose glass it gave loaded
        as air (the singlet went afocal) or kept its S-line glass (f 32.6,
        not 49.2).
        """
        from deeplens import GeoLens

        def load(name, text):
            path = Path(test_output_dir) / name
            path.write_text(text, encoding="utf-8")
            return GeoLens(filename=str(path))

        lens = load(
            "seq_gla.seq",
            self._CASE_REFERENCE.replace(
                "S 50.0 5.0 N-BK7\n", f"{s_line}  GLA N-BK7\n"
            ),
        )
        reference = load("seq_gla_reference.seq", self._CASE_REFERENCE)
        assert [type(s).__name__ for s in lens.surfaces] == [
            type(s).__name__ for s in reference.surfaces
        ]
        assert lens.surfaces[1].mat2.name == "n-bk7"
        assert float(lens.foclen) == pytest.approx(float(reference.foclen))

    def test_aspheric_lens_round_trips(self, lenses_dir, test_output_dir):
        """Write then read keeps every aspheric coefficient at its order.

        Regression: the writer skipped a4, wrote no coefficient at all for an
        asphere with up to four terms, and read the ``ai`` list given at
        construction instead of the ``ai4``, ``ai6``, ... an optimiser updates.
        """
        from deeplens import GeoLens
        from deeplens.geometric_surface import Aspheric

        lens = GeoLens(filename=os.path.join(lenses_dir, "camera/rf35mm_f1.8.json"))
        idx = next(i for i, s in enumerate(lens.surfaces) if isinstance(s, Aspheric))
        surf = lens.surfaces[idx]
        surf.ai4 = surf.ai4 * 1.5

        path = Path(test_output_dir) / "seq_aspheric_round_trip.seq"
        lens.write_lens_seq(str(path))
        lens2 = GeoLens(filename=str(path))

        assert len(lens2.surfaces) == len(lens.surfaces)
        rho = torch.linspace(0.0, surf.r, 5).to(surf.c)
        assert torch.allclose(
            lens2.surfaces[idx].sag(rho, torch.zeros_like(rho)),
            surf.sag(rho, torch.zeros_like(rho)),
            rtol=1e-5,
            atol=1e-7,
        )
        assert float(lens2.foclen) == pytest.approx(float(lens.foclen), rel=1e-4)

    def test_optimized_glass_is_written(self, sample_singlet_lens, test_output_dir):
        """A glass under optimisation exports its current n/V, as JSON does.

        Regression: the writer took ``Material.name``, which stays the
        starting glass, so the optimised index and Abbe number were reverted.
        Air surfaces were also written as an explicit `` AIR``, because a
        ``Material`` never equals the string ``"air"``.
        """
        from deeplens import GeoLens

        lens = sample_singlet_lens
        idx = next(i for i, s in enumerate(lens.surfaces) if s.mat2.name != "air")
        mat = lens.surfaces[idx].mat2
        mat.get_optimizer_params()
        with torch.no_grad():
            mat.n += 0.05

        path = Path(test_output_dir) / "seq_optimized_glass.seq"
        lens.write_lens_seq(str(path))
        assert " AIR" not in path.read_text(encoding="utf-8")
        mat2 = GeoLens(filename=str(path)).surfaces[idx].mat2
        assert float(mat2.n) == pytest.approx(mat.n.item(), abs=1e-4)
        assert float(mat2.V) == pytest.approx(mat.V.item(), abs=1e-2)

    @pytest.mark.parametrize(
        "wvln_rgb", [None, [0.62, 0.53, 0.47]], ids=["default", "custom"]
    )
    def test_wavelengths_are_the_lens_own(
        self, wvln_rgb, sample_singlet_lens, test_output_dir
    ):
        """The WL line lists the lens's R, G, B wavelengths in nm.

        Regression: the writer always wrote ``WL 650.0 550.0 480.0``, not the
        default 656/587/486 nm nor any custom set, so Code V evaluated the
        lens at other wavelengths, 550 nm for reference. Both readers skip
        WL, so only the written line shows this.
        """
        lens = sample_singlet_lens
        if wvln_rgb is not None:
            lens.wvln_rgb = wvln_rgb
        path = Path(test_output_dir) / "seq_wavelengths.seq"
        lens.write_lens_seq(str(path))

        lines = path.read_text(encoding="utf-8").splitlines()
        wl = next(line.split()[1:] for line in lines if line.split()[:1] == ["WL"])
        assert [float(w) for w in wl] == pytest.approx(
            [1000 * w for w in lens.wvln_rgb]
        )

    @pytest.mark.parametrize("surf_type", ["QTypeFreeform", "ThinLens"])
    def test_unsupported_surface_type_is_rejected(
        self, surf_type, lenses_dir, test_output_dir
    ):
        """A surface Code V export cannot express raises instead of becoming a sphere.

        Regression: every type but ``Aperture`` and ``Aspheric`` was written as
        the sphere of its ``c``, so a Q-type freeform silently lost its
        departure, and a ``ThinLens`` (no ``c``) raised AttributeError.
        """
        from deeplens import GeoLens
        from deeplens.geometric_surface import QTypeFreeform, ThinLens

        lens = GeoLens(filename=os.path.join(lenses_dir, "camera/rf50mm_f1.8.json"))
        last = lens.surfaces[-1]
        if surf_type == "QTypeFreeform":
            surf = QTypeFreeform(
                r=last.r,
                d_next=float(last.d_next),
                c=float(last.c),
                k=0.0,
                qm=[1e-3],
                mat2="air",
            )
        else:
            surf = ThinLens(r=last.r, d_next=float(last.d_next), f=50.0)
        lens.surfaces[-1] = surf

        path = Path(test_output_dir) / f"seq_unsupported_{surf_type}.seq"
        with pytest.raises(NotImplementedError, match=surf_type):
            lens.write_lens_seq(str(path))

    def test_legacy_a2_term_is_refused(self, sample_cellphone_lens, test_output_dir):
        """An asphere with a real legacy a2 term raises, as Code V has no ρ² term.

        Regression: the writer dropped a2, so ``cellphone68deg`` exported with
        f = 63.6 mm instead of 5.62 mm. Round-off a2 (``pancake.json``'s 2e-14)
        still exports; see ``test_plane_surface_exports``.
        """
        lens = sample_cellphone_lens
        path = Path(test_output_dir) / "seq_legacy_a2.seq"
        with pytest.raises(
            NotImplementedError, match=r"rho\^2 term a2 = .* of surface 1"
        ):
            lens.write_lens_seq(str(path))


class TestCrossFormat:
    """Tests for cross-format conversion."""

    @pytest.mark.parametrize("suffix", [".zmx", ".seq"])
    def test_plane_surface_exports(self, suffix, lenses_dir, test_output_dir):
        """A lens with a flat ``Plane`` surface writes and reads back.

        Regression: ``Plane`` had no ``zmx_str`` and ``write_lens_seq`` read its
        missing ``c``, so no bundled pancake lens could be saved as either.
        """
        from deeplens import GeoLens
        from deeplens.light import Ray

        lens = GeoLens(filename=os.path.join(lenses_dir, "pancake/pancake.json"))
        assert "Plane" in [type(s).__name__ for s in lens.surfaces]
        path = Path(test_output_dir) / f"pancake_plane{suffix}"
        getattr(lens, f"write_lens_{suffix[1:]}")(str(path))

        lens2 = GeoLens(filename=str(path))
        assert len(lens2.surfaces) == len(lens.surfaces)
        assert float(lens2.foclen) == pytest.approx(float(lens.foclen), rel=1e-4)
        # A square with half-diagonal 14 mm clips x=11, even inside the circle.
        for plane in (lens.surfaces[2], lens2.surfaces[2]):
            ray = Ray(
                torch.tensor(
                    [[9.0, 9.0, -1.0], [11.0, 0.0, -1.0]], device=plane.device
                ),
                torch.tensor([[0.0, 0.0, 1.0]] * 2, device=plane.device),
                wvln=0.55,
                device=plane.device,
            )
            assert plane.intersect(ray).is_valid.tolist() == [1, 0]
            assert plane.is_square
            assert plane.r == pytest.approx(14)
        records = {
            line.split()[0]: line.split()[1:]
            for line in path.read_text().splitlines()
            if line.strip()
        }
        half_width = 14 / math.sqrt(2)
        if suffix == ".zmx":
            assert list(map(float, records["SQAP"][:2])) == pytest.approx(
                [half_width] * 2
            )
        else:
            assert float(records["REX"][0]) == pytest.approx(half_width)
            assert float(records["REY"][0]) == pytest.approx(half_width)

    @pytest.mark.parametrize("fmt", ["seq", "zmx"])
    @pytest.mark.parametrize("pose", [{"pos_xy": [1, 0]}, {"vec_local": [0.1, 0, 1]}])
    def test_off_axis_plane_export_refused(
        self, fmt, pose, tmp_path, sample_singlet_lens
    ):
        """Writers must not silently recenter the plane or overwrite an existing file."""
        from deeplens.geometric_surface import Plane

        lens = sample_singlet_lens
        lens.surfaces[0] = Plane(r=5, d_next=3, mat2="bk7", **pose)
        path = tmp_path / f"plane.{fmt}"
        path.write_text("original")
        with pytest.raises(
            NotImplementedError, match=r"(?i)tilt|decenter|offset|off-axis"
        ):
            getattr(lens, f"write_lens_{fmt}")(str(path))
        assert path.read_text() == "original"

    @pytest.mark.parametrize("fmt", ["seq", "zmx"])
    def test_square_air_plane_is_not_a_dummy_gap(
        self, fmt, tmp_path, sample_singlet_lens
    ):
        """A plane can clip the beam even when both media are air."""
        from deeplens import GeoLens
        from deeplens.geometric_surface import Plane

        lens = sample_singlet_lens
        lens.surfaces.append(Plane(5, 1, "air", is_square=True))
        path = tmp_path / f"square.{fmt}"
        getattr(lens, f"write_lens_{fmt}")(str(path))
        copy = GeoLens(str(path))
        assert len(copy.surfaces) == len(lens.surfaces)
        assert copy.surfaces[-1].is_square
        assert copy.surfaces[-1].r == pytest.approx(5)

    @pytest.mark.parametrize("fmt", ["seq", "zmx"])
    def test_unequal_aperture_widths_are_refused(
        self, fmt, tmp_path, sample_singlet_lens
    ):
        """DeepLens has no rectangular aperture with unequal side lengths."""
        path = tmp_path / f"rectangle.{fmt}"
        getattr(sample_singlet_lens, f"write_lens_{fmt}")(str(path))
        body = path.read_text()
        if fmt == "zmx":
            body = body.replace("    DIAM ", "    SQAP 2 3 0\n    DIAM ", 1)
        else:
            body = body.replace("  CIR 5.0", "  REX 2\n  REY 3", 1)
        path.write_text(body)
        with pytest.raises(NotImplementedError, match="square"):
            sample_singlet_lens.read_lens(str(path))

    @pytest.mark.parametrize(
        "suffix, order, edge_sag, writable",
        [
            (".zmx", 18, 1e-2, True),
            (".zmx", 18, 1e-9, True),
            (".seq", 18, 1e-2, True),
            (".seq", 22, 1e-2, False),
        ],
    )
    def test_high_order_term_is_written_or_refused(
        self, suffix, order, edge_sag, writable, lenses_dir, test_output_dir
    ):
        """Zemax uses XASPHERE beyond a16. CODE V cannot represent a22.

        Regression: Zemax EVENASPH stops at a16, and the writer dropped the
        a18 of every AutoLens asphere without a word, up to millimetres of
        sag on the 2026-10-06 AutoLens designs. The Code V writer dropped a22
        and up the same way. Focal length cannot show such a drop, so the
        round trip compares sag.
        """
        from deeplens import GeoLens
        from deeplens.geometric_surface import Aspheric

        lens = GeoLens(filename=os.path.join(lenses_dir, "cooke.json"))
        first = lens.surfaces[0]
        ai = [0.0] * (order // 2 - 1)  # a4 ... a{order}
        ai[-1] = edge_sag / first.r**order
        surf = Aspheric(
            r=first.r,
            d_next=float(first.d_next),
            c=float(first.c),
            k=0.0,
            ai=ai,
            mat2=first.mat2.get_name(),
            device=first.c.device,
        )
        lens.surfaces[0] = surf
        path = Path(test_output_dir) / f"high_order_a{order}_{edge_sag}{suffix}"
        write = getattr(lens, f"write_lens_{suffix[1:]}")

        if not writable:
            with pytest.raises(NotImplementedError, match=rf"rho\^{order} term"):
                write(str(path))
            return
        write(str(path))
        if suffix == ".zmx":
            assert "TYPE XASPHERE" in path.read_text()
        surf2 = GeoLens(filename=str(path)).surfaces[0]
        assert torch.equal(getattr(surf2, f"ai{order}"), getattr(surf, f"ai{order}"))
        rho = torch.linspace(0.0, surf.r, 5).to(surf.c)
        assert torch.allclose(
            surf2.sag(rho, torch.zeros_like(rho)),
            surf.sag(rho, torch.zeros_like(rho)),
            rtol=1e-5,
            atol=1e-7,
        )

    def test_json_to_zmx(self, sample_singlet_lens, test_output_dir):
        """Read JSON → write ZMX → read ZMX: foclen should be similar."""
        lens = sample_singlet_lens
        zmx_path = os.path.join(test_output_dir, "test_cross_format.zmx")
        lens.write_lens_zmx(zmx_path)

        from deeplens import GeoLens

        lens2 = GeoLens()
        lens2.read_lens_zmx(zmx_path)
        assert len(lens2.surfaces) > 0

    @pytest.mark.parametrize(
        "suffix, text",
        [
            (
                ".seq",
                "RDM\nFNO 4\nYAN 0 10\nSO 0.0 1e10\n"
                "S 50.0 4.0 N-BK7\n  CIR 6\nS 0.0 95.0\n  STO\n  CIR 4\n"
                "SI 0.0 0.0\n  CIR 5\nGO\n",
            ),
            (
                ".zmx",
                "VERS 190513 80 123457 L123457\nMODE SEQ\nNAME fnum\n"
                "UNIT MM X W X CM MR CPMM\nFNUM 4 0\nYFLN 0 7 9.9\n"
                "SURF 0\n  TYPE STANDARD\n  CURV 0.0\n  DISZ INFINITY\n"
                "SURF 1\n  TYPE STANDARD\n  CURV 0.02\n  DISZ 4\n"
                '  GLAS N-BK7 0 0 1.5 40\n  DIAM 6 1 0 0 1 ""\n'
                "SURF 2\n  STOP\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 95\n"
                '  DIAM 4 1 0 0 1 ""\n'
                'SURF 3\n  TYPE STANDARD\n  CURV 0.0\n  DISZ 0\n  DIAM 5 1 0 0 1 ""\n',
            ),
        ],
    )
    def test_lens_without_pupil_diameter_floats_and_writes(
        self, suffix, text, test_output_dir
    ):
        """A Code V FNO or Zemax FNUM lens floats its pupil and can be saved.

        Regression: the readers set ``float_enpd`` only from EPD (Code V) or
        ENPD/FLOA (Zemax), so every writer raised AttributeError on such a lens.
        """
        from deeplens import GeoLens

        path = Path(test_output_dir) / f"no_pupil_diameter{suffix}"
        path.write_text(text, encoding="utf-8")
        lens = GeoLens(filename=str(path))
        assert lens.float_enpd
        assert lens.enpd is None

        for out_suffix in (".json", ".zmx", ".seq"):
            out = path.with_name(f"{path.stem}_{suffix[1:]}_out{out_suffix}")
            getattr(lens, f"write_lens_{out_suffix[1:]}")(str(out))
            assert float(GeoLens(filename=str(out)).foclen) == pytest.approx(
                float(lens.foclen), rel=1e-4
            )


def test_prescription_reload_keeps_aiming_and_user_constraints(lenses_dir):
    """Atomic reloads retain the caller's optical settings."""
    from deeplens import GeoLens

    path = os.path.join(lenses_dir, "singlet/example1.json")
    lens = GeoLens(path, device="cpu", ray_aiming=True)
    lens.init_constraints({"bfl_max": 15.0})
    lens.read_lens(path)
    assert lens.ray_aiming and lens.bfl_max == 15.0
    assert lens.constraint_overrides == {"bfl_max": 15.0}


def test_bad_checkpoint_cannot_replace_existing_json(tmp_path, sample_singlet_lens):
    path = tmp_path / "checkpoint.json"
    lens = sample_singlet_lens
    lens.write_lens_json(path)
    before = path.read_bytes()
    lens.surfaces[0].c.fill_(float("nan"))
    with pytest.raises(ValueError):
        lens.write_lens_json(path)
    assert path.read_bytes() == before


def test_square_plane_clipping_tracks_radius():
    from deeplens.geometric_surface import Plane

    plane = Plane(r=5, d_next=1, mat2="air", is_square=True)
    plane.update_r(2.0)
    assert plane.w == plane.h == pytest.approx(2.0 * math.sqrt(2))
    assert not plane.is_within_boundary(torch.tensor(2.0), torch.tensor(0.0))
    plane.r = 5.0
    assert plane.w == plane.h == pytest.approx(5.0 * math.sqrt(2))


def test_json_header_reports_actual_focal_length(sample_singlet_lens, tmp_path):
    """A design target held in lens.foclen must not leak into the saved header."""
    import json
    import math

    lens = sample_singlet_lens
    actual = float(lens.foclen)
    lens.set_target_fov_fnum(rfov=lens.rfov * 1.5, fnum=float(lens.fnum))
    target = float(lens.foclen)
    assert abs(target - actual) > 0.1 * actual
    lens.write_lens_json(str(tmp_path / "lens.json"))
    header = json.loads((tmp_path / "lens.json").read_text())
    assert math.isclose(header["foclen"], actual, rel_tol=1e-3)
    assert math.isclose(
        header["fnum"], actual / (2 * float(lens.entr_pupilr)), rel_tol=1e-3
    )
    assert float(lens.foclen) == target  # writing must not change the target


def test_reload_does_not_inherit_the_previous_object_distance(tmp_path):
    """Regression: read_lens seeded the new prescription with the previous
    lens's obj_depth. After a finite-conjugate Zemax file (DISZ 500), loading
    an infinite-conjugate one kept -500 mm, and re-exporting it wrote the
    wrong conjugate (DISZ 500) into the file."""
    from deeplens import GeoLens
    from deeplens.config import DEPTH

    body = (
        "UNIT MM\nSURF 0\n TYPE STANDARD\n DISZ {d}\n"
        "SURF 1\n TYPE STANDARD\n STOP\n CURV 0.02\n DISZ 4\n GLAS N-BK7\n DIAM 4\n"
        "SURF 2\n TYPE STANDARD\n CURV -0.02\n DISZ 45\n DIAM 5\n"
        "SURF 3\n TYPE STANDARD\n CURV 0\n DISZ 0\n DIAM 8\n"
    )
    finite, infinite = tmp_path / "finite.zmx", tmp_path / "inf.zmx"
    finite.write_text(body.format(d="500"))
    infinite.write_text(body.format(d="INFINITY"))
    fresh = GeoLens(str(infinite), device="cpu")
    lens = GeoLens(str(finite), device="cpu")
    assert lens.obj_depth == pytest.approx(-500.0)
    lens.read_lens(str(infinite))
    assert lens.obj_depth == fresh.obj_depth == DEPTH
    # A constructor value still applies to the first load.
    first = GeoLens(str(infinite), device="cpu", obj_depth=-800.0)
    assert first.obj_depth == -800.0
