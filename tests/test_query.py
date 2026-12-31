"""Query correctness against a brute-force scan of the same synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from sstrc7._format import MAS_PER_DEG, RECORD_DTYPE, zone_filename, zones_for_dec_range
from sstrc7.query import Catalog, CatalogNotFound

from .conftest import make_records, write_catalog


def brute_force(directory, ra_min, ra_max, dec_min, dec_max):
    """Reference: read whole zone files and mask, using no index or ordering."""
    kept = []
    for zone_id in zones_for_dec_range(dec_min, dec_max):
        path = directory / zone_filename(zone_id)
        if not path.exists():
            continue
        records = np.fromfile(path, dtype=RECORD_DTYPE)
        ra = records["ra"] / MAS_PER_DEG
        dec = records["dec"] / MAS_PER_DEG
        if ra_min <= ra_max:
            keep = (ra >= ra_min) & (ra <= ra_max)
        else:
            keep = (ra >= ra_min) | (ra <= ra_max)
        keep &= (dec >= dec_min) & (dec <= dec_max)
        kept.append(records[keep])
    return np.concatenate(kept) if kept else np.empty(0, dtype=RECORD_DTYPE)


def sorted_bytes(records):
    return np.sort(records, order=["ra", "dec"]).tobytes()


BOXES = [
    (0.0, 10.0, 0.0, 10.0),
    (359.0, 1.0, -1.0, 1.0),  # wraps through zero
    (5.9, 6.1, 19.9, 20.1),  # RA zone boundary
    (179.9, 180.1, -0.05, 0.05),  # dec zone boundary
    (0.0, 360.0, 89.0, 90.0),  # north cap
    (0.0, 360.0, -90.0, -89.0),  # south cap
    (0.0, 360.0, -90.0, 90.0),  # whole sky
    (300.0, 60.0, -45.0, 45.0),  # wide wrap
    (100.0, 100.0, 0.0, 1.0),  # zero-width RA
    (100.0, 110.0, 5.0, 5.0),  # zero-width dec
]


@pytest.mark.parametrize("box", BOXES)
def test_query_box_matches_brute_force(synthetic_catalog, box):
    catalog = Catalog(synthetic_catalog)
    got = catalog.query_box(*box)
    want = brute_force(synthetic_catalog, *box)
    assert len(got) == len(want)
    assert sorted_bytes(got.records) == sorted_bytes(want)


def test_query_box_accepts_radians(synthetic_catalog):
    catalog = Catalog(synthetic_catalog)
    degrees = catalog.query_box(10.0, 20.0, -5.0, 5.0)
    radians = catalog.query_box(
        np.radians(10.0), np.radians(20.0), np.radians(-5.0), np.radians(5.0), radians=True
    )
    assert sorted_bytes(degrees.records) == sorted_bytes(radians.records)


def test_query_box_reversed_dec_bounds_are_accepted(synthetic_catalog):
    catalog = Catalog(synthetic_catalog)
    forward = catalog.query_box(10.0, 20.0, -5.0, 5.0)
    reverse = catalog.query_box(10.0, 20.0, 5.0, -5.0)
    assert sorted_bytes(forward.records) == sorted_bytes(reverse.records)


def test_query_box_starting_a_rounding_error_below_ra_zero(synthetic_catalog):
    """Regression: -1e-16 % 360 is 360 itself, and there is no RA zone there."""
    catalog = Catalog(synthetic_catalog)
    got = catalog.query_box(-1e-16, 10.0, -5.0, 5.0)
    want = catalog.query_box(0.0, 10.0, -5.0, 5.0)
    assert len(want) > 0
    assert sorted_bytes(got.records) == sorted_bytes(want.records)


def test_query_box_on_empty_region_returns_empty(synthetic_catalog):
    catalog = Catalog(synthetic_catalog)
    field = catalog.query_box(10.0, 10.0, 10.0, 10.0)
    assert len(field) == 0
    assert field.ra.shape == (0,)
    assert field.mag.shape == (0, 18)


@pytest.mark.parametrize(
    "ra,dec,radius",
    [
        (10.0, 0.0, 5.0),
        (0.0, 0.0, 3.0),  # centred on the RA wrap
        (359.5, -2.0, 2.0),
        (30.0, 89.0, 3.0),  # over the north pole
        (200.0, -89.0, 3.0),  # over the south pole
        (120.0, 45.0, 0.5),
    ],
)
def test_query_cone_matches_brute_force(synthetic_catalog, ra, dec, radius):
    catalog = Catalog(synthetic_catalog)
    got = catalog.query_cone(ra, dec, radius)

    everything = brute_force(
        synthetic_catalog, 0.0, 360.0, max(dec - radius, -90.0), min(dec + radius, 90.0)
    )
    ra_r = np.radians(everything["ra"] / MAS_PER_DEG)
    dec_r = np.radians(everything["dec"] / MAS_PER_DEG)
    c_ra, c_dec = np.radians(ra), np.radians(dec)
    cos_sep = np.sin(dec_r) * np.sin(c_dec) + np.cos(dec_r) * np.cos(c_dec) * np.cos(ra_r - c_ra)
    want = everything[cos_sep >= np.cos(np.radians(radius))]

    assert len(got) == len(want)
    assert sorted_bytes(got.records) == sorted_bytes(want)


# --- Cones near a pole -------------------------------------------------------

ARCSEC = 1.0 / 3600.0

#: Cones as (ra, dec, radius) near the north pole; the tests mirror them south.
POLAR_CONES = {
    "two radii short of the pole": (45.0, 87.6, 1.2),
    "between one and two radii short": (45.0, 88.2, 1.2),
    "3 arcsec short of the pole": (200.0, 88.8 - 3 * ARCSEC, 1.2),
    "touching the pole": (123.0, 88.8, 1.2),
    "3 arcsec past the pole": (200.0, 88.8 + 3 * ARCSEC, 1.2),
    "holding the pole": (30.0, 89.3, 1.2),
    "centred on the pole": (0.0, 90.0, 1.2),
    "across 0h": (0.5, 88.2, 1.2),
    "across 0h, holding the pole": (359.5, 89.3, 1.2),
    "narrow": (300.0, 89.6, 0.25),
    "wide, across 0h": (10.0, 80.0, 8.0),
}


def ring(ra, dec, radius, n=360):
    """Points evenly round a circle on the sky, as right ascensions and declinations."""
    a, d, r = np.radians([ra, dec, radius])
    centre = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.cross(centre, east)
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)[:, None]
    x, y, z = (np.cos(r) * centre + np.sin(r) * (np.cos(t) * north + np.sin(t) * east)).T
    return np.degrees(np.arctan2(y, x)) % 360.0, np.degrees(np.arctan2(z, np.hypot(x, y)))


@pytest.fixture(scope="module")
def polar_sky(tmp_path_factory):
    """Both polar caps, as a catalog and every record in it.

    The stars are spread evenly in distance from the pole rather than over the
    sphere, so that the narrowest cones hold some too. Two rings, 2 arcsec
    inside and outside the edge of each of POLAR_CONES, show up a box that is
    drawn a little too tight. One round each pole, less than a pixel wide, does
    it for the fields that end at a pole.
    """
    rng = np.random.default_rng(88)
    n = 60_000
    ra = [rng.uniform(0.0, 360.0, n)]
    dec = [(90.0 - rng.uniform(0.0, 20.0, n)) * rng.choice([-1.0, 1.0], n)]
    for centre_ra, centre_dec, radius in POLAR_CONES.values():
        for pole in (1, -1):
            for hair in (-2 * ARCSEC, 2 * ARCSEC):
                ring_ra, ring_dec = ring(centre_ra, pole * centre_dec, radius + hair)
                ra.append(ring_ra)
                dec.append(ring_dec)
    for pole in (1, -1):
        ring_ra, ring_dec = ring(0.0, pole * 90.0, 4 * ARCSEC)
        ra.append(ring_ra)
        dec.append(ring_dec)

    records = make_records(np.concatenate(ra), np.concatenate(dec), seed=9)
    records["ra"] %= int(360 * MAS_PER_DEG)  # rounding can lift one to 360 itself
    directory = write_catalog(tmp_path_factory.mktemp("poles") / "catalog", records)
    return Catalog(directory), records


def separation(ra, dec, records):
    """Angular distance of every record from a point, in degrees (haversine)."""
    d_ra = np.radians(records["ra"] / MAS_PER_DEG - ra)
    dec_r, c_dec = np.radians(records["dec"] / MAS_PER_DEG), np.radians(dec)
    h = np.sin((dec_r - c_dec) / 2) ** 2 + np.cos(dec_r) * np.cos(c_dec) * np.sin(d_ra / 2) ** 2
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))))


def assert_cone_matches_separation(sky, ra, dec, radius):
    catalog, records = sky
    want = records[separation(ra, dec, records) <= radius]
    assert len(want) > 0, "an empty cone would prove nothing"
    got = catalog.query_cone(ra, dec, radius)
    assert sorted_bytes(got.records) == sorted_bytes(want), f"cone at {ra}, {dec}, radius {radius}"


@pytest.mark.parametrize("pole", [1, -1], ids=["north", "south"])
@pytest.mark.parametrize("cone", POLAR_CONES.values(), ids=POLAR_CONES)
def test_query_cone_near_a_pole(polar_sky, cone, pole):
    """Regression: a cone between one and two radii short of a pole raised.

    Its half width in RA was taken at the edge nearer the pole instead of at its
    centre, which put the arcsine's argument above 1.
    """
    ra, dec, radius = cone
    assert_cone_matches_separation(polar_sky, ra, pole * dec, radius)


@pytest.mark.parametrize("pole", [1, -1], ids=["north", "south"])
@pytest.mark.parametrize("radius", [0.25, 1.2, 3.0, 8.0])
def test_query_cone_from_80_degrees_to_the_pole(polar_sky, radius, pole):
    for i, dec in enumerate(np.linspace(80.0, 90.0, 51)):
        ra = 0.0 if i % 2 else (47.0 * i) % 360.0  # every other one across 0h
        assert_cone_matches_separation(polar_sky, ra, pole * dec, radius)


def test_query_cone_keeps_a_star_on_its_edge(tmp_path):
    """The box searched must not drop a star that the radius itself lets in.

    Seen from (0, 0), a star on the equator is at exactly its own right
    ascension, so the cut compares two equal numbers and always keeps it.
    """
    radii = np.arange(1, 101) / 10.0
    directory = write_catalog(tmp_path / "edge", make_records(radii, np.zeros(radii.size)))
    catalog = Catalog(directory)
    for n_inside, radius in enumerate(radii, start=1):
        assert len(catalog.query_cone(0.0, 0.0, radius)) == n_inside, f"radius {radius}"


def test_star_field_columns(synthetic_catalog):
    catalog = Catalog(synthetic_catalog)
    field = catalog.query_box(0.0, 360.0, -10.0, 10.0)
    assert len(field) > 0

    assert field.ra.min() >= 0.0 and field.ra.max() < 360.0
    assert np.all(np.abs(field.dec) <= 10.0)
    assert field.mag.shape == (len(field), 18)
    assert np.array_equal(field.band("Johnson_R"), field.mag[:, 5], equal_nan=True)
    assert field.visual.shape == (len(field),)
    assert field.at_wavelength(700.0).shape == (len(field),)
    assert np.all(field.source_flags == (0x0010 | 0x0040))
    assert "Gaia Catalog" in field.flags(0)
    assert repr(field).startswith("<StarField:")


def test_band_lookup_rejects_unknown_names(synthetic_catalog):
    field = Catalog(synthetic_catalog).query_box(0.0, 1.0, 0.0, 1.0)
    with pytest.raises(KeyError, match="unknown band"):
        field.band("Johnson_Q")


def test_missing_catalog_raises_a_helpful_error(tmp_path):
    with pytest.raises(CatalogNotFound, match="sstrc7 get"):
        Catalog(tmp_path / "nothing-here")


def test_index_of_wrong_size_is_rejected(tmp_path):
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "sstrc.acc").write_bytes(b"\x00" * 16)
    with pytest.raises(CatalogNotFound):
        Catalog(directory).index


def test_query_box_is_stable_across_repeated_calls(synthetic_catalog):
    """Results must not alias cached memory maps or mutate between calls."""
    catalog = Catalog(synthetic_catalog)
    first = catalog.query_box(0.0, 30.0, -20.0, 20.0)
    snapshot = first.records.copy()
    second = catalog.query_box(0.0, 30.0, -20.0, 20.0)
    assert first.records.tobytes() == snapshot.tobytes()
    assert second.records.tobytes() == snapshot.tobytes()


def test_stars_outside_any_written_zone_are_not_invented(tmp_path):
    records = make_records([100.0, 101.0], [40.0, 40.05])
    directory = write_catalog(tmp_path / "sparse", records)
    catalog = Catalog(directory)
    assert len(catalog.query_box(0.0, 360.0, -90.0, 90.0)) == 2
    assert len(catalog.query_box(0.0, 360.0, -90.0, 0.0)) == 0


def test_query_by_los_projects_onto_the_focal_plane(synthetic_catalog):
    catalog = Catalog(synthetic_catalog)
    rows, cols, mag = catalog.query_by_los(512, 512, 20.0, 20.0, 100.0, 10.0, pad_mult=1.0)
    assert rows.shape == cols.shape == mag.shape
    assert len(rows) > 0
    assert np.all(np.isfinite(rows)) and np.all(np.isfinite(cols))
    # With origin="center" the boresight is at the array centre, so stars from
    # a field this wide must land on both sides of it.
    assert rows.min() < 256 < rows.max()


def test_query_by_los_filter_center_changes_magnitudes(synthetic_catalog):
    catalog = Catalog(synthetic_catalog)
    _, _, plain = catalog.query_by_los(64, 64, 10.0, 10.0, 50.0, 0.0)
    _, _, tuned = catalog.query_by_los(64, 64, 10.0, 10.0, 50.0, 0.0, filter_center=1200.0)
    assert plain.shape == tuned.shape
    assert not np.allclose(plain, tuned)


@pytest.mark.parametrize(
    "angles,expected",
    [
        ([179.5, 180.5], (179.5, 180.5)),  # ordinary span
        ([359.5, 0.5], (359.5, 0.5)),  # wraps through zero
        ([359.519, 0.769, 0.02], (359.519, 0.769)),
        ([42.0], (42.0, 42.0)),  # degenerate
        ([10.0, 20.0, 30.0], (10.0, 30.0)),
        ([350.0, 355.0, 5.0, 10.0], (350.0, 10.0)),
    ],
)
def test_enclosing_ra_arc(angles, expected):
    from sstrc7.query import _enclosing_ra_arc

    assert _enclosing_ra_arc(np.array(angles)) == pytest.approx(expected)


def test_field_bounds_span_the_field_even_across_ra_zero(synthetic_catalog):
    """Regression: min/max over corners describes the wrong arc at the seam.

    Taking min and max of the projected corner RAs puts them on opposite sides
    of RA = 0, so the "box" covered the sky the field does *not* occupy and the
    query silently dropped most of the stars.
    """
    from sstrc7.query import _field_bounds

    fov, pad = 0.5, 1.0
    expected_span = fov * (1.0 + 2.0 * pad)

    for ra in (0.02, 359.98, 0.0, 180.0, 90.0):
        corner_min, corner_max, _ = _field_bounds(
            512, 512, fov / 512, fov / 512, ra, 0.0, 0.0, pad, "center"
        )
        span = (corner_max[0] - corner_min[0]) % 360.0
        assert span == pytest.approx(expected_span, rel=0.1), f"ra={ra} span={span}"


def test_query_by_los_keeps_stars_on_both_sides_of_ra_zero(tmp_path):
    """A field centred on RA = 0 must return the stars either side of the seam."""
    ras = [359.4, 359.7, 0.0, 0.3, 0.6]
    directory = write_catalog(
        tmp_path / "seam", make_records(ras, [0.0] * len(ras), seed=5)
    )
    rows, cols, mag = Catalog(directory).query_by_los(
        512, 512, 4.0, 4.0, 0.0, 0.0, pad_mult=0.0
    )
    assert len(rows) == len(ras)


#: Fields to look for stars on the outermost pixels of: ra, dec, rot, pad_mult, origin.
RIM_FIELDS = {
    "on the equator": (100.0, 0.0, 0.0, 0.0, "center"),
    "a quarter turn": (100.0, 0.0, 90.0, 0.0, "center"),
    "upside down": (100.0, 0.0, 180.0, 0.0, "center"),
    "at a slant": (100.0, 0.0, 30.0, 0.0, "center"),
    "in the north": (200.0, 50.0, 0.0, 0.0, "center"),
    "in the south": (200.0, -50.0, 0.0, 0.0, "center"),
    "across RA zero": (0.0, 20.0, 0.0, 0.0, "center"),
    "padded": (300.0, -20.0, 0.0, 0.25, "center"),
    "boresight on the corner": (300.0, 20.0, 0.0, 0.0, "corner"),
    "boresight on the corner, padded": (300.0, 20.0, 0.0, 0.25, "corner"),
}


@pytest.mark.parametrize("field", RIM_FIELDS.values(), ids=RIM_FIELDS)
def test_query_by_los_returns_the_outermost_pixels(tmp_path, field):
    """Regression: stars in the sensor's last row and column did not come back.

    Positions run from 0 to the sensor's size, and the box searched stopped a
    pixel short of that. Moving it up by a pixel is not enough: a caller that
    rounds a position to the nearest pixel, as sdasim does, has stars of its
    first row and column from -0.5 on. The stars here stand on that whole rim.
    """
    from sstrc7.query import _build_wcs

    ra, dec, rot, pad_mult, origin = field
    height, width, y_fov, x_fov = 80, 120, 2.0, 3.0
    along_row = np.linspace(-0.45 - width * pad_mult, width * (1 + pad_mult) - 0.05, 41)
    along_col = np.linspace(-0.45 - height * pad_mult, height * (1 + pad_mult) - 0.05, 41)
    ends = np.ones(41)
    rows = np.concatenate([along_col[0] * ends, along_col[-1] * ends, along_col, along_col])
    cols = np.concatenate([along_row, along_row, along_row[0] * ends, along_row[-1] * ends])

    boresight = (height / 2, width / 2) if origin == "center" else (0.0, 0.0)
    wcs = _build_wcs(y_fov / height, x_fov / width, ra, dec, rot)
    stars = wcs.wcs_pix2world(cols - boresight[1], rows - boresight[0], 0)
    directory = write_catalog(tmp_path / "rim", make_records(*stars))

    got, _, _ = Catalog(directory).query_by_los(
        height, width, y_fov, x_fov, ra, dec, rot, pad_mult=pad_mult, origin=origin
    )
    assert len(got) == len(rows)


# --- Fields near a pole ------------------------------------------------------

#: Where a pole lies, in half widths and half heights from the boresight.
POLE_PLACES = {
    "at the boresight": (0.0, 0.0),
    "upper right": (0.5, 0.5),
    "upper left": (-0.5, 0.5),
    "lower left": (-0.5, -0.5),
    "lower right": (0.5, -0.5),
    "on an edge": (1.0, 0.5),
    "on a corner": (-1.0, 1.0),
    "a third of a pixel outside the right edge": (1.0 + 1 / 1800, 0.5),
    "a pixel outside the right edge": (1.0 + 1 / 600, 0.5),
    "just outside the right edge": (1.01, 0.5),
    "just outside the upper edge": (-0.5, 1.01),
    "just outside the left edge": (-1.01, -0.5),
    "just outside the lower edge": (0.5, -1.01),
    "just outside a corner": (1.05, -1.05),
    "half a field outside": (-2.0, 0.6),
}


def aim_beside_pole(pole, x, y):
    """Declination and rotation that put a pole x, y from the boresight.

    x and y are degrees on the focal plane, along the columns and the rows.
    """
    away = np.degrees(np.arctan(np.radians(np.hypot(x, y))))
    rot = np.degrees(np.arctan2(pole * x, pole * y))
    return pole * (90.0 - away), rot


def assert_los_returns_the_field(sky, height, width, y_fov, x_fov, ra, dec, rot, pad_mult, origin):
    """Every star of the catalog that the projection puts on the padded field must come back.

    The field starts half a pixel below 0 here: see the test of the outermost pixels.
    """
    from sstrc7.query import _build_wcs

    catalog, records = sky
    rows, cols, _ = catalog.query_by_los(
        height, width, y_fov, x_fov, ra, dec, rot, pad_mult=pad_mult, origin=origin
    )
    wcs = _build_wcs(y_fov / height, x_fov / width, ra, dec, rot)
    all_cols, all_rows = wcs.wcs_world2pix(
        records["ra"] / MAS_PER_DEG, records["dec"] / MAS_PER_DEG, 0
    )
    if origin == "center":
        all_rows, all_cols = all_rows + height / 2, all_cols + width / 2

    def on_field(rows, cols):
        pad_y, pad_x = height * pad_mult, width * pad_mult
        on = (rows >= -0.5 - pad_y) & (rows <= height + pad_y)
        on &= (cols >= -0.5 - pad_x) & (cols <= width + pad_x)
        rows, cols = rows[on], cols[on]
        return np.stack([rows, cols])[:, np.lexsort([cols, rows])]

    got, want = on_field(rows, cols), on_field(all_rows, all_cols)
    assert want.shape[1] > 100, "a field without stars would prove nothing"
    assert got.shape == want.shape, f"{want.shape[1] - got.shape[1]} of {want.shape[1]} stars lost"
    np.testing.assert_allclose(got, want, atol=1e-6)


@pytest.mark.parametrize("pole", [1, -1], ids=["north", "south"])
@pytest.mark.parametrize("place", POLE_PLACES.values(), ids=POLE_PLACES)
def test_query_by_los_near_a_pole(polar_sky, place, pole):
    """Regression: a pole in or beside the field cost it stars, without an error.

    With the boresight at the centre a pole was noticed in one quarter of the
    field only. Beside the field, the box ended at the edge's own corners and
    middle, although the edge comes closer to the pole somewhere between them.
    """
    x_fov, y_fov = 3.0, 2.0
    dec, rot = aim_beside_pole(pole, place[0] * x_fov / 2, place[1] * y_fov / 2)
    assert_los_returns_the_field(
        polar_sky, 800, 1200, y_fov, x_fov, 45.0, dec, rot, pad_mult=0.0, origin="center"
    )


@pytest.mark.parametrize("pole", [1, -1], ids=["north", "south"])
@pytest.mark.parametrize(
    "origin,x,y",
    [
        ("center", -2.0, 0.4),  # the sensor ends at 1.5, its padding at 3
        ("center", 0.4, -1.5),  # the sensor ends at 1, its padding at 2
        ("corner", -0.8, 1.2),  # the sensor starts at 0, its padding at -1.5
        ("corner", 3.9, 1.2),  # the sensor ends at 3, its padding at 4.5
    ],
)
def test_query_by_los_with_a_pole_in_the_padding(polar_sky, origin, x, y, pole):
    dec, rot = aim_beside_pole(pole, x, y)
    assert_los_returns_the_field(
        polar_sky, 800, 1200, 2.0, 3.0, 200.0, dec, rot, pad_mult=0.5, origin=origin
    )


def test_field_bounds_hold_the_whole_field_and_little_more():
    """The box searched must take in every point of the padded field, on all the sky."""
    from sstrc7.query import _field_bounds

    rng = np.random.default_rng(2)
    for i in range(400):
        height, width = (int(n) for n in rng.integers(100, 2000, 2))
        y_fov, x_fov = rng.uniform(0.2, 10.0, 2)
        pad = float(rng.choice([0.0, 0.5]))
        origin = "corner" if i % 4 == 0 else "center"
        ra, rot = rng.uniform(0.0, 360.0, 2)
        dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0)))
        if i % 2:  # half of them within ten degrees of a pole
            dec = np.sign(dec) * rng.uniform(80.0, 90.0)

        low, high, wcs = _field_bounds(
            height, width, y_fov / height, x_fov / width, ra, dec, rot, pad, origin
        )

        start_x, start_y = (-width / 2, -height / 2) if origin == "center" else (0.0, 0.0)
        x, y = np.meshgrid(
            start_x + np.linspace(-0.5 - pad * width, width * (1 + pad), 41),
            start_y + np.linspace(-0.5 - pad * height, height * (1 + pad), 41),
        )
        point_ra, point_dec = wcs.wcs_pix2world(x.ravel(), y.ravel(), 0)
        to_spare = point_dec.min() - low[1], high[1] - point_dec.max()
        assert min(to_spare) >= 0.0, (ra, dec, rot)
        # The points are a fortieth of the field apart, so they miss its extremes by less.
        assert max(to_spare) < 0.05 * (1 + 2 * pad) * max(y_fov, x_fov), (ra, dec, rot)
        if high[0] - low[0] < 360.0:
            past_low = (point_ra - low[0]) % 360.0
            assert past_low.max() <= (high[0] - low[0]) % 360.0, (ra, dec, rot)


def test_query_by_los_empty_field_returns_empty_arrays(tmp_path):
    directory = write_catalog(tmp_path / "one", make_records([10.0], [80.0]))
    rows, cols, mag = Catalog(directory).query_by_los(64, 64, 1.0, 1.0, 200.0, -40.0)
    assert len(rows) == len(cols) == len(mag) == 0
