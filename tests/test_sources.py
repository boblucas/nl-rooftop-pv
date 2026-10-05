"""Parsers of public inputs on small inline fixtures (BAG XML, Liander CSV, camera GeoPackage, roof units)."""
import io
import sqlite3

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

PND = b"""<?xml version="1.0" encoding="UTF-8"?>
<sl:bagStand xmlns:sl="http://www.kadaster.nl/schemas/standlevering-generiek/1.0"
  xmlns:Objecten="www.kadaster.nl/schemas/lvbag/imbag/objecten/v20200601"
  xmlns:Historie="www.kadaster.nl/schemas/lvbag/imbag/historie/v20200601"
  xmlns:Objecten-ref="www.kadaster.nl/schemas/lvbag/imbag/objecten-ref/v20200601" xmlns:gml="http://www.opengis.net/gml/3.2">
<sl:stand><Objecten:Pand><Objecten:identificatie domein="NL.IMBAG.Pand">1883100000010452</Objecten:identificatie>
<Objecten:geometrie><gml:Polygon srsDimension="3"><gml:exterior><gml:LinearRing><gml:posList count="5">
0 0 0 10 0 0 10 8 0 0 8 0 0 0 0</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></Objecten:geometrie>
<Objecten:oorspronkelijkBouwjaar>1978</Objecten:oorspronkelijkBouwjaar><Objecten:status>Pand in gebruik</Objecten:status>
<Objecten:voorkomen><Historie:Voorkomen><Historie:beginGeldigheid>2018-03-26</Historie:beginGeldigheid></Historie:Voorkomen></Objecten:voorkomen>
</Objecten:Pand></sl:stand>
<sl:stand><Objecten:Verblijfsobject><Objecten:heeftAlsHoofdadres><Objecten-ref:NummeraanduidingRef domein="NL.IMBAG.Nummeraanduiding">0000200000057534</Objecten-ref:NummeraanduidingRef></Objecten:heeftAlsHoofdadres>
<Objecten:voorkomen><Historie:Voorkomen><Historie:beginGeldigheid>2018-04-04</Historie:beginGeldigheid></Historie:Voorkomen></Objecten:voorkomen>
<Objecten:identificatie domein="NL.IMBAG.Verblijfsobject">0000010000057469</Objecten:identificatie>
<Objecten:geometrie><Objecten:punt><gml:Point srsDimension="3"><gml:pos>188391.884 334586.439 0.0</gml:pos></gml:Point></Objecten:punt></Objecten:geometrie>
<Objecten:gebruiksdoel>woonfunctie</Objecten:gebruiksdoel><Objecten:status>Verblijfsobject in gebruik</Objecten:status>
<Objecten:maaktDeelUitVan><Objecten-ref:PandRef domein="NL.IMBAG.Pand">1883100000010452</Objecten-ref:PandRef></Objecten:maaktDeelUitVan>
</Objecten:Verblijfsobject></sl:stand>
<sl:stand><Objecten:Nummeraanduiding><Objecten:identificatie domein="NL.IMBAG.Nummeraanduiding">0000200000057534</Objecten:identificatie>
<Objecten:huisnummer>32</Objecten:huisnummer><Objecten:postcode>6131BE</Objecten:postcode><Objecten:status>Naamgeving uitgegeven</Objecten:status>
<Objecten:voorkomen><Historie:Voorkomen><Historie:beginGeldigheid>2018-03-26</Historie:beginGeldigheid></Historie:Voorkomen></Objecten:voorkomen>
</Objecten:Nummeraanduiding></sl:stand>
</sl:bagStand>"""


def test_bag_xml_records():
    from nlpv.sources.bag import parse_stream
    p = parse_stream(io.BytesIO(PND), "PND")
    assert len(p) == 1 and p[0]["pand_id"] == "1883100000010452" and p[0]["build_year"] == 1978
    assert p[0]["footprint_m2"] == pytest.approx(80.0) and p[0]["eind_geldigheid"] == ""
    v = parse_stream(io.BytesIO(PND), "VBO")
    assert v[0]["pand_ids"] == "1883100000010452" and v[0]["gebruiksdoelen"] == "woonfunctie"
    assert v[0]["num_id"] == "0000200000057534" and v[0]["x"] == pytest.approx(188391.884)
    n = parse_stream(io.BytesIO(PND), "NUM")
    assert n[0]["postcode"] == "6131BE"


def test_liander_ranges(tmp_path):
    from nlpv.validate.pc6 import expand_range, liander_pc6
    assert expand_range("1011AA", "1011AC") == ["1011AA", "1011AB", "1011AC"]
    assert expand_range("1011ZZ", "1012AA") == ["1011ZZ", "1012AA"]
    assert expand_range("1011AA", "1020AA") == ["1011AA"]           # > 3 PC4: not smeared
    cons = tmp_path / "c.csv"; feed = tmp_path / "f.csv"
    cons.write_text('"AANSLUITINGEN_AANTAL\tPOSTCODE\tPOSTCODE_EIND\tPOSTCODE_AANTAL\tPRODUCTSOORT\tTYPE_AANSLUITING_MEEST_VOORKOMEND\tTOT_E\tSJA GEMIDDELD"\n'
                    '"30\t1011AA\t1011AB\t2\tELK\t3x25\t214934\t7411.5"\n"11\t1011AA\t1011AB\t2\tGAS\tG4\t67867\t6169.7"\n')
    feed.write_text('"AANSLUITINGEN_AANTAL\tPOSTCODE\tPOSTCODE_EIND\tPOSTCODE_AANTAL\tPRODUCTSOORT\tTYPE_AANSLUITING_MEEST_VOORKOMEND\tTOT_E_INV\tSJI GEMIDDELD"\n'
                    '"30\t1011AA\t1011AB\t2\tELK\t3x25\t6000\t200.0"\n')
    d = liander_pc6(cons, feed, {"1011AA", "1011AB"}).set_index("postcode6")
    assert d.loc["1011AA", "n_connections"] == 15 and d.loc["1011AB", "annual_kwh_feedin"] == 3000


def test_camera_gpkg_reader(tmp_path):
    from nlpv.sources.download import read_bmo_gpkg
    p = tmp_path / "2026_beeldmiddenoverzicht_3_7_hrl.gpkg"
    c = sqlite3.connect(p)
    c.execute("create table gpkg_contents (table_name text, data_type text)")
    c.execute("insert into gpkg_contents values ('bmo', 'features')")
    c.execute("create table bmo (fid integer, geom blob, BESTANDSNAAM text, ROLL text, PITCH text, YAW text, X text, Y text, Z text)")
    c.execute("insert into bmo values (1, NULL, 'f1', '0.1', '-0.2', '179.3', '103875.98', '444404.58', '1956.29')")
    c.commit(); c.close()
    d = read_bmo_gpkg(p)
    assert d.block[0] == "3_7" and d.Z[0] == pytest.approx(1956.29) and d.X.dtype == float


def test_roof_units():
    from nlpv.roof_units import units_from_geometries
    g = [box(0, 0, 10, 10), box(10.1, 0, 20, 10), box(30, 0, 40, 10), box(20.1, 0, 25, 5)]
    u = units_from_geometries(["p3", "p1", "p2", "p0"], g, [100.0, 99.0, 100.0, 24.5], dist=0.2).set_index("pand_id")
    assert u.loc["p3", "unit_id"] == u.loc["p1", "unit_id"] == u.loc["p0", "unit_id"] == "p0"   # chained within 0.2 m
    assert u.loc["p2", "unit_n_pand"] == 1 and u.loc["p1", "unit_n_pand"] == 3
    assert u.loc["p3", "unit_footprint_m2"] == pytest.approx(223.5)
