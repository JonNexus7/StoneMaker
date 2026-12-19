

def test_granite_natural_wall():
    from stonemaker.engines import granite as G
    from stonemaker.presets import load_preset
    p = load_preset("granite/fine").params
    assert p["wall"] == 0.45
    walled = G.layers(p)
    for mineral, L in walled.items():
        assert L[0][0] == "clear" and L[0][1] == 0 and L[0][2] >= 0.45, mineral
        assert all(abs(a[2] - b[1]) < 1e-9 or b[1] > a[2] for a, b in zip(L, L[1:]))   # still in order, no overlaps
    assert G.layers(dict(p, wall=0)) == p["layers"]
    assert "clear" in G.used_roles(dict(p, layers={"chalky": [], "glassy": [], "quartz": [], "biotite": []}))
