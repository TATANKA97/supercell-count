"""Experimental room-temperature lattice constants of the bulk crystals (angstrom, degrees).

Each entry is (a, b, gamma). Values from primary diffraction sources, checked on 30 November 2026,
except MoS2 and MoSe2, taken as tabulated in the review of Wilson and Yoffe (1969). For graphite three
primary measurements disagree beyond their stated errors (see the article, Section "Real materials").
Monolayers and DFT values can differ by a few thousandths of an angstrom: use the --uncertainty option
of the command-line tool.
"""

MATERIALS = {
    # graphite, 2.4617(2), Howe, Rawn, Jones, Ow, Powder Diffraction 18, 150 (2003).
    # Other measurements: 2.4589(5) (Baskin and Meyer 1955), 2.464(2) (Trucano and Chen 1975).
    'graphene': (2.4617, 2.4617, 120.0),
    # h-BN, 2.5047(2) at 297.5 K, Paszkowicz et al., Appl. Phys. A 75, 431 (2002).
    'hBN': (2.5047, 2.5047, 120.0),
    # 2H-MoS2, 3.1604 (as tabulated by Wilson and Yoffe 1969); single-crystal refinement: 3.161 (Schonfeld et al. 1983).
    'MoS2': (3.1604, 3.1604, 120.0),
    # 2H-MoSe2, 3.288 (as tabulated by Wilson and Yoffe 1969).
    'MoSe2': (3.288, 3.288, 120.0),
    # 2H-WS2, 3.1532(4) (Schutte, de Boer, Jellinek, J. Solid State Chem. 70, 207, 1987).
    'WS2': (3.1532, 3.1532, 120.0),
    # 2H-WSe2, 3.282(1) (Schutte et al. 1987).
    'WSe2': (3.282, 3.282, 120.0),
    # black phosphorus, in-plane axes a and c (Brown and Rundqvist, Acta Cryst. 19, 684, 1965).
    'phosphorene': (3.3136, 4.3763, 90.0),
}
