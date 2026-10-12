"""Ground-mounted and other non-BAG PV ("ground PV").

Rooftop PV is counted per BAG building (the rooftop pipeline). Everything else — solar parks, field
and garden arrays, PV on carports and sheds that are not in the BAG register, floating PV — is found by
running one segmenter over every 8 cm window of the country and keeping the PV outside the building
union (BAG footprints plus each building's roof planes displaced for its three candidate cameras,
dilated 0.5 m). PV inside that union is rooftop PV and is already counted.

union.py     building union and the NL land mask
national.py  national pass over all 1 km tiles on NL land -> per-tile installations + probability maps
evaluate.py  installation-level presence / area metrics and the held-out ground test set
"""
