"""Tiered Harbor search with driver-owned state and independent Ray workers.

Start with search.search for the campaign policy and race.race for one
competition. Archive holds the active tarballs, scores and history. Workers
receive only the needed bytes and a small request, run Harbor in a temporary
directory, then return tar.gz bytes and metadata as separate Ray results.
"""
