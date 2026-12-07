"""Mark a catalog row done (or deferred) after an example is written.

Usage: python util/finish_example.py NAME done|deferred "note"
"""
import csv
import sys

name, status, note = sys.argv[1:4]
p = "examples/catalog.csv"
rows = list(csv.DictReader(open(p, newline="")))
cols = list(rows[0])
hit = [r for r in rows if r["name"] == name]
assert hit, f"{name} not in catalog"
hit[0].update(status=status, notes=note)
w = csv.DictWriter(open(p, "w", newline=""), cols)
w.writeheader()
w.writerows(rows)
