"""Quick code review: confirm all 6 result sets are written in evaluate_external.py."""
import re
from collections import Counter

src = open("scripts/evaluate_external.py").read()

# Count set-name string literals
sets_found = re.findall(r'"(primary|e1_secondary|e2_secondary|sa1|sa2|sa3)"', src)
print("Set name occurrences:", Counter(sets_found))

# Find _infer_set calls
calls = re.findall(r'_infer_set\([^)]{0,200}\)', src)
print(f"\n_infer_set calls ({len(calls)} total):")
for c in calls:
    print(" ", c[:150])

# Find result file writes - lines with json.dump or results_path
lines = src.splitlines()
print("\nLines writing JSON results:")
for i, line in enumerate(lines):
    if ("json.dump" in line or "results_path" in line or "write_results" in line) and "def " not in line:
        print(f"  L{i+1}: {line.strip()[:120]}")

# Check confirm-external flag usage
print("\nLines referencing confirm_external:")
for i, line in enumerate(lines):
    if "confirm_external" in line or "confirm-external" in line:
        print(f"  L{i+1}: {line.strip()[:120]}")
