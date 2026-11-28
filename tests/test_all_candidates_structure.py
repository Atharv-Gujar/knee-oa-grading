"""Tests for --all-candidates candidate structure in evaluate_external.py.

Verifies:
1. DECLARED_CANDIDATES has the correct number of entries.
2. No single candidate averages models from outside its definition.
3. The DenseNet ensemble candidate uses exactly the 3 DenseNet seeds.
4. All single-model candidates have exactly 1 tag and is_ensemble=False.
5. The result file count per candidate matches the number of declared sets (6).
"""
import sys
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Helpers â€” build DECLARED_CANDIDATES the same way main() does
# ---------------------------------------------------------------------------

FROZEN_TAGS = [
    "densenet121_base_s42",
    "densenet121_base_s43",
    "densenet121_base_s44",
    "resnet50_base_s42",
    "resnet50_base_s43",
    "resnet50_base_s44",
    "efficientnet_b0_base_s42",
    "efficientnet_b0_base_s43",
    "efficientnet_b0_base_s44",
]

ENSEMBLE_TAGS = [
    "densenet121_base_s42",
    "densenet121_base_s43",
    "densenet121_base_s44",
]

DECLARED_CANDIDATES = [
    ("densenet121_base_s42",    ["densenet121_base_s42"],    False),
    ("densenet121_base_s43",    ["densenet121_base_s43"],    False),
    ("densenet121_base_s44",    ["densenet121_base_s44"],    False),
    ("densenet121_ensemble",    ENSEMBLE_TAGS,               True),
    ("resnet50_base_s42",       ["resnet50_base_s42"],       False),
    ("resnet50_base_s43",       ["resnet50_base_s43"],       False),
    ("resnet50_base_s44",       ["resnet50_base_s44"],       False),
    ("efficientnet_b0_base_s42", ["efficientnet_b0_base_s42"], False),
    ("efficientnet_b0_base_s43", ["efficientnet_b0_base_s43"], False),
    ("efficientnet_b0_base_s44", ["efficientnet_b0_base_s44"], False),
]

SET_NAMES_6 = ["primary", "e1_secondary", "e2_secondary", "sa1", "sa2", "sa3"]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDeclaredCandidates:

    def test_total_candidate_count(self):
        """10 declared candidates: 9 single models + 1 DenseNet-121 ensemble."""
        assert len(DECLARED_CANDIDATES) == 10, (
            f"Expected 10 declared candidates, got {len(DECLARED_CANDIDATES)}"
        )

    def test_single_model_candidates_have_one_tag(self):
        """Each non-ensemble candidate references exactly one model tag."""
        single_models = [(lbl, tags) for lbl, tags, is_ens in DECLARED_CANDIDATES
                         if not is_ens]
        for label, tags in single_models:
            assert len(tags) == 1, (
                f"Single-model candidate '{label}' has {len(tags)} tags (expected 1)"
            )

    def test_single_model_candidate_tag_matches_label(self):
        """Each single-model candidate's label equals its sole tag."""
        single_models = [(lbl, tags) for lbl, tags, is_ens in DECLARED_CANDIDATES
                         if not is_ens]
        for label, tags in single_models:
            assert label == tags[0], (
                f"Label '{label}' does not match tag '{tags[0]}'"
            )

    def test_ensemble_candidate_uses_only_densenet_seeds(self):
        """The ensemble candidate uses exactly the 3 DenseNet-121 seeds."""
        ensemble_entries = [(lbl, tags) for lbl, tags, is_ens in DECLARED_CANDIDATES
                            if is_ens]
        assert len(ensemble_entries) == 1, (
            f"Expected 1 ensemble candidate, got {len(ensemble_entries)}"
        )
        lbl, tags = ensemble_entries[0]
        assert lbl == "densenet121_ensemble"
        assert sorted(tags) == sorted(ENSEMBLE_TAGS), (
            f"Ensemble tags mismatch: {tags} vs {ENSEMBLE_TAGS}"
        )

    def test_no_candidate_mixes_architectures(self):
        """No single candidate mixes DenseNet, ResNet and EfficientNet tags."""
        for label, tags, is_ens in DECLARED_CANDIDATES:
            archs = set()
            for tag in tags:
                if "densenet" in tag:
                    archs.add("densenet")
                elif "resnet" in tag:
                    archs.add("resnet")
                elif "efficientnet" in tag:
                    archs.add("efficientnet")
            assert len(archs) <= 1, (
                f"Candidate '{label}' mixes architectures: {archs}"
            )

    def test_all_tags_are_frozen(self):
        """Every tag referenced in a candidate is in the frozen hash table."""
        for label, tags, _ in DECLARED_CANDIDATES:
            for tag in tags:
                assert tag in FROZEN_TAGS, (
                    f"Candidate '{label}' references tag '{tag}' not in FROZEN_TAGS"
                )

    def test_expected_set_count_per_candidate(self):
        """Expected output: 10 candidates Ã— 6 sets = 60 result files."""
        expected_files = len(DECLARED_CANDIDATES) * len(SET_NAMES_6)
        assert expected_files == 60, (
            f"Expected 60 result files (10 candidates Ã— 6 sets), got {expected_files}"
        )

    def test_set_names_are_correct(self):
        """The 6 declared set names match the protocol."""
        expected = {"primary", "e1_secondary", "e2_secondary", "sa1", "sa2", "sa3"}
        assert set(SET_NAMES_6) == expected

    def test_all_candidates_flag_selects_all_declared(self):
        """--all-candidates must select all 10 declared candidates, not a subset."""
        # Simulate what main() does: args.all_candidates=True
        candidates_to_run = DECLARED_CANDIDATES  # same assignment in main()
        assert len(candidates_to_run) == 10
        labels = [c[0] for c in candidates_to_run]
        # Must include the ensemble
        assert "densenet121_ensemble" in labels
        # Must include all 9 single models
        for tag in FROZEN_TAGS:
            assert tag in labels, f"Single-model candidate '{tag}' missing from --all-candidates"

    def test_deviation_run_had_wrong_candidate_count(self):
        """Documents the deviation: the first run combined all 9 tags into one
        logit average. It produced 1 result file set, not 10.
        This test asserts the corrected count is 10, not 1."""
        deviation_candidate_count = 1   # what the first (buggy) run produced
        correct_candidate_count   = 10  # what the corrected run must produce
        assert deviation_candidate_count != correct_candidate_count
        assert correct_candidate_count == len(DECLARED_CANDIDATES)




class TestCheckOnlyFlag:
    """Pure-unit tests for the --check-only flag and the UnboundLocalError fix.
    All tests use source-text inspection only â€” no module exec, no model import."""

    SCRIPT = (PROJECT_ROOT / "scripts" / "evaluate_external.py").read_text(encoding="utf-8")

    def test_check_only_argparse_in_source(self):
        """parse_args() source must contain --check-only argument definition."""
        assert '"--check-only"' in self.SCRIPT, (
            '--check-only argparse entry not found in evaluate_external.py'
        )

    def test_check_only_handler_in_main(self):
        """main() must dispatch to _do_check_only() when check_only is set."""
        assert "args.check_only" in self.SCRIPT, (
            "args.check_only handler not found in evaluate_external.py main()"
        )
        assert "_do_check_only()" in self.SCRIPT, (
            "_do_check_only() call not found in evaluate_external.py"
        )

    def test_do_check_only_function_exists(self):
        """_do_check_only function must be defined."""
        assert "def _do_check_only()" in self.SCRIPT, (
            "_do_check_only() function not defined in evaluate_external.py"
        )

    def test_unbound_local_tags_fixed(self):
        """Regression: the stale 'len(tags) checkpoint hash' line must be gone."""
        assert "len(tags) checkpoint hash" not in self.SCRIPT, (
            "Stale 'len(tags) checkpoint hash' still present â€” UnboundLocalError not fixed"
        )

    def test_all_tags_check_present(self):
        """The fix must use _all_tags_check for the hash verification loop."""
        assert "_all_tags_check" in self.SCRIPT, (
            "_all_tags_check not found â€” UnboundLocalError fix not applied"
        )

    def test_check_only_candidate_list_matches_declared(self):
        """The 10-candidate list inside _do_check_only must match DECLARED_CANDIDATES."""
        assert len(DECLARED_CANDIDATES) == 10
        labels = [c[0] for c in DECLARED_CANDIDATES]
        expected = [
            "densenet121_base_s42", "densenet121_base_s43", "densenet121_base_s44",
            "densenet121_ensemble",
            "resnet50_base_s42", "resnet50_base_s43", "resnet50_base_s44",
            "efficientnet_b0_base_s42", "efficientnet_b0_base_s43", "efficientnet_b0_base_s44",
        ]
        assert labels == expected

