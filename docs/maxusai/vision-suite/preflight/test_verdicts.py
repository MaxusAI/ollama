#!/usr/bin/env python3
"""Offline tests for the harness's own verdict logic. No GPU, no server.

The per-arch ladder verdict is the thing most worth pinning: a flat ladder means
an UNPATCHED payload for nemotron_h_omni but is the CORRECT result for gemma4
under 004. A shared heuristic gets this backwards, and has, twice. These tests
fail if the diagnosis is ever wired to the shape alone instead of the arch.

    python3 test_verdicts.py
"""
import contextlib
import datetime
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import pathlib
import re
import unittest
from unittest import mock

sys.path.insert(0, ".")

import checks  # noqa: E402
import measure_ladder  # noqa: E402
import probes  # noqa: E402
import release_matrix  # noqa: E402
from checks import FAIL, PASS, SKIP  # noqa: E402

SIZES = ["256x144", "512x288", "1024x576", "2048x1152", "3072x1728"]


class StubClient:
    """Returns canned token counts; records nothing else."""

    def __init__(self, values, think=None):
        self.values = list(values)
        self.think = think or {}
        self.host = "http://stub"
        self.queue_waits = []

    def visual_tokens(self, model, size, baseline, **kw):
        if "image_max_tokens" in kw and kw["image_max_tokens"] is not None:
            return self.values.pop(0), {"_queue_wait_s": 0.0}
        return self.values.pop(0), {"_queue_wait_s": 0.0}

    def generate(self, model, prompt, **kw):
        return dict(self.think, _queue_wait_s=0.0)

    def ps(self):
        return []


DYNAMIC = {"model": "m", "scaling": "dynamic", "ladder_tolerance": 2,
           "ladder": [266, 266, 578, 2306, 3270], "budget_max_tokens": 3328}
FLAT = {"model": "m", "scaling": "flat", "ladder_tolerance": 2,
        "ladder": [1102] * 5, "budget_max_tokens": 1120}


class TestLadderVerdict(unittest.TestCase):

    def test_dynamic_arch_matching_ladder_passes(self):
        r = checks.check_ladder(StubClient(DYNAMIC["ladder"]), DYNAMIC,
                                "nemotron_h_omni", SIZES, 0)
        self.assertEqual(r["status"], PASS)

    def test_flat_arch_matching_flat_ladder_passes(self):
        """The regression that matters: flat is CORRECT for gemma4 under 004."""
        r = checks.check_ladder(StubClient(FLAT["ladder"]), FLAT, "gemma4", SIZES, 0)
        self.assertEqual(r["status"], PASS)
        self.assertEqual(r["shape"], "flat")

    def test_flat_result_on_dynamic_arch_diagnoses_unpatched_payload(self):
        r = checks.check_ladder(StubClient([258] * 5), DYNAMIC,
                                "nemotron_h_omni", SIZES, 0)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("FLAT", r["diagnosis"])
        self.assertIn("unpatched", r["diagnosis"].lower())

    def test_scaling_result_on_flat_arch_does_not_say_unpatched(self):
        """The inverse must NOT reuse the unpatched-payload wording."""
        r = checks.check_ladder(StubClient([132, 363, 922, 1091, 1082]), FLAT,
                                "gemma4", SIZES, 0)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("VARIES", r["diagnosis"])
        self.assertNotIn("unpatched", r["diagnosis"].lower())

    def test_shifted_but_same_shape_is_not_diagnosed_as_unpatched(self):
        """A uniform offset is a behaviour change, not a missing patch."""
        r = checks.check_ladder(StubClient([v + 40 for v in DYNAMIC["ladder"]]),
                                DYNAMIC, "nemotron_h_omni", SIZES, 0)
        self.assertEqual(r["status"], FAIL)
        self.assertNotIn("unpatched", r["diagnosis"].lower())


class TestPinnedBudget(unittest.TestCase):

    EXPECT = dict(DYNAMIC, pinned={
        "size": "2048x1152", "pin_tokens": 3328, "expect_tokens": 3270,
        "tolerance": 4, "enforce_ceiling_invariant": True,
        "control_expect_tokens": 2306, "control_tolerance": 4})

    def test_post_005_values_pass(self):
        r = checks.check_pinned_image_token_budget(StubClient([3270, 2306]), self.EXPECT,
                                       "nemotron_h_omni", 0)
        self.assertEqual(r["status"], PASS)

    def test_pre_005_overshoot_fails_the_ceiling_invariant(self):
        """3390 delivered against a 3328 ceiling — the 005 defect class."""
        r = checks.check_pinned_image_token_budget(StubClient([3390, 2306]), self.EXPECT,
                                       "nemotron_h_omni", 0)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("OVERSHOOT", r["diagnosis"])
        invariant = [a for a in r["arms"] if a["arm"] == "ceiling_invariant"][0]
        self.assertFalse(invariant["ok"])

    def test_unmeasured_overshoot_still_caught_by_the_invariant(self):
        """A value nobody has recorded must still fail if it breaks the ceiling."""
        r = checks.check_pinned_image_token_budget(StubClient([4001, 2306]), self.EXPECT,
                                       "nemotron_h_omni", 0)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("OVERSHOOT", r["diagnosis"])

    def test_control_drift_is_reported_separately(self):
        r = checks.check_pinned_image_token_budget(StubClient([3270, 2500]), self.EXPECT,
                                       "nemotron_h_omni", 0)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("control", r["diagnosis"])

    def test_missing_pinned_block_skips_rather_than_passing_silently(self):
        r = checks.check_pinned_image_token_budget(StubClient([]), DYNAMIC, "gemma4", 0)
        self.assertEqual(r["status"], SKIP)


class TestThinkFormat(unittest.TestCase):

    EXPECT = dict(DYNAMIC, think_format={
        "num_predict": 4000, "require_nonempty_response": True,
        "require_valid_json": True, "require_nonempty_thinking": True})

    def test_valid_json_after_thinking_passes(self):
        c = StubClient([], think={"response": '{"facts": ["a"]}',
                                  "thinking": "hmm", "eval_count": 1248})
        r = checks.check_think_format(c, self.EXPECT, "nemotron_h_omni", 600)
        self.assertEqual(r["status"], PASS)

    def test_num_predict_trap_is_named_as_such(self):
        """eval_count == num_predict with thinking present is the trap, not a
        vision failure — the distinction that cost real time."""
        c = StubClient([], think={"response": "", "thinking": "x" * 3306,
                                  "eval_count": 4000})
        r = checks.check_think_format(c, self.EXPECT, "nemotron_h_omni", 600)
        self.assertEqual(r["status"], FAIL)
        # The diagnosis was rewritten when think-mode sampling was re-measured
        # (runaway-reasoning-under-think.md). Assert the SEMANTICS that matter —
        # that it names the cap and denies a vision failure — not a fixed phrase.
        self.assertIn("eval_count", r["diagnosis"])
        self.assertIn("num_predict", r["diagnosis"])
        self.assertIn("NOT a vision failure", r["diagnosis"])

    def test_stock_signature_is_distinguished_from_the_trap(self):
        """Empty response well under budget is the stock think+format bug."""
        c = StubClient([], think={"response": "", "thinking": "short",
                                  "eval_count": 562})
        r = checks.check_think_format(c, self.EXPECT, "nemotron_h_omni", 600)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("stock", r["diagnosis"])
        self.assertNotIn("num_predict trap", r["diagnosis"])

    def test_num_predict_below_floor_refuses_to_run(self):
        low = dict(DYNAMIC, think_format={"num_predict": 120})
        r = checks.check_think_format(StubClient([]), low, "nemotron_h_omni", 600)
        self.assertEqual(r["status"], checks.ERROR)
        self.assertIn("floor", r["summary"])


# The quality arm delegates capped-arm detection to the vision suite's
# summarize_engine_compare, which is NOT on every lineage: release/0.32.1-dynres
# carries preflight/ without the suite, and CI asserts these tests still pass
# there. checks.check_quality already skips gracefully in that case, but these
# tests stub the vision_suite.py existence check to True precisely so they can
# exercise the scoring path -- so they, and only they, need the sibling module.
# Skip rather than fail: the harness is fine standalone, the test simply has
# nothing to assert about a scorer that cannot run.
#
# The module sits in SUITE_DIR, one level above this file. check_quality puts
# SUITE_DIR on sys.path before importing it (quality_eligible); this file must
# too. CI runs it from preflight/, where "." does not reach SUITE_DIR, so on
# the full tree this class skipped as if the suite were absent. Appended, not
# prepended, so no suite module can shadow a preflight one.
if checks.SUITE_DIR not in sys.path:
    sys.path.append(checks.SUITE_DIR)
try:
    import summarize_engine_compare as _sec  # noqa: F401
    _HAVE_SUITE = True
except ImportError:
    _HAVE_SUITE = False


@unittest.skipUnless(_HAVE_SUITE,
                     "summarize_engine_compare is not on this tree; the quality "
                     "arm cannot be scored here and check_quality skips it")
class TestQualityThresholds(unittest.TestCase):
    """check_quality turns vision_suite.py's scores into a verdict. The score
    field names below are the real ones vision_suite.py writes — if it ever
    renames them, this fails rather than silently scoring 0."""

    QUALITY = {"status": "measured", "tests": ["scene_single", "document_single"],
               "min_json_valid": 1.0, "min_label_recall": 0.70,
               "min_qty_price_exact": 0.70}
    GOOD = {
        "scene_single": {"json_valid": True, "labels_found": 5, "labels_total": 6,
                         "bbox_hits": 4, "prompt_eval_count": 2305},
        "document_single": {"json_valid": True, "items_found": 5, "items_total": 5,
                            "qty_price_right": 5, "total_right": True},
    }

    def _verdict(self, scores, tag="unittest-quality"):
        path = os.path.join(checks.SUITE_DIR, f"scores_{tag}.json")
        with open(path, "w") as fh:
            json.dump(scores, fh)
        real_exists = os.path.exists

        # Both the suite script and its ground truth must read as present. These
        # tests exercise the SCORING logic; the absence path has its own test.
        # Without the vision_suite.py leg they pass only where the rest of the
        # suite happens to exist, and fail on any tree carrying preflight/ alone
        # — release/0.32.1-dynres is exactly that.
        def present(p):
            return (True if p.endswith(("ground_truth.json", "vision_suite.py"))
                    else real_exists(p))

        try:
            with mock.patch.object(checks.subprocess, "run",
                                   return_value=mock.Mock(stdout="", stderr="")), \
                 mock.patch.object(checks.os.path, "exists", present):
                return checks.check_quality("http://stub", self.QUALITY,
                                            {"model": "m"}, "gemma4", tag)
        finally:
            os.remove(path)

    def test_scores_above_the_floors_pass(self):
        r = self._verdict(self.GOOD)
        self.assertEqual(r["status"], PASS)
        self.assertAlmostEqual(r["actual"]["label_recall"], 5 / 6, places=3)
        self.assertAlmostEqual(r["actual"]["qty_price_exact"], 1.0, places=3)

    def test_label_recall_below_floor_fails(self):
        bad = json.loads(json.dumps(self.GOOD))
        bad["scene_single"]["labels_found"] = 1        # 1/6 = 0.17
        r = self._verdict(bad)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("label_recall", r["summary"])

    def test_invalid_json_fails(self):
        bad = json.loads(json.dumps(self.GOOD))
        bad["scene_single"]["json_valid"] = False
        r = self._verdict(bad)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("json_valid", r["summary"])

    def test_an_errored_test_is_reported_not_ignored(self):
        bad = json.loads(json.dumps(self.GOOD))
        bad["document_single"] = {"error": "timed out"}
        r = self._verdict(bad)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("errored", r["summary"])

    def test_no_thresholds_recorded_skips(self):
        r = checks.check_quality("http://stub", None, {"model": "m"}, "gemma4", "t")
        self.assertEqual(r["status"], SKIP)

    def test_absent_vision_suite_skips_rather_than_erroring(self):
        """release/0.32.1-dynres carries preflight/ without the vision suite. A
        missing scorer is not a build defect and must not read as one."""
        real_exists = os.path.exists
        with mock.patch.object(checks.os.path, "exists",
                               lambda p: False if p.endswith("vision_suite.py")
                               else real_exists(p)):
            r = checks.check_quality("http://stub", self.QUALITY, {"model": "m"},
                                     "gemma4", "t")
        self.assertEqual(r["status"], SKIP)
        self.assertIn("vision_suite.py", r["summary"])


class TestContention(unittest.TestCase):
    """Queue starvation is invisible: a saturated single slot times requests out
    while the server reports perfectly healthy. A run that hits it must say so
    rather than emit a false failure."""

    def test_quiet_endpoint_passes(self):
        c = StubClient([])
        c.queue_waits = [("baseline", 0.0), ("1024x576", 0.4)]
        self.assertEqual(checks.check_exclusivity(c, 10.0)["status"], PASS)

    def test_large_queue_wait_reports_contention_not_failure(self):
        c = StubClient([])
        c.queue_waits = [("baseline", 0.1), ("2048x1152", 412.7)]
        r = checks.check_exclusivity(c, 10.0)
        self.assertEqual(r["status"], checks.CONTENTION)
        self.assertNotEqual(r["status"], FAIL)
        self.assertIn("2048x1152", r["summary"])

    def test_no_probes_recorded_does_not_crash(self):
        self.assertEqual(checks.check_exclusivity(StubClient([]), 10.0)["status"], PASS)


class TestPayloadProofCustomBounds(unittest.TestCase):
    """Which bounds carry '(custom value)' is per-arch, not universal.

    visionServerArgs passes both --image-min-tokens and --image-max-tokens for
    gemma4 and nemotron_h_omni. For the qwen VL family it passed only the min
    until the v0.40.25 fold, and its max was llama.cpp's structural
    set_limit_image_tokens(8, 4096) ceiling; QWEN is a row of those builds. A
    check that demands "(custom value)" on both fails a correct one.
    """

    QWEN = {"image_min_pixels": 1048576, "image_max_pixels": 4194304,
            "patch_stride": 32, "budget_min_tokens": 1024,
            "budget_max_tokens": 4096, "custom_bounds": ["min"]}
    BOTH = {"image_min_pixels": 262144, "image_max_pixels": 3407872,
            "patch_stride": 32, "budget_min_tokens": 256,
            "budget_max_tokens": 3328}

    @staticmethod
    def log(minv, maxv, min_custom=True, max_custom=True):
        c = " (custom value)"
        return (f"load_hparams: image_min_pixels:   {minv}"
                f"{c if min_custom else ''}\n"
                f"load_hparams: image_max_pixels:   {maxv}"
                f"{c if max_custom else ''}\n")

    def proof(self, expect, log):
        with mock.patch.object(checks, "container_logs", return_value=log):
            return checks.check_payload_proof(expect, "arch", "container", 0)

    def test_min_only_custom_passes_when_declared(self):
        r = self.proof(self.QWEN,
                       self.log(1048576, 4194304, max_custom=False))
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_min_only_custom_fails_when_both_are_declared(self):
        """The pre-existing behaviour, unchanged for arches that set both."""
        r = self.proof(self.BOTH, self.log(262144, 3407872, max_custom=False))
        self.assertEqual(r["status"], FAIL)
        self.assertIn("not marked", r["summary"])

    def test_unexpected_custom_marking_fails(self):
        """A bound declared untunable that starts logging custom means the arch
        gate changed. As much a finding as a flag going missing."""
        r = self.proof(self.QWEN, self.log(1048576, 4194304, max_custom=True))
        self.assertEqual(r["status"], FAIL)
        self.assertIn("arch gate changed", r["summary"])

    def test_wrong_value_still_fails_on_an_uncustomised_bound(self):
        """Relaxing the marking must not relax the value."""
        r = self.proof(self.QWEN,
                       self.log(1048576, 9999999, max_custom=False))
        self.assertEqual(r["status"], FAIL)
        self.assertIn("expected 4194304", r["summary"])

    def test_default_is_both_bounds(self):
        """An arch that says nothing keeps the strict behaviour."""
        self.assertNotIn("custom_bounds", self.BOTH)
        r = self.proof(self.BOTH, self.log(262144, 3407872))
        self.assertEqual(r["status"], PASS, r["summary"])


class TestPayloadProofAttribution(unittest.TestCase):
    """A pixel block is graded only against the arch whose load emitted it.

    The 2026-09-02 deploy smoke on a server WITHOUT OLLAMA_MAX_LOADED_MODELS=1
    read qwen3.8's (correct) 1048576/4194304 block as gemma4's and failed a
    healthy deploy with "expected 161280, got 1048576" — the same log carried
    gemma4's own correct blocks four times. Same family as the warm-up
    Reserve() log-scraper trap: unattributed log parsing.

    Attribution keys on what the check itself verifies: the runner-launch
    line's --image-min/max-tokens flags, matched on exactly the bounds the
    arch declares it passes (custom_bounds), plus patch_size*n_merge ==
    patch_stride — the flags alone collide (qwen35 and qwen2.5vl both pass
    only --image-min-tokens 1024; strides 32 vs 28 split them).

    Windows with NO launch line keep the old last-block behaviour — that is
    the fallback the bare-log tests above exercise, and a forced fresh load
    always brings its launch line into the window.
    """

    GEMMA = {"image_min_pixels": 161280, "image_max_pixels": 2580480,
             "patch_stride": 48, "budget_min_tokens": 70,
             "budget_max_tokens": 1120}
    QWEN = {"image_min_pixels": 1048576, "image_max_pixels": 4194304,
            "patch_stride": 32, "budget_min_tokens": 1024,
            "budget_max_tokens": 4096, "custom_bounds": ["min"]}

    @staticmethod
    def segment(min_tok, max_tok, patch, merge, minv, maxv,
                min_custom=True, max_custom=True):
        flags = f"--image-min-tokens {min_tok}"
        if max_tok is not None:
            flags += f" --image-max-tokens {max_tok}"
        c = " (custom value)"
        return (
            f'time=x level=INFO source=llama_server.go:435 '
            f'msg="starting llama-server" cmd="/usr/lib/ollama/llama-server '
            f'--model /root/.ollama/models/blobs/sha256-x --port 1 {flags} '
            f'-b 1024 -ub 1024"\n'
            f"load_hparams: image_size:         224\n"
            f"load_hparams: patch_size:         {patch}\n"
            f"load_hparams: n_merge:            {merge}\n"
            f"load_hparams: image_min_pixels:   {minv}"
            f"{c if min_custom else ''}\n"
            f"load_hparams: image_max_pixels:   {maxv}"
            f"{c if max_custom else ''}\n")

    def gemma_seg(self):
        return self.segment(70, 1120, 16, 3, 161280, 2580480)

    def qwen_seg(self):
        return self.segment(1024, None, 16, 2, 1048576, 4194304,
                            max_custom=False)

    def proof(self, expect, log):
        with mock.patch.object(checks, "container_logs", return_value=log):
            return checks.check_payload_proof(expect, "arch", "container", 0)

    def test_anothers_block_after_ours_does_not_fail_us(self):
        """The deploy-smoke reproduction: gemma4's correct block, then
        qwen3.8's load lands in the same window. Last-block grading fails a
        healthy payload against another model's numbers."""
        r = self.proof(self.GEMMA, self.gemma_seg() + self.qwen_seg())
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_ours_after_anothers_still_grades_ours(self):
        r = self.proof(self.QWEN, self.gemma_seg() + self.qwen_seg())
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_reversed_order_both_ways(self):
        log = self.qwen_seg() + self.gemma_seg()
        r = self.proof(self.QWEN, log)
        self.assertEqual(r["status"], PASS, r["summary"])
        r = self.proof(self.GEMMA, log)
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_only_foreign_loads_is_a_fail_not_a_borrowed_pass(self):
        """Another arch's correct block must never satisfy this arch — and the
        failure must say what WAS seen, or the operator re-reads the log
        blind."""
        r = self.proof(self.GEMMA, self.qwen_seg())
        self.assertEqual(r["status"], FAIL)
        self.assertIn("no load of this arch", r["summary"])
        self.assertIn("1 load(s) of other models", r["diagnosis"])

    def test_flag_collision_is_split_by_stride(self):
        """qwen35 and qwen2.5vl both pass only --image-min-tokens 1024; only
        patch_size*n_merge tells their segments apart. A qwen2.5vl-shaped
        segment (stride 28) must not satisfy qwen35 (stride 32)."""
        imposter = self.segment(1024, None, 14, 2, 802816, 4194304,
                                max_custom=False)
        r = self.proof(self.QWEN, imposter)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("no load of this arch", r["summary"])

    def test_wrong_values_in_our_own_segment_still_fail(self):
        """Attribution narrows WHICH block is graded, never HOW. A segment
        launched with our flags whose payload logs the wrong pixels is
        exactly the defect payload_proof exists to catch."""
        broken = self.segment(70, 1120, 16, 3, 161280, 9999999)
        r = self.proof(self.GEMMA, broken)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("expected 2580480", r["summary"])


class TestContainerLogsWindow(unittest.TestCase):
    """The --since window must be unambiguous, or it is the wrong window.

    Docker assumes the client's LOCAL timezone for a timestamp carrying no
    zone, while container_logs formats UTC. Off UTC the two disagree by the
    offset: east of it the window opens early and admits load_hparams lines
    from previous loads of OTHER models, which is how a caller that should
    have reported "no data" instead gets a plausible wrong answer.

    These assert the emitted string, not docker's behaviour, because the seam
    we control is the timestamp.
    """

    def since_arg(self, epoch):
        """The timestamp container_logs actually emits, via the log_cmd seam."""
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(probes.subprocess, "run", fake_run):
            probes.container_logs("c", epoch, log_cmd="SINCE={since}")
        return seen["cmd"].split("=", 1)[1]

    def test_a_log_with_undecodable_bytes_is_still_readable(self):
        """Found on the Mac host, not in a mock: serve.err.log carries raw
        llama-server output, and byte 0xc4 at offset 20,335,768 made text=True
        raise UnicodeDecodeError. Every windowed reader had been lucky — docker
        --since and the per-arch fresh logs kept them clear of it — but a
        reader of the WHOLE file hits it, and an ERROR there is a check that
        reports nothing about a server that is perfectly healthy.

        Losing a few bytes to U+FFFD costs nothing here: every consumer is a
        regex over ASCII log lines.
        """
        with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as fh:
            fh.write(b'msg="Listening on [::]:11435 (version v)"\n'
                     b'cmn common_param: \xc4\xff raw runner bytes\n'
                     b'level=WARN msg="retrying llama-server GPU discovery '
                     b'with Metal tensor API disabled"\n')
            path = fh.name
        try:
            text = probes.container_logs("c", 0, log_cmd=f"cat {path}")
            self.assertIn("Listening on", text)
            self.assertIn("Metal tensor API disabled", text)
            self.assertIn("\ufffd", text)
        finally:
            os.unlink(path)

    def test_since_carries_an_explicit_zone(self):
        self.assertTrue(self.since_arg(1_755_000_000).endswith("Z"),
                        "a zoneless timestamp is read as docker's local time")

    def test_since_is_utc_not_local(self):
        """Belt and braces: the Z must be truthful, not decoration."""
        epoch = 1_755_000_000
        self.assertEqual(self.since_arg(epoch),
                         time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch)))

    def test_default_docker_argv_carries_the_same_stamp(self):
        """The log_cmd path and the plain `docker logs` path must not drift."""
        seen = {}

        def fake_run(argv, **kw):
            seen["argv"] = argv
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        with mock.patch.object(probes.subprocess, "run", fake_run):
            probes.container_logs("c", 1_755_000_000)
        self.assertIn("--since", seen["argv"])
        self.assertTrue(seen["argv"][seen["argv"].index("--since") + 1].endswith("Z"))


class TestMeasureLadderBudgetFields(unittest.TestCase):
    """What measure_ladder emits for patch_stride and the budget fields.

    Two failure directions, and they pull opposite ways. Emitting a value the
    tool cannot stand behind puts a wrong row into expectations.toml, which is
    the worse one; but dropping a value the operator supplied sends them back to
    retype it, and hand-transcription into this file is what ADR 0012 rule 8 is
    about. So the rule these pin is: keep the stride when nothing contradicts
    it, drop it when something does.
    """

    QWEN35 = (1048576, 4194304, ["min"])   # stride 32, both divide exactly
    GEMMA4_PIXELS = (161280, 2580480, [])  # another model's line in the window

    def fields(self, stride, budgets):
        lines, notes = measure_ladder.budget_fields(stride, budgets)
        return "\n".join(lines), "\n".join(notes)

    def test_measured_budgets_are_converted(self):
        out, notes = self.fields(32, self.QWEN35)
        self.assertIn("patch_stride = 32", out)
        self.assertIn("budget_min_tokens = 1024", out)
        self.assertIn("budget_max_tokens = 4096", out)
        self.assertIn("image_min_pixels = 1048576", out)
        self.assertIn("custom_bounds = [\"min\"]", out)
        self.assertEqual(notes, "")

    def test_stride_survives_an_empty_budget_read(self):
        """THE BUG. --stride 32 and no readable log used to emit stride 0."""
        out, notes = self.fields(32, None)
        self.assertIn("patch_stride = 32", out)
        self.assertNotIn("patch_stride = 0", out)
        self.assertIn("budget_min_tokens = 0   # TODO", out)
        self.assertIn("cross-checked", notes)

    def test_a_contradicted_stride_is_not_emitted_as_fact(self):
        """A remainder cannot say which half is wrong, so neither is asserted."""
        out, notes = self.fields(32, self.GEMMA4_PIXELS)
        self.assertIn("patch_stride = 0", out)
        self.assertIn("--stride said 32", out, "the contested value is lost")
        self.assertIn("budget_min_tokens = 0   # TODO", out)
        self.assertNotIn("157", out)      # what the unguarded division produced
        self.assertIn("REFUSING", notes)

    def test_no_stride_is_never_inferred(self):
        """Both 16 and 32 divide qwen35's counts; a guess would be invisible."""
        out, notes = self.fields(None, self.QWEN35)
        self.assertIn("patch_stride = 0", out)
        self.assertNotIn("budget_min_tokens = 4096", out)
        self.assertNotIn("budget_min_tokens = 1024", out)
        self.assertIn("will not guess", notes)

    def test_every_path_emits_the_same_five_keys(self):
        """A row missing a key reads as "not applicable" rather than TODO."""
        keys = ["patch_stride", "budget_min_tokens", "budget_max_tokens",
                "image_min_pixels", "image_max_pixels"]
        for stride, budgets in [(32, self.QWEN35), (32, None), (None, None),
                                (32, self.GEMMA4_PIXELS), (None, self.QWEN35)]:
            out, _ = self.fields(stride, budgets)
            emitted = [l.split(" =")[0] for l in out.split("\n")]
            self.assertEqual(emitted[:5], keys, f"stride={stride} budgets={budgets}")

    def test_both_custom_bounds_are_left_implicit(self):
        """custom_bounds is the exception list; ["min","max"] is the default."""
        out, _ = self.fields(32, (1048576, 4194304, ["max", "min"]))
        self.assertNotIn("custom_bounds", out)


class TestLineageProfilesTrackOneVersionFamily(unittest.TestCase):
    """The two lineage profiles describe ONE host and must not drift apart.

    cuda-dynres-903 and mlx-cuda are both keyed on the containerised `-dynres`
    stamp of the same CUDA machine; which one applies is chosen by --platform,
    not by the version. Every other profile is pinned to an exact baseline on
    purpose (mlx-metal: "tightened at first baseline") and a new version there
    wants a new profile with re-measured expectations, per ADR 0011.

    This exists because widening one and not the other has already happened
    twice. #175 fixed mlx-cuda's pattern at creation -- it required "-maxusai-",
    the NATIVE macOS stamp, and so could not match the container it describes.
    #218 then widened cuda-dynres-903 to 0.33.x for the v0.33.0 sync and left
    mlx-cuda at 0.32.

    The failure is silent in the worst way: --platform mlx-cuda does not fail
    red, it fails to RESOLVE A PROFILE, so the gate becomes unreachable rather
    than failing. A version pattern is the one field that breaks by standing
    still.
    """

    LINEAGE = ("cuda-dynres-903", "mlx-cuda")

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_lineage_profiles_share_a_version_pattern(self):
        pats = {p: self.exp["profiles"][p]["version_pattern"] for p in self.LINEAGE}
        self.assertEqual(len(set(pats.values())), 1,
                         f"lineage profiles drifted: {pats}")

    def test_pinned_profiles_are_not_swept_along(self):
        """Widening must not be applied to a profile pinned at a baseline."""
        for pid in ("mlx-metal", "metal-0-32-14", "cpu", "rocm-0-32-1-dynres"):
            pat = self.exp["profiles"][pid]["version_pattern"]
            # Any character class after "0\.3" means the pattern was swept wide. Testing for the
        # literal "[23]" stopped guarding the moment the lineage class became "[234]".
        self.assertNotIn(r"0\.3[", pat,
                             f"{pid} is baseline-pinned; a new version needs a "
                             f"new profile with re-measured expectations (ADR 0011)")

    # ADR 0032 amendment (2026-09-04): a point tag `v<release>-dynres.N` names a
    # deployed commit between folds. `scripts/env.sh` stamps builds from
    # `git describe --tags --first-parent`, so once v0.33.2-dynres.1 existed at
    # the deployed commit, every later build on main described as
    # `0.33.2-dynres.1-<n>-g<sha>` -- a string the lineage patterns rejected,
    # which would have failed the version gate (exit 2) for the same payload.
    POINT_TAG_STAMPS = (
        "0.33.2-dynres.1-0-g2b95b4a",   # the deployed build, re-stamped from the point tag
        "0.33.2-dynres.1-27-gb54d4d0",  # main after the point tag
        "0.33.2-dynres-5-g2b95b4a",     # the same deployed build, pre-point-tag stamp
        "0.33.0-dynres-0-g5171887",     # a fold tag stamp
        "0.33.2-dynres-0f3a71be1",      # bare-sha form
        "0.34.0-dynres-0-gcf2ad41",     # the v0.34.0 fold tag; both lineage profiles widened with it
        "0.35.0-dynres-15-ga657392",    # main, deployed on the H100; both widened with it (payload unmoved)
    )
    FOREIGN_STAMPS = (
        "0.35.1-dynres-0-gabcdef0",     # next payload: its rc0 moves llama.cpp to b11232, so its own fold + widening
        "0.36.0-dynres-0-gabcdef0",     # next family
        "0.35.0-rc0-dynres-0-gabcdef0", # a release candidate of the fold, never widened to
        "0.33.2-maxusai-2b95b4a5",      # the retired native Metal stamp (ADR 0032, 2026-09-19)
        "0.33.2-dynres.1",              # a tag name is not a build stamp
        "0.33.2-dynres.x-0-g2b95b4a",   # point tags are numeric
    )

    def test_lineage_patterns_admit_point_tags_and_reject_foreign_families(self):
        for pid in self.LINEAGE:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.POINT_TAG_STAMPS:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.FOREIGN_STAMPS:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_point_tags_do_not_leak_into_pinned_profiles(self):
        """A `.N` stamp is the same payload as its fold on the LINEAGE profiles
        only; a baseline-pinned profile keeps refusing to guess."""
        for pid in ("mlx-metal-0-33-2", "metal-0-32-14", "cpu", "rocm-0-32-1-dynres"):
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            self.assertNotRegex("0.33.2-dynres.1-0-g2b95b4a", pat, pid)


class TestExpectationsFile(unittest.TestCase):
    """The data file is the contract; keep it internally consistent."""

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_every_profile_arch_has_an_expectation_block(self):
        for pid, prof in self.exp["profiles"].items():
            for arch in prof["arches"]:
                self.assertIn(arch, self.exp["expect"].get(pid, {}),
                              f"profile {pid} lists arch {arch} with no "
                              f"[expect.{pid}.{arch}] block")

    # mlx-cuda is declared but has never been measured (its qwen rows are
    # status="unmeasured" and it exits 4), so it has no pin to assert. Naming it
    # here keeps the hole VISIBLE: the previous version of this test filtered on
    # platform == "mlx-metal" and a second test asserted non-MLX profiles must
    # NOT carry a pin, which together left mlx-cuda — the widest version_pattern
    # in the file — silently exempt from both.
    KNOWN_UNPINNED = {"mlx-cuda"}

    # A profile can serve the MLX payload without an "mlx" platform: the CUDA
    # dynres images ship mlx_cuda_v13 beside llama.cpp's payload. cuda-dynres-903
    # therefore needs a pin too, and had none until 2026-09-12 — which is how this
    # fold's MLX bump reached a preflight PASS with mlx_payload_pin skipped.
    ALSO_SERVES_MLX = {"cuda-dynres-903"}

    def test_every_measured_mlx_profile_pins_its_mlx_build(self):
        """A profile serving the MLX payload must record which MLX it was
        measured on, or mlx_payload_pin has nothing to assert and a future MLX
        bump inherits its ladders silently."""
        for pid, prof in self.exp["profiles"].items():
            if not str(prof.get("platform", "")).startswith("mlx") and pid not in self.ALSO_SERVES_MLX:
                continue
            if pid in self.KNOWN_UNPINNED:
                self.assertIsNone(prof.get("mlx_build"),
                                  f"{pid} now has a pin; drop it from "
                                  f"KNOWN_UNPINNED so it is enforced")
                continue
            sha = prof.get("mlx_build")
            self.assertTrue(sha, f"profile {pid} serves the MLX payload but "
                                 f"records no mlx_build; mlx_payload_pin would "
                                 f"skip and the pin would go unasserted")
            self.assertRegex(sha, r"^[0-9a-f]{40}$",
                             f"{pid}: mlx_build should be the full MLX_VERSION "
                             f"commit")
            if "mlx_carry" in prof:
                self.assertRegex(prof["mlx_carry"], r"^[0-9a-f]{8}$",
                                 f"{pid}: mlx_carry is the 8-hex id from the "
                                 f"MLX stamp's -carry.<id> (ADR 0051)")

    def test_pixel_budgets_equal_tokens_times_stride_squared(self):
        for pid, arches in self.exp["expect"].items():
            for arch, e in arches.items():
                if e.get("status") != "measured" or "image_max_pixels" not in e:
                    continue
                s = e["patch_stride"]
                self.assertEqual(e["image_max_pixels"], e["budget_max_tokens"] * s * s,
                                 f"{pid}/{arch}: max pixels != max_tokens * S^2")
                self.assertEqual(e["image_min_pixels"], e["budget_min_tokens"] * s * s,
                                 f"{pid}/{arch}: min pixels != min_tokens * S^2")

    def test_ladder_length_matches_the_declared_geometries(self):
        n = len(self.exp["ladder_sizes"])
        for pid, arches in self.exp["expect"].items():
            for arch, e in arches.items():
                if "ladder" in e:
                    self.assertEqual(len(e["ladder"]), n,
                                     f"{pid}/{arch}: ladder has {len(e['ladder'])} "
                                     f"entries for {n} geometries")

    def test_declared_scaling_matches_the_recorded_ladder(self):
        """Catches a row edited without its scaling field, which is exactly how
        the verdict logic would silently invert."""
        for pid, arches in self.exp["expect"].items():
            for arch, e in arches.items():
                if "ladder" not in e:
                    continue
                flat = len(set(e["ladder"])) == 1
                self.assertEqual(flat, e["scaling"] == "flat",
                                 f"{pid}/{arch}: scaling={e['scaling']} but the "
                                 f"recorded ladder is {'flat' if flat else 'varying'}")

    def test_think_format_num_predict_respects_the_global_floor(self):
        floor = self.exp["min_num_predict"]
        for pid, arches in self.exp["expect"].items():
            for arch, e in arches.items():
                tf = e.get("think_format")
                if tf and "num_predict" in tf:
                    self.assertGreaterEqual(tf["num_predict"], floor,
                                            f"{pid}/{arch}: num_predict below floor")

    def test_unmeasured_blocks_carry_a_reason(self):
        for pid, arches in self.exp["expect"].items():
            for arch, e in arches.items():
                if e.get("status") == "unmeasured":
                    self.assertTrue(e.get("reason", "").strip(),
                                    f"{pid}/{arch}: unmeasured with no reason")


class _PoisonStub:
    """tags/unload/generate for check_poison_probe; responses are canned."""

    def __init__(self, responses, models=("qwen2.5vl:3b-q4_K_M",)):
        self.responses = list(responses)
        self.models = list(models)
        self.queue_waits = []
        self.unloads = 0

    def tags(self):
        return self.models

    def unload(self, model):
        self.unloads += 1

    def generate(self, model, prompt, **kw):
        return self.responses.pop(0)


class TestPoisonProbe(unittest.TestCase):
    """The #214 degenerate-decode fingerprint and the probe's verdict wiring.

    The classifier must key on the actual poison signature — done_reason null
    or a single repeated glyph — and NOT on short/empty responses, which the
    num_predict trap and think-budget exhaustion produce for other reasons.
    """

    EXPECT = {"model": "qwen2.5vl:3b-q4_K_M"}

    def test_degenerate_fingerprints(self):
        deg = checks.is_degenerate_decode
        self.assertTrue(deg("?" * 31, None))          # clip-path poison
        self.assertTrue(deg("!" * 31, None))          # 0.7.1 Go-engine poison
        self.assertTrue(deg("?" * 31, "stop"))        # glyph run, however finished
        self.assertTrue(deg("anything", None))        # done_reason null alone
        self.assertFalse(deg("The photo shows a checkerboard.", "stop"))
        self.assertFalse(deg("", "stop"))             # empty is a different defect
        self.assertFalse(deg("OK", "stop"))           # short is not degenerate
        self.assertFalse(deg("???", "stop"))          # under the run-length floor

    def test_skip_without_expectation(self):
        r = checks.check_poison_probe(_PoisonStub([]), None, "cuda-dynres-903")
        self.assertEqual(r["status"], SKIP)

    def test_pass_on_healthy_decode_and_clean_slot(self):
        stub = _PoisonStub([
            {"response": "A black and white checkerboard.", "done_reason": "stop"},
            {"response": "OK", "done_reason": "stop"},
        ])
        r = checks.check_poison_probe(stub, self.EXPECT, "cuda-dynres-903")
        self.assertEqual(r["status"], PASS)
        self.assertEqual(stub.unloads, 2)  # fresh slot in, clean server out

    def test_fail_on_degenerate_trigger(self):
        stub = _PoisonStub([
            {"response": "?" * 31, "done_reason": None},
            {"response": "?" * 31, "done_reason": None},
        ])
        r = checks.check_poison_probe(stub, self.EXPECT, "cuda-dynres-903")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("trigger request", r["summary"])

    def test_fail_on_slot_residue(self):
        stub = _PoisonStub([
            {"response": "A checkerboard pattern.", "done_reason": "stop"},
            {"response": "?" * 31, "done_reason": None},
        ])
        r = checks.check_poison_probe(stub, self.EXPECT, "cuda-dynres-903")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("slot residue", r["summary"])

    def test_fail_when_model_missing(self):
        stub = _PoisonStub([], models=["something-else:latest"])
        r = checks.check_poison_probe(stub, self.EXPECT, "cuda-dynres-903")
        self.assertEqual(r["status"], FAIL)

    def test_poison_tables_reference_real_profiles(self):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            exp = tomllib.load(fh)
        for pid, entry in exp.get("poison", {}).items():
            self.assertIn(pid, exp["profiles"],
                          f"[poison.{pid}] names a profile that does not exist")
            self.assertTrue(entry.get("model", "").strip(),
                            f"[poison.{pid}] has no model")



class PoisonNodeCorroboration(unittest.TestCase):
    """The meter (llama/compat/801) is optional; absence must never fail, and
    node-level overflow must fail even when the decode reads healthily."""

    HEALTHY = {"response": "A black and white checkered pattern.", "done_reason": "stop"}
    EXPECT = {"model": "qwen2.5vl:3b-q4_K_M"}

    def _stub(self):
        return _PoisonStub([self.HEALTHY, {"response": "OK", "done_reason": "stop"}])

    def test_no_container_is_not_a_failure(self):
        r = checks.check_poison_probe(self._stub(), self.EXPECT, "cuda-dynres-903",
                                      container=None)
        self.assertEqual(r["status"], checks.PASS)
        self.assertIn("no container resolved", r["summary"])

    def test_meter_off_is_not_a_failure(self):
        with mock.patch.object(checks, "container_logs", return_value="no meter here"):
            r = checks.check_poison_probe(self._stub(), self.EXPECT,
                                          "cuda-dynres-903", container="c")
        self.assertEqual(r["status"], checks.PASS)
        self.assertIn("meter off", r["summary"])

    def test_log_read_failure_is_not_a_failure(self):
        with mock.patch.object(checks, "container_logs", side_effect=OSError("nope")):
            r = checks.check_poison_probe(self._stub(), self.EXPECT,
                                          "cuda-dynres-903", container="c")
        self.assertEqual(r["status"], checks.PASS)
        self.assertIn("log read failed", r["summary"])

    def test_clean_meter_is_reported(self):
        line = ("CLIP_NODE_STATS name=ffn_down-31 op=MUL_MAT type=f32 n=15728640 "
                "max_abs=49031.0 hr=0.7485 n_gt32k=36 n_gt49k=0 n_gt60k=0 "
                "n_inf=0 n_nan=0")
        with mock.patch.object(checks, "container_logs", return_value=line):
            r = checks.check_poison_probe(self._stub(), self.EXPECT,
                                          "cuda-dynres-903", container="c")
        self.assertEqual(r["status"], checks.PASS)
        self.assertIn("node meter clean", r["summary"])

    def test_overflow_fails_even_when_the_decode_looks_healthy(self):
        """The case the text check cannot see: inf at the node, readable text."""
        line = ("CLIP_NODE_STATS name=ffn_down-31 op=MUL_MAT type=f32 n=15728640 "
                "max_abs=53471.0 hr=0.8163 n_gt32k=15 n_gt49k=2 n_gt60k=0 "
                "n_inf=3 n_nan=0")
        with mock.patch.object(checks, "container_logs", return_value=line):
            r = checks.check_poison_probe(self._stub(), self.EXPECT,
                                          "cuda-dynres-903", container="c")
        self.assertEqual(r["status"], checks.FAIL)
        self.assertIn("non-finite", r["summary"])
        self.assertIn("ffn_down-31", r["summary"])

    def test_nan_counts_too(self):
        line = "CLIP_NODE_STATS name=ffn_down-31 n_inf=0 n_nan=2"
        with mock.patch.object(checks, "container_logs", return_value=line):
            r = checks.check_poison_probe(self._stub(), self.EXPECT,
                                          "cuda-dynres-903", container="c")
        self.assertEqual(r["status"], checks.FAIL)


@unittest.skipUnless(
    os.path.exists(os.path.join(checks.SUITE_DIR, "summarize_engine_compare.py")),
    "release lineages ship preflight/ without the suite; quality scoring "
    "SKIPs there and so must its tests")
class TestQualityCappedExcluded(unittest.TestCase):
    """A capped arm scores json_valid: False as a side effect of truncation;
    counting it as a QUALITY failure misattributes a harness setting to the
    model (ADR 0012 conv 9 — the same rule the summarizers enforce)."""

    def test_scoped_to_this_runs_tests_not_the_shared_file(self):
        # The scores file is shared per (platform, arch) tag across profiles;
        # a capped arm left by ANOTHER profile's test list must not fail a
        # run that never requested it.
        scores = {"bbox_contract": {"json_valid": False, "eval_count": 2200,
                                    "num_predict": 2200,
                                    "done_reason": "length"},
                  "scene_single": {"json_valid": True, "eval_count": 100,
                                   "num_predict": 2200,
                                   "done_reason": "stop"}}
        eligible, capped = checks.quality_eligible(
            scores, tests=["scene_single"])
        self.assertEqual(list(eligible), ["scene_single"])
        self.assertEqual(capped, [])

    def test_capped_blocks_leave_the_quality_denominator(self):
        scores = {"scene_single": {"json_valid": False, "eval_count": 2200,
                                   "num_predict": 2200,
                                   "done_reason": "length"},
                  "document_single": {"json_valid": True, "eval_count": 100,
                                      "num_predict": 2200,
                                      "done_reason": "stop"}}
        eligible, capped = checks.quality_eligible(scores)
        self.assertEqual(list(eligible), ["document_single"])
        self.assertEqual(capped, ["scene_single"])

    def test_errored_blocks_are_neither_eligible_nor_capped(self):
        scores = {"scene_single": {"error": "boom"}}
        eligible, capped = checks.quality_eligible(scores)
        self.assertEqual(eligible, {})
        self.assertEqual(capped, [])

    def test_a_loop_verdict_leaves_the_denominator_and_is_named(self):
        # LOOP_DETECT=1 reaches vision_suite through the inherited environment. A cell ended on a loop (ADR 0049)
        # was scored on output cut at the loop -- held back by the server it even sits at eval == num_predict -- so
        # it is neither a quality score nor capped: it is reported as the loop it is.
        scores = {"scene_single": {"json_valid": False, "eval_count": 2200, "num_predict": 2200,
                                   "done_reason": "loop", "failure_mode": "loop detected:content",
                                   "loop_kind": "content"},
                  "document_single": {"json_valid": True, "eval_count": 100, "num_predict": 2200,
                                      "done_reason": "stop"}}
        eligible, capped = checks.quality_eligible(scores)
        self.assertEqual(list(eligible), ["document_single"])
        self.assertEqual(capped, [])
        self.assertEqual(checks.quality_looped(scores), ["scene_single (loop:content)"])
        self.assertEqual(checks.quality_looped(scores, tests=["document_single"]), [])




class TestMlxPayloadPin(unittest.TestCase):
    """No mlx-metal profile asserted which MLX it was actually running.

    (The original wording here said these profiles "exist BECAUSE the MLX pin
    moved". That is false for two of them — a5d65906 and c82b0464 both carry
    adf21dea, so 0-32-14 was cut for the llama.cpp move — and the pins landed by
    this same change are what refute it. The rule stands on its own: a profile
    serving the MLX payload must record which MLX it was measured on.)

    mlx-metal-0-33-0 says so about itself: "The MLX runner is the payload under
    test here, so the MLX bump alone requires this new profile". But
    `llama_cpp_build` is the only payload identity the harness checked, and it
    describes the wrong payload on this platform (these profiles correctly set
    `patchset = []`). So another MLX bump under the same base version would
    match `version_pattern`, resolve the profile, and inherit its measured
    ladders and budgets with nothing failing loudly — the exact failure
    payload_pin exists to prevent, on the platform whose payload IS MLX.

    The runner already reports the value: mlxrunner/server.go logs
    "MLX engine initialized" with a `git describe` string whose g-suffix is the
    MLX_VERSION commit, e.g. 0.32.1-37-gc793734 for c793734eb715…
    """

    PIN = "c793734eb715dbcfdb1ced58e348ec53c2d7ed85"
    LINE = ('time=2026-08-30T09:20:01.893+10:00 level=INFO source=server.go:47 '
            'msg="MLX engine initialized" "MLX version"=%s device=gpu\n')

    def pin(self, profile, log, container="native", log_cmd="cat x"):
        with mock.patch.object(probes, "container_logs", return_value=log):
            return checks.check_mlx_payload_pin(profile, container, 0,
                                                log_cmd=log_cmd)

    def test_matching_pin_passes(self):
        r = self.pin({"mlx_build": self.PIN}, self.LINE % "0.32.1-37-gc793734")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("c793734", r["summary"])

    def test_a_different_mlx_build_fails(self):
        """The whole point: the previous pin under the same base version."""
        r = self.pin({"mlx_build": self.PIN}, self.LINE % "0.32.0-12-g27fec90")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("27fec90", r.get("actual", ""))

    def test_no_declared_pin_skips_loudly(self):
        """Platforms with no MLX payload must not be failed, and must not be
        silently passed either."""
        r = self.pin({}, self.LINE % "0.32.1-37-gc793734")
        self.assertEqual(r["status"], SKIP)
        self.assertTrue(r.get("diagnosis"), "a skip must say how to close it")

    def test_no_log_access_skips_rather_than_passing(self):
        r = checks.check_mlx_payload_pin({"mlx_build": self.PIN}, None, 0,
                                         log_cmd=None)
        self.assertEqual(r["status"], SKIP)

    def test_an_unparseable_version_never_passes(self):
        """An exact-tag build reports no g-suffix. We cannot confirm the pin
        from that, and 'cannot confirm' must not read as 'confirmed'."""
        r = self.pin({"mlx_build": self.PIN}, self.LINE % "0.32.1")
        self.assertNotEqual(r["status"], PASS)
        self.assertIn("0.32.1", r["summary"] + str(r.get("actual", "")))

    def test_absent_line_never_passes(self):
        """No engine-init line in the window means nothing was verified."""
        r = self.pin({"mlx_build": self.PIN}, "some unrelated log\n")
        self.assertNotEqual(r["status"], PASS)

    def container_pin(self, profile, log, payload):
        """The container path: no --log-cmd, so the shipped-library fallback is available. The native path keeps
        only the log, because there is no container to read a library out of."""
        with mock.patch.object(probes, "container_logs", return_value=log), \
                mock.patch.object(checks, "mlx_build_payload", return_value=payload):
            return checks.check_mlx_payload_pin(profile, "ollama-canary", 0, log_cmd=None)

    def test_a_run_that_never_touched_mlx_asserts_from_the_shipped_library(self):
        """A CUDA profile pins the MLX payload its image ships, but its preflight loads llama.cpp models, so no
        engine-init line appears. Measured 2026-09-12: that turned the pin into "no MLX engine-init line in the log
        window" and failed a run whose payload was exactly the pinned one."""
        r = self.container_pin({"mlx_build": self.PIN}, "no mlx here\n", "0.32.1-37-gc793734")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("libmlx.so", r["summary"])
        self.assertIn("skew", r["summary"],
                      "a library read cannot see binary/payload skew, and the summary must say which source "
                      "answered")

    def test_the_library_fallback_still_catches_a_different_build(self):
        r = self.container_pin({"mlx_build": self.PIN}, "no mlx here\n", "0.32.0-12-g27fec90")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("27fec90", r.get("actual", ""))

    def test_no_line_and_no_library_still_fails(self):
        """An image with no MLX payload and no MLX load verifies nothing, and nothing is not a pass."""
        r = self.container_pin({"mlx_build": self.PIN}, "no mlx here\n", None)
        self.assertEqual(r["status"], FAIL)

    def test_a_live_line_wins_over_the_library(self):
        """Only the line names the MLX the binary actually dlopen'd, so it stays the first source: here the library
        would have failed the check and the line passes it."""
        r = self.container_pin({"mlx_build": self.PIN}, self.LINE % "0.32.1-37-gc793734", "0.32.0-12-g27fec90")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("engine-init", r["summary"])




class TestMlxPayloadPinWindow(unittest.TestCase):
    """The window must be enforced by the CHECK, not by the fetch command.

    container_logs does `log_cmd.format(container=..., since=...)`, so a
    template with no {since} placeholder silently drops the window — and
    `cat <serve log>` is exactly what this check's own diagnosis prescribes on
    the native macOS path, which is the ONLY path where mlx_build is declared.
    Before this fix a month-old engine-init line, in a run that loaded no model
    at all, returned PASS "matches the measured payload".
    """

    PIN = "27fec909a3df9e572f5195607a453e273e7d80d0"

    @staticmethod
    def line(ts, ver):
        return (f'time={ts} level=INFO source=server.go:47 '
                f'msg="MLX engine initialized" "MLX version"={ver} device=gpu\n')

    def pin(self, log, since, profile=None):
        with mock.patch.object(probes, "container_logs", return_value=log):
            return checks.check_mlx_payload_pin(
                profile or {"mlx_build": self.PIN}, "native", since,
                log_cmd="cat serve.log")

    def test_a_line_older_than_the_window_never_passes(self):
        stale = self.line("2026-07-31T09:20:01.893+10:00", "0.32.0-12-g27fec90")
        r = self.pin(stale, time.time() - 5)
        self.assertNotEqual(r["status"], PASS,
                            "a month-old line satisfied a five-second window")

    def test_a_line_inside_the_window_still_passes(self):
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + "+00:00"
        with mock.patch.object(probes, "container_logs",
                               return_value=self.line(now, "0.32.1-3-g27fec90")):
            r = checks.check_mlx_payload_pin({"mlx_build": self.PIN}, "native",
                                             0, log_cmd="cat serve.log")
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_nothing_in_the_window_is_a_failure_not_a_skip(self):
        """check_payload_proof FAILs for the same condition. A SKIP leaves the
        run's exit code at 0, so a deploy gated on it goes green with the pin
        unasserted."""
        r = self.pin("unrelated log line\n", time.time() - 5)
        self.assertEqual(r["status"], FAIL)

    def test_a_dirty_mlx_tree_fails_rather_than_skipping(self):
        """`git describe --dirty` (mlx/CMakeLists.txt) marks a
        modified MLX source tree — precisely the different-payload case this
        check exists to catch. It must not degrade to 'cannot parse'."""
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + "+00:00"
        with mock.patch.object(
                probes, "container_logs",
                return_value=self.line(now, "0.32.1-3-g27fec90-dirty")):
            r = checks.check_mlx_payload_pin({"mlx_build": self.PIN}, "native",
                                             0, log_cmd="cat serve.log")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("dirty", r["summary"] + str(r.get("diagnosis", "")))

    # ---- carried MLX patches (ADR 0051): the stamp's -carry.<id> ----

    CARRY = "da003eda"

    def carry_pin(self, profile, version):
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + "+00:00"
        with mock.patch.object(probes, "container_logs",
                               return_value=self.line(now, version)):
            return checks.check_mlx_payload_pin(profile, "native", 0,
                                                log_cmd="cat serve.log")

    def test_a_carried_patch_set_the_profile_pins_passes(self):
        r = self.carry_pin({"mlx_build": self.PIN, "mlx_carry": self.CARRY},
                           "0.32.1-3-g27fec90-carry." + self.CARRY)
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn(self.CARRY, r["summary"])

    def test_a_carried_patch_set_the_profile_never_saw_fails(self):
        """The case the stamp exists for: same MLX_VERSION, patched payload,
        and a profile measured on the unpatched pin."""
        r = self.carry_pin({"mlx_build": self.PIN},
                           "0.32.1-3-g27fec90-carry." + self.CARRY)
        self.assertEqual(r["status"], FAIL)
        self.assertIn(self.CARRY, r["summary"])
        self.assertNotIn("dirty", r["summary"])

    def test_a_profile_measured_with_patches_fails_an_unpatched_build(self):
        r = self.carry_pin({"mlx_build": self.PIN, "mlx_carry": self.CARRY},
                           "0.32.1-3-g27fec90")
        self.assertEqual(r["status"], FAIL)
        self.assertIn(self.CARRY, r["summary"])

    def test_a_different_carried_patch_set_fails(self):
        r = self.carry_pin({"mlx_build": self.PIN, "mlx_carry": self.CARRY},
                           "0.32.1-3-g27fec90-carry.0badf00d")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("0badf00d", r["summary"])

    def test_a_carry_on_the_wrong_commit_still_fails_on_the_commit(self):
        r = self.carry_pin({"mlx_build": self.PIN, "mlx_carry": self.CARRY},
                           "0.32.1-37-gc793734-carry." + self.CARRY)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("not the one measured", r["summary"])

    def test_dirty_still_fails_when_the_profile_pins_a_carry(self):
        """-dirty means the tree is NOT the pin plus exactly the carried
        patches; a carry pin must not soften that."""
        r = self.carry_pin({"mlx_build": self.PIN, "mlx_carry": self.CARRY},
                           "0.32.1-3-g27fec90-dirty")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("dirty", r["summary"])

    def test_a_pin_too_short_to_identify_a_commit_never_passes(self):
        """`short.startswith(expected)` accepted a 3-char pin against a commit
        it does not name."""
        now = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()) + "+00:00"
        with mock.patch.object(probes, "container_logs",
                               return_value=self.line(now, "0.32.1-3-gc790000")):
            r = checks.check_mlx_payload_pin({"mlx_build": "c79"}, "native", 0,
                                             log_cmd="cat serve.log")
        self.assertNotEqual(r["status"], PASS)


class TestSchemaConstrainedFormat(unittest.TestCase):
    """ADR 0033 replaced the MLX runner's constrained sampling with upstream's
    grammar engine, and the harness gated it with `json.loads()` succeeding.

    fmt="json" was the only format usage anywhere in preflight, so a regression
    that emits syntactically valid but SCHEMA-VIOLATING JSON passed clean —
    which is precisely what constrained decoding exists to prevent. These pin a
    schema the response must actually conform to.
    """

    SCHEMA = {"type": "object",
              "properties": {"count": {"type": "integer"},
                             "colors": {"type": "array",
                                        "items": {"type": "string"}}},
              "required": ["count", "colors"]}

    def run_check(self, body):
        expect = {"model": "m",
                  "think_format": {"num_predict": 4000, "schema": self.SCHEMA,
                                   "require_nonempty_thinking": False}}
        client = StubClient([], think={"response": body, "thinking": "hm",
                                       "eval_count": 40})
        return checks.check_think_format(client, expect, "arch", 600)

    def test_a_conforming_response_passes(self):
        r = self.run_check('{"count": 3, "colors": ["red", "blue"]}')
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_valid_json_that_violates_the_schema_fails(self):
        """The exact regression the old gate could not see: parses fine, wrong
        shape entirely."""
        r = self.run_check('{"facts": ["a", "b", "c"]}')
        self.assertEqual(r["status"], FAIL)
        self.assertIn("count", r["summary"])

    def test_a_wrong_scalar_type_fails(self):
        """Constrained decoding is supposed to make this unreachable; if it
        stops doing so the harness must say it, not shrug at valid JSON."""
        r = self.run_check('{"count": "three", "colors": ["red"]}')
        self.assertEqual(r["status"], FAIL)
        self.assertIn("integer", r["summary"])

    def test_a_wrong_array_item_type_fails(self):
        r = self.run_check('{"count": 1, "colors": [7]}')
        self.assertEqual(r["status"], FAIL)

    def test_the_schema_is_sent_as_the_format(self):
        """A schema that is not actually transmitted gates nothing."""
        sent = {}

        class Recorder(StubClient):
            def generate(self, model, prompt, **kw):
                sent.update(kw)
                return dict(self.think, _queue_wait_s=0.0)

        expect = {"model": "m",
                  "think_format": {"num_predict": 4000, "schema": self.SCHEMA}}
        client = Recorder([], think={"response": '{"count": 1, "colors": []}',
                                     "thinking": "hm", "eval_count": 40})
        checks.check_think_format(client, expect, "arch", 600)
        self.assertEqual(sent.get("fmt"), self.SCHEMA)

    def test_no_schema_keeps_the_old_json_only_behaviour(self):
        expect = {"model": "m", "think_format": {"num_predict": 4000}}
        client = StubClient([], think={"response": '{"facts": []}',
                                       "thinking": "hm", "eval_count": 40})
        r = checks.check_think_format(client, expect, "arch", 600)
        self.assertEqual(r["status"], PASS, r["summary"])


class TestBudgetProvenance(unittest.TestCase):
    """`status = "measured"` covered two kinds of value, and only one was.

    In an mlx-metal block the LADDER is measured on the build under test, but
    budget_min/max_tokens and image_min/max_pixels are not: the native MLX path
    emits no load_hparams line, so check_payload_proof — the only consumer that
    could observe them — SKIPs, and check_pinned_image_token_budget SKIPs too
    for want of a `pinned` block. Sixteen values across four profiles were
    declared measured while nothing on the platform could see them.

    They are not deleted: they are true, they document the budget, and the
    arithmetic test still catches a later hand-edit typo. What changes is that
    the file now says which half was observed.
    """

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_unobservable_budgets_say_so(self):
        """Every MLX platform, not only mlx-metal. The MLX runner writes no
        load_hparams line on CUDA either: a fresh gemma4:31b-nvfp4 load in an
        mlx-cuda canary, with nothing else loading, logged its one MLX runner
        launch and no pixel line at all (2026-10-01). The mlx-cuda gemma4 block
        had said otherwise since 2026-08-17. That read most likely came from a
        llama-server line in the same log window, from a GGUF gemma4, which logs
        the same budgets."""
        for pid, arches in self.exp["expect"].items():
            prof = self.exp["profiles"].get(pid, {})
            if not str(prof.get("platform", "")).startswith("mlx"):
                continue
            for arch, e in arches.items():
                if not isinstance(e, dict) or "budget_max_tokens" not in e:
                    continue
                self.assertIs(e.get("budgets_observed"), False,
                              f"{pid}/{arch} declares budgets that nothing on "
                              f"this platform can observe, without saying so")

    def test_the_flag_cannot_dodge_a_check_that_could_have_run(self):
        """The abuse guard. `budgets_observed = false` is a statement about the
        PLATFORM, not a way to excuse a block on one that has a load log.

        A load log is not the same as the line, though. payload_proof reads
        llama.cpp's `load_hparams: image_*_pixels` line, so only a platform that
        serves through llama-server can show it. The MLX runner writes none on
        either backend: on an H100 on 2026-09-30, all 72 such lines followed a
        llama-server launch and none followed any of the 20 MLX runner launches.
        So an MLX platform may carry the flag even where its profile has a
        container. Any other platform may carry it only with no container."""
        for pid, arches in self.exp["expect"].items():
            prof = self.exp["profiles"].get(pid, {})
            if str(prof.get("platform", "")).startswith("mlx"):
                continue
            for arch, e in arches.items():
                if not isinstance(e, dict) or e.get("budgets_observed") is not False:
                    continue
                self.assertIn("no container", prof.get("reference_image", ""),
                              f"{pid}/{arch} claims budgets are unobservable, but "
                              f"its profile has a container and payload_proof "
                              f"could read them")

    def test_payload_proof_says_which_kind_of_skip_it_is(self):
        r = checks.check_payload_proof(
            {"budgets_observed": False, "image_min_pixels": 1, "patch_stride": 1,
             "budget_min_tokens": 1, "image_max_pixels": 1,
             "budget_max_tokens": 1}, "arch", None, 0)
        self.assertEqual(r["status"], SKIP)
        self.assertIn("not observable", r["summary"])

    def test_a_container_does_not_turn_unobservable_budgets_into_a_failure(self):
        """mlx-cuda's profile has a container image, and its MLX runner writes no
        load_hparams line either. Reading that log could only FAIL on a line
        nothing emits, so the flag decides before the container does."""
        r = checks.check_payload_proof(
            {"budgets_observed": False, "image_min_pixels": 1, "patch_stride": 1,
             "budget_min_tokens": 1, "image_max_pixels": 1,
             "budget_max_tokens": 1}, "arch", "a-container", 0)
        self.assertEqual(r["status"], SKIP)
        self.assertIn("not observable", r["summary"])

    def test_a_normal_block_keeps_the_old_skip(self):
        r = checks.check_payload_proof({"image_min_pixels": 1}, "arch", None, 0)
        self.assertEqual(r["status"], SKIP)
        self.assertIn("no container resolved", r["summary"])


class TestAspectLadder(unittest.TestCase):
    """The token ladder varies image SIZE at a fixed 16:9, which is one axis.

    ladder_sizes is 256x144 .. 3072x1728 — every rung 16:9. A budget-fill arch
    scales any input to the same grid, so for gemma4 all five rungs are
    mathematically forced to the same number and "5/5 geometries within +/-2"
    reports one degree of freedom as five. Measured on the deployed build,
    gemma4:12b spans 1058-1102 once the ASPECT RATIO moves (1:1 -> 1091,
    4:3 -> 1066, 4:1 -> 1058), so the axis exists and the ladder never touched
    it.

    This runs as a separate expectation rather than by widening ladder_sizes:
    that list is global, and every measured ladder in the file — CUDA, ROCm,
    metal, mlx — was taken at those five geometries. Adding a rung would
    invalidate ~29 blocks on hosts that cannot be re-measured from here, which
    ADR 0011 forbids doing to make anything line up.
    """

    def stub(self, values):
        return StubClient(list(values))

    def test_matching_counts_pass(self):
        e = {"model": "m", "ladder_tolerance": 2,
             "aspect_ladder": {"768x768": 1091, "1024x768": 1066}}
        r = checks.check_aspect_ladder(self.stub([1066, 1091]), e, "arch")
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_a_drifted_count_fails_and_names_the_geometry(self):
        e = {"model": "m", "ladder_tolerance": 2,
             "aspect_ladder": {"768x768": 1091, "1024x768": 1066}}
        r = checks.check_aspect_ladder(self.stub([1200, 1091]), e, "arch")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("1024x768", r["summary"])

    def test_tolerance_is_honoured(self):
        e = {"model": "m", "ladder_tolerance": 2,
             "aspect_ladder": {"768x768": 1091}}
        r = checks.check_aspect_ladder(self.stub([1093]), e, "arch")
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_no_expectation_skips(self):
        r = checks.check_aspect_ladder(self.stub([]), {"model": "m"}, "arch")
        self.assertEqual(r["status"], SKIP)

    def test_a_declared_probe_must_add_a_degree_of_freedom(self):
        """Its whole purpose is to move a value the 16:9 ladder cannot. A probe
        whose geometries all predict the SAME number would pass while proving
        nothing, which is the defect this check exists to fix."""
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            exp = tomllib.load(fh)
        for pid, arches in exp["expect"].items():
            for arch, e in arches.items():
                if not isinstance(e, dict) or "aspect_ladder" not in e:
                    continue
                vals = list(e["aspect_ladder"].values())
                self.assertGreater(len(vals), 1, f"{pid}/{arch}: one geometry")
                flat = e.get("ladder", [None])[0]
                distinct = set(vals) | ({flat} if flat is not None else set())
                self.assertGreater(
                    len(distinct), 1,
                    f"{pid}/{arch}: every aspect geometry predicts the same "
                    f"count as the 16:9 ladder, so it adds no coverage")


class TestReleaseMatrixColumns(unittest.TestCase):
    """The generated matrix is the fold's headline artifact — it is embedded in
    README.md and attached to the release — so a cell that reads green for a
    check nobody ran is the exact claim release_matrix.py's docstring exists to
    forbid ("a hand-written green badge is worse than none").

    "Output quality" was mapped to {"text_baseline", "quality"} and read green
    on every run ever recorded. Neither name is the quality verdict:
    check_quality records "extraction_quality", nothing has ever emitted
    "quality", and "text_baseline" is preflight.py's prefix calibration, PASS
    for every arch that gets past the probe. A missed recall floor rendered
    green; so did a run that never asked for the quality arm.
    """

    COLUMN = "Output quality"
    HERE = pathlib.Path(__file__).parent

    # Names no longer emitted by the harness but carried by artifacts recorded
    # before a rename. Kept explicit so this test still holds on a lineage
    # cherry-picked without runs/, and so adding one is a deliberate act.
    RECORDED_ALIASES = {"pinned_budget"}

    def render(self, results, platform="cuda",
               version="0.33.2-dynres-5-gsynthet"):
        """Render one synthetic artifact and return {column: cell} for its row.

        Goes through main() rather than the group logic directly: the bug was
        in the mapping the renderer reads, which a unit test of worst() cannot
        see.
        """
        run = {"meta": {"platform": platform, "version": version,
                        "started_utc": "20260904T120000"},
               "results": results}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run.json")
            with open(path, "w") as fh:
                json.dump(run, fh)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                release_matrix.main([path])
        columns = [g for g, _ in release_matrix.GROUPS] + ["measured on"]
        for line in out.getvalue().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0] == f"**{platform}**":
                self.assertEqual(len(cells) - 1, len(columns), line)
                return dict(zip(columns, cells[1:]))
        self.fail(f"no row rendered for {platform}:\n{out.getvalue()}")

    @staticmethod
    def rec(check, status, arch="gemma4", summary="synthetic"):
        return {"check": check, "arch": arch, "status": status,
                "summary": summary}

    # A run always carries these; they are what made the false green invisible
    # — every other column was legitimately green beside it.
    def with_baseline(self, *extra):
        return [self.rec("version", PASS, arch=None),
                self.rec("text_baseline", PASS),
                self.rec("token_ladder", PASS),
                self.rec("endpoint_exclusive", PASS, arch=None)] + list(extra)

    def test_a_failed_quality_arm_is_not_green(self):
        """The regression. A missed recall floor is a FAIL an operator reads
        the matrix to find; it rendered green because the column was watching
        two names the check does not use."""
        row = self.render(self.with_baseline(
            self.rec("extraction_quality", FAIL,
                     summary="label_recall 0.42 < 0.7")))
        self.assertEqual(row[self.COLUMN], "**FAIL**")
        self.assertEqual(row["Image size ladder"], "green")   # unaffected

    def test_no_quality_result_reads_not_run(self):
        """--quality is opt-in (preflight.py), so most runs record no quality
        verdict at all. Absence is shown, never assumed green — the same rule
        the generator applies to a surface with no run."""
        row = self.render(self.with_baseline())
        self.assertEqual(row[self.COLUMN], "not run")

    def test_a_skipped_quality_arm_reads_skipped(self):
        """check_quality SKIPs on a lineage carrying preflight/ without
        vision_suite.py, and where no thresholds are recorded. Not measured is
        not the same as measured and passed."""
        row = self.render(self.with_baseline(
            self.rec("extraction_quality", SKIP,
                     summary="vision_suite.py is not present in this tree")))
        self.assertEqual(row[self.COLUMN], "skipped")

    def test_a_passing_quality_arm_is_green(self):
        """The column must still be able to say green — from the check that
        actually measured it."""
        row = self.render(self.with_baseline(
            self.rec("extraction_quality", PASS,
                     summary="json_valid=1.00 label_recall=0.83")))
        self.assertEqual(row[self.COLUMN], "green")

    def test_the_prefix_calibration_cannot_carry_a_column(self):
        """text_baseline is not a verdict: preflight.py records it PASS for
        every arch that reaches the ladder, and its only other status (ERROR)
        returns before any further check runs. A check that cannot fail can
        only inflate the group it is mapped into."""
        for column, names in release_matrix.GROUPS:
            self.assertNotIn("text_baseline", names, column)

    def test_every_mapped_name_is_one_something_records(self):
        """The bug in one line: "quality" was a name nothing had ever emitted,
        and a column watching only names nobody records reports on nothing.
        Rather than re-checking two names by hand, every name in GROUPS must be
        one the harness emits today or one a recorded artifact carries."""
        src = "\n".join((self.HERE / f).read_text()
                        for f in ("checks.py", "preflight.py"))
        known = set(re.findall(r'result\(\s*"([a-z0-9_]+)"', src))
        known |= set(re.findall(r'^\s*name = "([a-z0-9_]+)"', src, re.M))
        known |= self.RECORDED_ALIASES
        for artifact in sorted((self.HERE / "runs").glob("*.json")):
            try:
                recorded = json.loads(artifact.read_text())
            except (ValueError, OSError):
                continue          # a half-written artifact proves nothing here
            known |= {r.get("check") for r in recorded.get("results", [])}
        self.assertIn("extraction_quality", known,
                      "checks.py no longer emits the name this test relies on")
        for column, names in release_matrix.GROUPS:
            for name in sorted(names):
                self.assertIn(name, known,
                              f'the "{column}" column watches for "{name}", '
                              f"which neither checks.py/preflight.py emits nor "
                              f"any recorded run carries")

    # Checks the harness emits that deliberately have no column, and why.
    NOT_A_VERDICT = {
        "text_baseline": "prefix calibration, PASS for every arch past the probe "
                         "(test_the_prefix_calibration_cannot_carry_a_column)",
    }

    def test_every_emitted_check_has_a_column(self):
        """The reverse of the test above. mlx_payload_pin, toolchain_pin and
        aspect_ladder could FAIL, and no column watched them, so the matrix read
        through their failures: the H100's cuda run on 2026-09-30 failed only
        mlx_payload_pin, and its matrix showed no FAIL anywhere. Every name the
        harness emits now has a column, or an entry in NOT_A_VERDICT saying why
        it has none."""
        src = "\n".join((self.HERE / f).read_text()
                        for f in ("checks.py", "preflight.py"))
        emitted = set(re.findall(r'result\(\s*"([a-z0-9_]+)"', src))
        emitted |= set(re.findall(r'^\s*name = "([a-z0-9_]+)"', src, re.M))
        self.assertIn("mlx_payload_pin", emitted,
                      "the scan no longer finds a check this test relies on")
        mapped = set().union(*(names for _, names in release_matrix.GROUPS))
        for name in sorted(emitted - mapped):
            self.assertIn(name, self.NOT_A_VERDICT,
                          f'preflight emits "{name}", but no release-matrix '
                          f"column watches it, so its FAIL would never show")

    def test_a_failed_pin_shows_in_its_own_column(self):
        for check, column in (("mlx_payload_pin", "MLX build pin"),
                              ("toolchain_pin", "Toolchain pin")):
            with self.subTest(check=check):
                row = self.render(self.with_baseline(
                    self.rec(check, FAIL, arch=None, summary="pin moved")))
                self.assertEqual(row[column], "**FAIL**")
                self.assertEqual(row["Build identity"], "green")

    def test_a_pin_the_profile_does_not_record_leaves_build_identity_green(self):
        """The reason the pins have their own columns: rocm7 records no MLX
        build, and folded into Build identity that skip would grey it."""
        row = self.render(self.with_baseline(self.rec(
            "mlx_payload_pin", SKIP, arch=None,
            summary="profile records no mlx_build to assert against")))
        self.assertEqual(row["Build identity"], "green")
        self.assertEqual(row["MLX build pin"], "skipped")

    def test_a_failed_aspect_ladder_shows_beside_a_green_token_ladder(self):
        row = self.render(self.with_baseline(
            self.rec("aspect_ladder", FAIL, summary="1024x768: 770 -> 812")))
        self.assertEqual(row["Aspect ladder"], "**FAIL**")
        self.assertEqual(row["Image size ladder"], "green")

    def test_an_arch_that_stops_before_its_ladder_is_not_green(self):
        """preflight exits 4 on an unmeasured baseline, and the other arches'
        green ladders used to stand for the surface."""
        for check, status, mark in (("expectation_lookup", "NEEDS_BASELINE", "no baseline"),
                                    ("model_present", FAIL, "**FAIL**")):
            with self.subTest(check=check):
                row = self.render(self.with_baseline(
                    self.rec(check, status, arch="qwen35")))
                self.assertEqual(row["Image size ladder"], mark)

    def test_a_run_that_could_not_resolve_its_profile_is_not_green(self):
        """It passed the version check, then stopped (exit 2). Before this, that
        version PASS alone read as a green build identity."""
        row = self.render([self.rec("version", PASS, arch=None),
                           self.rec("profile_lookup", checks.ERROR, arch=None,
                                    summary="no profile for this version")])
        self.assertEqual(row["Build identity"], "**ERROR**")



class TestMetalStampFollowsADR0032(unittest.TestCase):
    """ADR 0032 amendment 2026-09-19: the native macOS build stamps through
    scripts/env.sh's `git describe --tags --first-parent`, like every other
    build, and the `<base>-maxusai-<sha>` native stamp is retired.

    The v0.34.1 Metal build was made at 12:00:24 on 2026-09-18 and the
    `v0.34.1-dynres` tag was cut at 12:49:45, so it stamped the PREVIOUS fold:
    0.34.0-maxusai-8a7ba949 for the same commit the CUDA image stamps
    0.34.1-dynres-0-g8a7ba94. ADR 0032 records the two as one build. The
    profile must admit both stamps of that build, keep admitting interim builds
    on the 0.34.1 lineage, and keep REFUSING a Metal build made before its fold
    tag exists — which is the mistake, and it now fails at the gate instead of
    shipping a wrong number.
    """

    PROFILE = "mlx-metal-0-34-0"
    ADMIT = (
        "0.34.0-maxusai-8a7ba949",    # the deployed build, legacy native stamp
        "0.34.1-dynres-0-g8a7ba94",   # the same build, stamped as ADR 0032 wants
        "0.34.1-dynres-12-g6bd8634",  # an interim build on the fold's lineage
    )
    REJECT = (
        "0.34.0-dynres-3-g8a7ba94",        # built before v0.34.1-dynres was cut
        "0.34.1-dynres.1-0-g8a7ba94",      # a point tag is a new deploy: widen deliberately
        "0.34.1-dynres-0-g8a7ba94-dirty",  # a dirty tree describes nothing
        "0.35.0-dynres-0-gabcdef0",        # the next fold
        "0.33.2-maxusai-2b95b4a5",         # a previous profile's build
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_profile_admits_both_stamps_of_the_recorded_equivalence(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertRegex(stamp, pat, f"{self.PROFILE} must admit {stamp}")

    def test_profile_refuses_too_early_point_tag_dirty_and_foreign_stamps(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.REJECT:
            self.assertNotRegex(stamp, pat, f"{self.PROFILE} must reject {stamp}")

    def test_the_adr0032_stamp_resolves_to_this_profile_through_preflight(self):
        """Through the resolver the gate actually uses, not the regex alone."""
        import preflight
        pid, _ = preflight.resolve_profile(self.exp, "mlx-metal", "0.34.1-dynres-0-g8a7ba94")
        self.assertEqual(pid, self.PROFILE)

    def test_build_macos_stamps_exactly_what_env_sh_stamps(self):
        """One definition of the stamp. STAMP_ONLY=1 prints the version and exits
        before any build, so this costs a `git describe`, not an MLX compile.

        PATH is a temporary directory holding only git, sed and dirname — all the
        script touches before STAMP_ONLY exits — so this test CANNOT start a real
        build on any host, whatever state the script is in. Its first draft could:
        run before STAMP_ONLY existed, it launched cmake and an MLX compile. A test
        whose red state builds the product is a hazard; this one's exits 127."""
        import shutil
        repo = pathlib.Path(__file__).resolve().parents[4]
        script = repo / "docs/maxusai/vision-suite/build-macos.sh"
        if not (script.exists() and (repo / "scripts/env.sh").exists()):
            self.skipTest("release lineages ship preflight/ alone (CI's 'preflight/ "
                          "alone' step); build-macos.sh and scripts/env.sh are outside it")
        tools = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tools, True)
        for tool in ("git", "sed", "dirname"):
            found = shutil.which(tool)
            if not found:
                self.skipTest(f"{tool} is not on PATH")
            os.symlink(found, os.path.join(tools, tool))
        env = {k: v for k, v in os.environ.items() if k != "VERSION"}
        env["PATH"] = tools
        got = subprocess.run(["/bin/sh", str(script)], cwd=repo, capture_output=True,
                             text=True, env={**env, "STAMP_ONLY": "1"}, timeout=60)
        self.assertEqual(got.returncode, 0, got.stderr)
        want = subprocess.run(["/bin/sh", "-c", '. scripts/env.sh >/dev/null 2>&1; printf %s "$VERSION"'],
                              cwd=repo, capture_output=True, text=True, env=env, timeout=60).stdout
        self.assertTrue(want, "env.sh produced no VERSION")
        self.assertEqual(got.stdout.strip(), want)
        self.assertNotIn("-maxusai-", got.stdout)

class TestRocm7ProfileAdmitsTheV0350Fold(unittest.TestCase):
    """ADR 0032 on gfx1151. The v0.35.0 fold (#427) moves no native input, so its builds share
    rocm7-0-34-4-dynres and the pattern widens to 0.35.0. The fold's gfx1151 preflight repeated the promoted
    image's run in 30 of 32 rows, every measured value included; the other two name the image.

    The profile must keep admitting production's build and admit the fold's builds, interim and tagged. It must
    keep refusing 0.35.1, whose rc0 moves llama.cpp to b11232: that payload needs its own profile.
    """

    PROFILE = "rocm7-0-34-4-dynres"
    ADMIT = (
        "0.34.4-dynres-0-gb43ee8e",    # production's build, the promoted image
        "0.34.4-dynres-41-gfedbe05",   # the v0.35.0 fold's interim build, gated on gfx1151
        "0.35.0-dynres-0-gabcdef0",    # the fold's tag stamp
        "0.35.0-dynres-3-gabcdef0",    # a build after that tag
    )
    REJECT = (
        "0.35.1-dynres-0-gabcdef0",        # the next fold moves llama.cpp: a new profile
        "0.34.2-dynres-0-gf67b1ae",        # a previous payload
        "0.35.0-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.35.0-dynres.1-0-gabcdef0",      # a point tag is a new deploy: widen deliberately
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_profile_admits_production_and_the_v0350_fold(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertRegex(stamp, pat, f"{self.PROFILE} must admit {stamp}")

    def test_profile_refuses_the_next_fold_and_other_payloads(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.REJECT:
            self.assertNotRegex(stamp, pat, f"{self.PROFILE} must reject {stamp}")

    def test_the_fold_tag_stamp_resolves_to_this_profile_through_preflight(self):
        """Through the resolver the gate uses, so no other rocm7 profile claims the stamp first."""
        import preflight
        pid, _ = preflight.resolve_profile(self.exp, "rocm7", "0.35.0-dynres-0-gabcdef0")
        self.assertEqual(pid, self.PROFILE)

    def test_the_patchset_lists_805(self):
        """Every build since #371 carries 805, and the ROCm build applies it."""
        self.assertIn("805", self.exp["profiles"][self.PROFILE]["patchset"])

class TestCudaProfilesForTheV0402Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on the CUDA host. The v0.40.2 fold (#460) moves llama.cpp b11081 -> b11351 and MLX
    59d600b5 -> a59cc231, so CUDA builds get cuda-0-40-2 and mlx-cuda-0-40-2, measured on the release image
    0.40.2-dynres-0-g5623192 (sm_120a). The two share one version pattern, as cuda-dynres-903 and mlx-cuda do, and
    the old pair keeps 0.35.0.

    nemotron's row has no custom_bounds line: on the converted child the release build launched no image flags
    (#480), and a `custom_bounds = []` row would have passed payload_proof on that regression.
    """

    PROFILES = ("cuda-0-40-2", "mlx-cuda-0-40-2")
    PREDECESSOR = {"cuda-0-40-2": "cuda-dynres-903", "mlx-cuda-0-40-2": "mlx-cuda"}
    ADMIT = (
        "0.40.2-dynres-0-g5623192",    # the tag, and the measured release image
        "0.40.2-dynres-2-g19455c6",    # the release image with #483's binary
        "0.40.2-dynres-10-g601b8a6",   # main after the day's merges
        "0.40.2-dynres.1-0-gabcdef0",  # a point tag ADR 0032 cuts for a release build
        "0.40.2-dynres.1-4-g377f9d1",  # production since 2026-10-13 23:39: the point tag + #487
        "0.40.2-dynres.1-6-g9f3baaf",  # the v0.40.3 fold's head, measured here (#488)
        "0.40.3-dynres-0-gabcdef0",    # the v0.40.3 fold: Go-only, the same payload (ADR 0032)
    )
    REJECT = (
        "0.35.0-dynres-0-g043f441",        # the previous payload: cuda-dynres-903 / mlx-cuda
        "0.40.2-dynres-0-g5623192-dirty",  # a dirty tree describes nothing
        "0.40.3-dynres-0-gabcdef0-dirty",  # nor does a dirty v0.40.3 tree
        "0.40.4-dynres-0-gabcdef0",        # v0.40.4 moves llama.cpp to b11521: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.2 CUDA pair drifted: {pats}")

    def test_the_resolver_picks_these_profiles_and_keeps_0350_on_the_old_pair(self):
        import preflight
        for platform, new, old in (("cuda", "cuda-0-40-2", "cuda-dynres-903"), ("mlx-cuda", "mlx-cuda-0-40-2", "mlx-cuda")):
            for stamp in ("0.40.2-dynres-0-g5623192", "0.40.3-dynres-0-gabcdef0"):
                self.assertEqual(preflight.resolve_profile(self.exp, platform, stamp)[0], new, stamp)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.35.0-dynres-0-g043f441")[0], old)

    def test_the_payload_pins(self):
        self.assertEqual(self.exp["profiles"]["cuda-0-40-2"]["llama_cpp_build"], "631109b34")
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["mlx_build"], "a59cc23190f1e26fabcba8693607bb4c34b2ac2b")

    def test_nemotron_keeps_no_custom_bounds(self):
        self.assertNotIn("custom_bounds", self.exp["expect"]["cuda-0-40-2"]["nemotron_h_omni"])

    def test_ladders_equal_the_previous_payloads(self):
        """Measured, and byte-identical to the predecessors': a split is a finding, not a typo to align."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")


class TestCudaProfilesForTheV0405Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on the CUDA host. The v0.40.5 fold (#498) moves llama.cpp b11351 -> b11669 and MLX
    a59cc231 -> bebd6422, so CUDA builds of the v0.40.5-dynres lineage get cuda-0-40-5 and mlx-cuda-0-40-5, measured
    on the fold image 0.40.3-dynres-12-g8761533 (sm_120a) through a run-local expectations copy.

    The fold's interim stamps (0.40.3-dynres-N) cannot be told from v0.40.3 builds by version alone, so the 0-40-2
    pair keeps them; payload_pin is what stops a b11669 build from passing there.
    """

    PROFILES = ("cuda-0-40-5", "mlx-cuda-0-40-5")
    PREDECESSOR = {"cuda-0-40-5": "cuda-0-40-2", "mlx-cuda-0-40-5": "mlx-cuda-0-40-2"}
    ADMIT = (
        "0.40.5-dynres-0-gabcdef0",    # a v0.40.5-dynres tag
        "0.40.5-dynres-3-g1234567",    # main past it
        "0.40.5-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.3-dynres-12-g8761533",       # the fold's interim build: cuda-0-40-2 claims it
        "0.40.2-dynres.1-17-g75c6d35",     # production on the v0.40.3 fold: the b11351 payload
        "0.40.5-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.6-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.5 CUDA pair drifted: {pats}")

    def test_the_resolver_picks_these_profiles_and_keeps_0403_on_the_old_pair(self):
        import preflight
        for platform, new, old in (("cuda", "cuda-0-40-5", "cuda-0-40-2"), ("mlx-cuda", "mlx-cuda-0-40-5", "mlx-cuda-0-40-2")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.5-dynres-0-gabcdef0")[0], new)
            for stamp in ("0.40.3-dynres-12-g8761533", "0.40.2-dynres.1-17-g75c6d35"):
                self.assertEqual(preflight.resolve_profile(self.exp, platform, stamp)[0], old, stamp)

    def test_the_payload_pins(self):
        self.assertEqual(self.exp["profiles"]["cuda-0-40-5"]["llama_cpp_build"], "620d2225c")
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["mlx_build"], "bebd6422f8db88d56e6220520a35bcd146f823f8")

    def test_nemotron_keeps_no_custom_bounds(self):
        self.assertNotIn("custom_bounds", self.exp["expect"]["cuda-0-40-5"]["nemotron_h_omni"])

    def test_ladders_equal_the_previous_payloads(self):
        """Measured, and byte-identical to the predecessors': a split is a finding, not a typo to align."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")
                self.assertEqual(new[arch]["measured_on"], "2026-10-16", f"{pid} {arch}")

class TestCudaProfilesForTheV0413Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on the CUDA host. The v0.40.13 fold (#501) moves llama.cpp b11669 -> b11963 and MLX
    bebd6422 -> 065ec468, so CUDA builds of the v0.40.13-dynres lineage get cuda-0-40-13 and mlx-cuda-0-40-13,
    measured on the fold image 0.40.3-dynres-20-g81dda7d (sm_120a) through a run-local expectations copy.

    As at v0.40.5, the interim stamps (0.40.3-dynres-N) stay on the 0-40-2 pair, and payload_pin is what stops a
    b11963 build from passing there.
    """

    PROFILES = ("cuda-0-40-13", "mlx-cuda-0-40-13")
    PREDECESSOR = {"cuda-0-40-13": "cuda-0-40-5", "mlx-cuda-0-40-13": "mlx-cuda-0-40-5"}
    ADMIT = (
        "0.40.13-dynres-0-gabcdef0",    # a v0.40.13-dynres tag
        "0.40.13-dynres-3-g1234567",    # main past it
        "0.40.13-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.3-dynres-20-g81dda7d",        # the fold's interim build: cuda-0-40-2 claims it
        "0.40.5-dynres-0-gabcdef0",         # the v0.40.5 fold: cuda-0-40-5's
        "0.40.1-dynres-0-gabcdef0",         # 0.40.1 is not 0.40.13 with the 3 cut off
        "0.40.13-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.14-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.13 CUDA pair drifted: {pats}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p13, p5, p2 in (("cuda", "cuda-0-40-13", "cuda-0-40-5", "cuda-0-40-2"),
                                      ("mlx-cuda", "mlx-cuda-0-40-13", "mlx-cuda-0-40-5", "mlx-cuda-0-40-2")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.13-dynres-0-gabcdef0")[0], p13)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.5-dynres-0-gabcdef0")[0], p5)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.3-dynres-20-g81dda7d")[0], p2)

    def test_the_payload_pins(self):
        self.assertEqual(self.exp["profiles"]["cuda-0-40-13"]["llama_cpp_build"], "39febd2ad")
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["mlx_build"], "065ec4683cce3c4d3d1d846b4759ad59c13a4ffd")

    def test_ladders_equal_the_previous_payloads(self):
        """Measured, and byte-identical to the predecessors': a split is a finding, not a typo to align."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")
                self.assertEqual(new[arch]["measured_on"], "2026-11-03", f"{pid} {arch}")


class TestCudaProfilesForTheV0421Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on the CUDA host. The v0.40.21 fold (#523) moves llama.cpp b12734 -> b12973 and MLX
    fc344c98 -> 6a4891e5, so CUDA builds of the v0.40.21-dynres lineage get cuda-0-40-21 and mlx-cuda-0-40-21,
    measured on the fold image 0.40.19-dynres-8-g8649b83 (sm_120a) through a run-local expectations copy.

    The interim stamps (0.40.19-dynres-N) stay on the 0-40-19 pair, the rollback target's, and payload_pin is what
    stops a b12973 build from passing there.
    """

    PROFILES = ("cuda-0-40-21", "mlx-cuda-0-40-21")
    PREDECESSOR = {"cuda-0-40-21": "cuda-0-40-19", "mlx-cuda-0-40-21": "mlx-cuda-0-40-19"}
    ADMIT = (
        "0.40.21-dynres-0-gabcdef0",    # a v0.40.21-dynres tag
        "0.40.21-dynres-3-g1234567",    # main past it
        "0.40.21-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.19-dynres-8-g8649b83",        # the fold's interim build: cuda-0-40-19 claims it
        "0.40.19-dynres-0-gc59b254",        # production's v0.40.19-dynres
        "0.40.2-dynres-0-gabcdef0",         # 0.40.2 is not 0.40.21 with the 1 cut off
        "0.40.21-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.20-dynres-0-gabcdef0",        # an upstream release no fold of ours took: measure first
        "0.40.22-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.21 CUDA pair drifted: {pats}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p21, p19 in (("cuda", "cuda-0-40-21", "cuda-0-40-19"),
                                   ("mlx-cuda", "mlx-cuda-0-40-21", "mlx-cuda-0-40-19")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.21-dynres-0-gabcdef0")[0], p21)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.19-dynres-0-gc59b254")[0], p19)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.19-dynres-8-g8649b83")[0], p19)

    def test_the_payload_pins(self):
        self.assertEqual(self.exp["profiles"]["cuda-0-40-21"]["llama_cpp_build"], "59b716523")
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["mlx_build"], "6a4891e5bc7e26dbe992a552eeffc9f0e397e5e3")

    def test_the_poison_probe_has_its_own_entry(self):
        """A CUDA profile without one skips the qwen2.5vl probe: every CUDA canary from v0.40.2 to v0.40.19 did."""
        self.assertIn("cuda-0-40-21", self.exp["poison"])

    def test_ladders_equal_the_previous_payloads(self):
        """Measured, and byte-identical to the predecessors': a split is a finding, not a typo to align."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")
                self.assertEqual(new[arch]["measured_on"], "2026-12-06", f"{pid} {arch}")


class TestCudaProfilesForTheV0425Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on the CUDA host. The v0.40.25 fold (#540) moves llama.cpp b12973 -> b13494 and MLX
    6a4891e5 -> 30cf178b, so CUDA builds of the v0.40.25-dynres lineage get cuda-0-40-25 and mlx-cuda-0-40-25,
    measured on the fold image 0.40.21-dynres-10-ge7ba325 (sm_120a) through a run-local expectations copy.

    The interim stamps (0.40.21-dynres-N) stay on the 0-40-21 pair, the rollback target's, and payload_pin is what
    stops a b13494 build from passing there.
    """

    PROFILES = ("cuda-0-40-25", "mlx-cuda-0-40-25")
    PREDECESSOR = {"cuda-0-40-25": "cuda-0-40-21", "mlx-cuda-0-40-25": "mlx-cuda-0-40-21"}
    ADMIT = (
        "0.40.25-dynres-0-gabcdef0",    # a v0.40.25-dynres tag
        "0.40.25-dynres-3-g1234567",    # main past it
        "0.40.25-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.21-dynres-10-ge7ba325",       # the fold's interim build: cuda-0-40-21 claims it
        "0.40.21-dynres-7-g4d6951b",        # production on main past v0.40.21-dynres
        "0.40.2-dynres-0-gabcdef0",         # 0.40.2 is not 0.40.25 with the 5 cut off
        "0.40.25-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.23-dynres-0-gabcdef0",        # an upstream release no fold of ours took: measure first
        "0.40.26-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.25 CUDA pair drifted: {pats}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p25, p21 in (("cuda", "cuda-0-40-25", "cuda-0-40-21"),
                                   ("mlx-cuda", "mlx-cuda-0-40-25", "mlx-cuda-0-40-21")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.25-dynres-0-gabcdef0")[0], p25)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.21-dynres-7-g4d6951b")[0], p21)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.21-dynres-10-ge7ba325")[0], p21)

    def test_the_payload_pins(self):
        self.assertEqual(self.exp["profiles"]["cuda-0-40-25"]["llama_cpp_build"], "22089e2be")
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["mlx_build"], "30cf178bb981dfe50d6a24ac9def412f16c1bce2")

    def test_the_poison_probe_has_its_own_entry(self):
        """A CUDA profile without one skips the qwen2.5vl probe: every CUDA canary from v0.40.2 to v0.40.19 did."""
        self.assertIn("cuda-0-40-25", self.exp["poison"])

    def test_ladders_equal_the_previous_payloads(self):
        """Measured, and byte-identical to the predecessors': a split is a finding, not a typo to align."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")
                self.assertEqual(new[arch]["measured_on"], "2026-12-20", f"{pid} {arch}")

    def test_qwen35_sets_both_bounds_by_flag(self):
        """b13494 caps a Qwen-VL image at 2116 tokens unless --image-max-tokens is passed, so the fork passes both
        bounds and the load log marks both custom. A ["min"] row here fails payload_proof on a correct build."""
        self.assertEqual(self.exp["expect"]["cuda-0-40-21"]["qwen35"].get("custom_bounds"), ["min"])
        self.assertNotIn("custom_bounds", self.exp["expect"]["cuda-0-40-25"]["qwen35"])


class TestCudaProfilesForTheV0426Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on the CUDA host. The v0.40.26 fold (#549) moves llama.cpp b13494 -> b13665 and leaves MLX
    at 30cf178b. CUDA builds of the v0.40.26-dynres lineage get cuda-0-40-26 and mlx-cuda-0-40-26, measured on the fold
    image 0.40.25-dynres-8-gadcec04 (sm_120a) through a run-local expectations copy.

    The interim stamps (0.40.25-dynres-N) stay on the 0-40-25 pair, the rollback target's, and payload_pin is what
    stops a b13665 build from passing there.
    """

    PREDECESSOR = {"cuda-0-40-26": "cuda-0-40-25", "mlx-cuda-0-40-26": "mlx-cuda-0-40-25"}
    ADMIT = (
        "0.40.26-dynres-0-gabcdef0",    # a v0.40.26-dynres tag
        "0.40.26-dynres-3-g1234567",    # main past it
        "0.40.26-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.25-dynres-8-gadcec04",        # the fold's interim build: cuda-0-40-25 claims it
        "0.40.25-dynres-0-geaed741",        # the v0.40.25-dynres tag, production before this fold
        "0.40.2-dynres-0-gabcdef0",         # 0.40.2 is not 0.40.26 with the 6 cut off
        "0.40.26-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.27-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PREDECESSOR:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for new, old in self.PREDECESSOR.items():
            platform = self.exp["profiles"][new]["platform"]
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.26-dynres-0-gabcdef0")[0], new)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.25-dynres-0-geaed741")[0], old)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.25-dynres-8-gadcec04")[0], old)

    def test_the_payload_pins(self):
        self.assertEqual(self.exp["profiles"]["cuda-0-40-26"]["llama_cpp_build"], "868803eb5")
        for pid in self.PREDECESSOR:
            self.assertEqual(self.exp["profiles"][pid]["mlx_build"], "30cf178bb981dfe50d6a24ac9def412f16c1bce2")

    def test_the_poison_probe_has_its_own_entry(self):
        """A CUDA profile without one skips the qwen2.5vl probe: every CUDA canary from v0.40.2 to v0.40.19 did."""
        self.assertIn("cuda-0-40-26", self.exp["poison"])

    def test_rows_equal_the_previous_payloads(self):
        """Every row, not the ladders alone: they were copied without their comments, and nothing in them moved."""
        for new, old in self.PREDECESSOR.items():
            rows = {pid: {a: {k: v for k, v in row.items() if k != "measured_on"}
                          for a, row in self.exp["expect"][pid].items()} for pid in (new, old)}
            self.assertEqual(rows[new], rows[old], new)
            for arch, row in self.exp["expect"][new].items():
                self.assertEqual(row["measured_on"], "2026-12-29", f"{new} {arch}")


class TestMetalProfilesForTheV0421Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on Apple Silicon at the v0.40.21 fold (#523, the Metal leg #525): MLX 54a70511 ->
    6a4891e5 and llama.cpp b12177 -> b12973, so the v0.40.21-dynres lineage gets mlx-metal-0-40-21 and metal-0-40-21,
    measured on the fold's native build 0.40.19-dynres-7-g26a3229 through a run-local expectations copy.

    Apple Silicon skipped v0.40.19 and has no 0-40-19 profiles, so the interim stamps 0.40.19-dynres-N resolve to no
    Metal profile at all; production's 0.40.16-dynres build stays on the 0-40-16 pair, the rollback target's.
    """

    PROFILES = ("mlx-metal-0-40-21", "metal-0-40-21")
    PREDECESSOR = {"mlx-metal-0-40-21": "mlx-metal-0-40-16", "metal-0-40-21": "metal-0-40-16"}
    ADMIT = (
        "0.40.21-dynres-0-gabcdef0",    # a v0.40.21-dynres tag
        "0.40.21-dynres-3-g1234567",    # main past it
        "0.40.21-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.19-dynres-7-g26a3229",        # the fold's interim build, measured through a run-local copy
        "0.40.16-dynres-0-gd50a283",        # production's build: the 0-40-16 pair claims it
        "0.40.2-dynres-0-gabcdef0",         # 0.40.2 is not 0.40.21 with the 1 cut off
        "0.40.21-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.22-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.21 Metal pair drifted: {pats}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p21, p16 in (("mlx-metal", "mlx-metal-0-40-21", "mlx-metal-0-40-16"),
                                   ("metal", "metal-0-40-21", "metal-0-40-16")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.21-dynres-0-gabcdef0")[0], p21)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.16-dynres-0-gd50a283")[0], p16)

    def test_no_metal_profile_claims_the_interim_stamp(self):
        """The interim build has no Metal profile, so preflight on it needs a run-local copy, never a silent pass."""
        for pid, prof in self.exp["profiles"].items():
            if prof.get("platform") in ("mlx-metal", "metal"):
                self.assertNotRegex("0.40.19-dynres-7-g26a3229", re.compile(prof["version_pattern"]), pid)

    def test_the_payload_pins(self):
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["llama_cpp_build"], "59b716523")
        self.assertEqual(self.exp["profiles"]["mlx-metal-0-40-21"]["mlx_build"],
                         "6a4891e5bc7e26dbe992a552eeffc9f0e397e5e3")

    def test_ladders_equal_the_previous_payloads(self):
        """Re-measured on the fold's build, and byte-identical to 0-40-16's: a split is a finding, not a typo."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            self.assertEqual(self.exp["profiles"][pid]["arches"], self.exp["profiles"][self.PREDECESSOR[pid]]["arches"])
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")
                self.assertEqual(new[arch]["measured_on"], "2026-12-05", f"{pid} {arch}")


class TestMetalProfilesForTheV0425Fold(unittest.TestCase):
    """ADR 0011, ADR 0032 and ADR 0051 on Apple Silicon at the v0.40.25 fold (#540, the Metal leg #541): MLX 6a4891e5
    -> 30cf178b with the carried Metal patch, and llama.cpp b12973 -> b13494, so the v0.40.25-dynres lineage gets
    mlx-metal-0-40-25 and metal-0-40-25, measured on the carried fold build 0.40.21-dynres-18-g4c27407 through a
    run-local expectations copy.

    The interim stamps (0.40.21-dynres-N) stay on the 0-40-21 pair, the rollback target's: payload_pin stops a b13494
    build there, and mlx_payload_pin a carried one, since 0-40-21 was measured without the carry.
    """

    PROFILES = ("mlx-metal-0-40-25", "metal-0-40-25")
    PREDECESSOR = {"mlx-metal-0-40-25": "mlx-metal-0-40-21", "metal-0-40-25": "metal-0-40-21"}
    MOVED = {("metal-0-40-25", "qwen35"): {"custom_bounds"}, ("metal-0-40-25", "muse-glimmer"): {"custom_bounds"}}
    ADMIT = (
        "0.40.25-dynres-0-gabcdef0",    # a v0.40.25-dynres tag
        "0.40.25-dynres-3-g1234567",    # main past it
        "0.40.25-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.21-dynres-18-g4c27407",       # the carried fold build, measured through a run-local copy
        "0.40.21-dynres-0-g3f465c2",        # production's build: the 0-40-21 pair claims it
        "0.40.2-dynres-0-gabcdef0",         # 0.40.2 is not 0.40.25 with the 5 cut off
        "0.40.25-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.23-dynres-0-gabcdef0",        # an upstream release no fold of ours took: measure first
        "0.40.26-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_cudas_pattern(self):
        """One fold, one lineage: the Metal pair admits exactly what the CUDA pair does."""
        pats = {pid: self.exp["profiles"][pid]["version_pattern"]
                for pid in self.PROFILES + ("cuda-0-40-25", "mlx-cuda-0-40-25")}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.25 pairs drifted: {pats}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p25, p21 in (("mlx-metal", "mlx-metal-0-40-25", "mlx-metal-0-40-21"),
                                   ("metal", "metal-0-40-25", "metal-0-40-21")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.25-dynres-0-gabcdef0")[0], p25)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.21-dynres-0-g3f465c2")[0], p21)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.21-dynres-18-g4c27407")[0], p21)

    def test_the_payload_pins(self):
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["llama_cpp_build"], "22089e2be")
        self.assertEqual(self.exp["profiles"]["mlx-metal-0-40-25"]["mlx_build"],
                         "30cf178bb981dfe50d6a24ac9def412f16c1bce2")

    def test_the_mlx_profile_names_the_carry_it_was_measured_with(self):
        """ADR 0051: the build stamped MLX 0.32.5-108-g30cf178-carry.2f2e2132. Without mlx_carry, mlx_payload_pin
        fails the carried build; the GGUF profile has no MLX payload to pin, and 0-40-21 was measured uncarried."""
        self.assertEqual(self.exp["profiles"]["mlx-metal-0-40-25"].get("mlx_carry"), "2f2e2132")
        self.assertNotIn("mlx_carry", self.exp["profiles"]["metal-0-40-25"])
        self.assertNotIn("mlx_carry", self.exp["profiles"]["mlx-metal-0-40-21"])

    def test_every_row_equals_the_previous_payloads_but_the_moved_bounds(self):
        """Whole rows, think_format and aspect_ladder included: a split is a finding, not a typo. Every ladder was
        re-measured on the carried fold build. The GGUF rows' budgets and pixel limits were too, from the load log; the
        MLX rows' are carried (budgets_observed = false). Only MOVED may differ; test_the_bounds_b13494_moved pins it."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["measured_on"], "2026-12-21", f"{pid} {arch}")
                differ = {k for k in new[arch].keys() | old[arch].keys() if new[arch].get(k) != old[arch].get(k)}
                self.assertEqual(differ - {"measured_on"}, self.MOVED.get((pid, arch), set()), f"{pid} {arch}")

    def test_the_profiles_differ_from_the_previous_only_in_their_pins(self):
        """arches, patchset, expect_metal_tensor_api and the rest carry over. Losing expect_metal_tensor_api would turn
        the three metal_tensor checks into skips, and the run would still pass."""
        for pid, pins in (("mlx-metal-0-40-25", {"mlx_build", "mlx_carry"}), ("metal-0-40-25", set())):
            new, old = self.exp["profiles"][pid], self.exp["profiles"][self.PREDECESSOR[pid]]
            differ = {k for k in new.keys() | old.keys() if new.get(k) != old.get(k)}
            self.assertEqual(differ, {"version_pattern", "llama_cpp_build", "notes"} | pins, pid)

    def test_the_bounds_b13494_moved(self):
        """Read from the stage's load log: b13494 lowers Qwen-VL's default cap to 2116 and muse-glimmer's to 1024, so
        the fork passes --image-max-tokens for both. qwen35 already passed its min, so both of its bounds are flags
        now (no custom_bounds line); muse-glimmer gets no floor, so only its max is."""
        g21, g25 = self.exp["expect"]["metal-0-40-21"], self.exp["expect"]["metal-0-40-25"]
        self.assertEqual(g21["qwen35"].get("custom_bounds"), ["min"])
        self.assertNotIn("custom_bounds", g25["qwen35"])
        self.assertEqual(g21["muse-glimmer"].get("custom_bounds"), [])
        self.assertEqual(g25["muse-glimmer"].get("custom_bounds"), ["max"])


class TestMetalProfilesForTheV0416Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on Apple Silicon at the v0.40.16 fold (#508): MLX 065ec468 -> 54a70511 and llama.cpp
    b11963 -> b12177, so the v0.40.16-dynres lineage gets mlx-metal-0-40-16 and metal-0-40-16, measured on the fold
    head's native build through a run-local expectations copy (the interim stamp 0.40.13-dynres-N is 0-40-13's).
    """

    PROFILES = ("mlx-metal-0-40-16", "metal-0-40-16")
    PREDECESSOR = {"mlx-metal-0-40-16": "mlx-metal-0-40-13", "metal-0-40-16": "metal-0-40-13"}
    ADMIT = (
        "0.40.16-dynres-0-gabcdef0",    # a v0.40.16-dynres tag
        "0.40.16-dynres-3-g1234567",    # main past it
        "0.40.16-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.13-dynres-11-gdbbdc0f",       # the fold's interim build: the 0-40-13 pair claims it
        "0.40.13-dynres-0-g85d6368",        # v0.40.13-dynres, production's build
        "0.40.1-dynres-0-gabcdef0",         # 0.40.1 is not 0.40.16 with the 6 cut off
        "0.40.16-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.17-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p16, p13 in (("mlx-metal", "mlx-metal-0-40-16", "mlx-metal-0-40-13"),
                                   ("metal", "metal-0-40-16", "metal-0-40-13")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.16-dynres-0-gabcdef0")[0], p16)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.13-dynres-0-g85d6368")[0], p13)

    def test_the_payload_pins(self):
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["llama_cpp_build"], "6c01da627")
            self.assertNotIn("908", self.exp["profiles"][pid]["patchset"], f"{pid}: 908 is retired (#505)")
        self.assertEqual(self.exp["profiles"]["mlx-metal-0-40-16"]["mlx_build"],
                         "54a70511f4ea151378d03b657a4fdd823386ea38")

    def test_ladders_equal_the_previous_payloads(self):
        """Re-measured on the fold head, and byte-identical to 0-40-13's: a split is a finding, not a typo."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")
                self.assertEqual(new[arch]["measured_on"], "2026-11-14", f"{pid} {arch}")


class TestMetalProfilesForTheV0413Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on Apple Silicon. The v0.40.13 fold moves MLX a59cc231 -> 065ec468 and llama.cpp
    b11351 -> b11963 on Metal (through v0.40.5's pins, which Apple Silicon never served: no Metal -0-40-5 pair), so
    the tag's lineage gets mlx-metal-0-40-13 and metal-0-40-13, measured on its native build (#507).

    The 0-40-2 pair keeps 0.40.2/0.40.3 stamps; 0.40.5 stamps resolve to no Metal profile at all, by design.
    """

    PROFILES = ("mlx-metal-0-40-13", "metal-0-40-13")
    PREDECESSOR = {"mlx-metal-0-40-13": "mlx-metal-0-40-2", "metal-0-40-13": "metal-0-40-2"}
    NEW_ROWS = {"metal-0-40-13": {"gemma4", "qwen35"}}   # new Metal GGUF rows: no predecessor to equal
    ADMIT = (
        "0.40.13-dynres-0-g85d6368",    # the tag, measured here
        "0.40.13-dynres-3-g1234567",    # main past it
        "0.40.13-dynres.1-0-gabcdef0",  # a point tag (ADR 0032)
    )
    REJECT = (
        "0.40.2-dynres.1-17-g75c6d35",      # production's outgoing build: the 0-40-2 pair's
        "0.40.5-dynres-0-gabcdef0",         # the v0.40.5 fold: no Metal profile
        "0.40.1-dynres-0-gabcdef0",         # 0.40.1 is not 0.40.13 with the 3 cut off
        "0.40.13-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.14-dynres-0-gabcdef0",        # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid in self.PROFILES:
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in self.ADMIT:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            for stamp in self.REJECT:
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_pair_shares_one_pattern(self):
        pats = {pid: self.exp["profiles"][pid]["version_pattern"] for pid in self.PROFILES}
        self.assertEqual(len(set(pats.values())), 1, f"the 0.40.13 Metal pair drifted: {pats}")

    def test_the_resolver_picks_each_folds_pair(self):
        import preflight
        for platform, p13, p2 in (("mlx-metal", "mlx-metal-0-40-13", "mlx-metal-0-40-2"),
                                  ("metal", "metal-0-40-13", "metal-0-40-2")):
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.13-dynres-0-g85d6368")[0], p13)
            self.assertEqual(preflight.resolve_profile(self.exp, platform, "0.40.2-dynres.1-17-g75c6d35")[0], p2)

    def test_the_payload_pins(self):
        for pid in self.PROFILES:
            self.assertEqual(self.exp["profiles"][pid]["llama_cpp_build"], "39febd2ad")
        self.assertEqual(self.exp["profiles"]["mlx-metal-0-40-13"]["mlx_build"],
                         "065ec4683cce3c4d3d1d846b4759ad59c13a4ffd")

    def test_ladders_equal_the_previous_payloads(self):
        """Re-measured on the tag, and byte-identical to 0-40-2's: a split is a finding, not a typo to align."""
        for pid in self.PROFILES:
            new, old = self.exp["expect"][pid], self.exp["expect"][self.PREDECESSOR[pid]]
            fresh = self.NEW_ROWS.get(pid, set())
            self.assertEqual(sorted(set(new) - fresh), sorted(old), pid)
            for arch in new:
                self.assertEqual(new[arch]["measured_on"], "2026-11-08", f"{pid} {arch}")
                if arch not in fresh:
                    self.assertEqual(new[arch]["ladder"], old[arch]["ladder"], f"{pid} {arch}")

    def test_the_new_gguf_rows_equal_the_cuda_hosts(self):
        """llama.cpp sizes an image the same on every backend: Metal's new GGUF rows equal cuda-0-40-13's."""
        for arch in self.NEW_ROWS["metal-0-40-13"]:
            m, c = self.exp["expect"]["metal-0-40-13"][arch], self.exp["expect"]["cuda-0-40-13"][arch]
            for k in ("model", "ladder", "budget_min_tokens", "budget_max_tokens", "patch_stride"):
                self.assertEqual(m[k], c[k], f"{arch} {k}")


class TestRocm7ProfilesForTheV0405AndV0413Folds(unittest.TestCase):
    """ADR 0011 and ADR 0032 on gfx1151. The v0.40.5 fold (#498) moves llama.cpp b11351 -> b11669, the v0.40.13
    fold (#501) moves it on to b11963, the v0.40.16 fold (#508) to b12177, the v0.40.19 fold (#517) to b12734, the
    v0.40.21 fold (#523) to b12973, the v0.40.25 fold (#540) to b13494 and the v0.40.26 fold (#549) to b13665, so each
    lineage gets its own profile: rocm7-0-40-5 (measured on 0.40.3-dynres-17-g3a80cc3), rocm7-0-40-13
    (0.40.3-dynres-21-g833a5d2), rocm7-0-40-16 (0.40.13-dynres-8-ga774f7a), rocm7-0-40-19 (0.40.16-dynres-7-gf63bedd),
    rocm7-0-40-21 (0.40.19-dynres-5-g163369c), rocm7-0-40-25 (0.40.21-dynres-13-g23af686) and rocm7-0-40-26
    (0.40.25-dynres-8-gadcec04), all through run-local expectations copies.

    The folds' interim stamps (0.40.3-dynres-N) cannot be told from v0.40.3 builds by version alone, so rocm7-0-40-2
    keeps them; payload_pin is what stops a newer payload from passing there. The CUDA host's sibling is
    TestCudaProfilesForTheV0405Fold.
    """

    PIN = {"rocm7-0-40-5": "620d2225c", "rocm7-0-40-13": "39febd2ad", "rocm7-0-40-16": "6c01da627",
           "rocm7-0-40-19": "52f6e0247", "rocm7-0-40-21": "59b716523", "rocm7-0-40-25": "22089e2be",
           "rocm7-0-40-26": "868803eb5"}
    PREDECESSOR = {"rocm7-0-40-5": "rocm7-0-40-2", "rocm7-0-40-13": "rocm7-0-40-5", "rocm7-0-40-16": "rocm7-0-40-13",
                   "rocm7-0-40-19": "rocm7-0-40-16", "rocm7-0-40-21": "rocm7-0-40-19", "rocm7-0-40-25": "rocm7-0-40-21",
                   "rocm7-0-40-26": "rocm7-0-40-25"}
    MEASURED_ON = {"rocm7-0-40-5": "2026-11-03", "rocm7-0-40-13": "2026-11-03", "rocm7-0-40-16": "2026-11-14",
                   "rocm7-0-40-19": "2026-12-02", "rocm7-0-40-21": "2026-12-05", "rocm7-0-40-25": "2026-12-20",
                   "rocm7-0-40-26": "2026-12-29"}
    ADMIT = {
        "rocm7-0-40-5": ("0.40.5-dynres-0-gabcdef0", "0.40.5-dynres-3-g1234567", "0.40.5-dynres.1-0-gabcdef0"),
        "rocm7-0-40-13": ("0.40.13-dynres-0-gabcdef0", "0.40.13-dynres-3-g1234567", "0.40.13-dynres.1-0-gabcdef0"),
        "rocm7-0-40-16": ("0.40.16-dynres-0-gabcdef0", "0.40.16-dynres-3-g1234567", "0.40.16-dynres.1-0-gabcdef0"),
        "rocm7-0-40-19": ("0.40.19-dynres-0-gabcdef0", "0.40.19-dynres-3-g1234567", "0.40.19-dynres.1-0-gabcdef0"),
        "rocm7-0-40-21": ("0.40.21-dynres-0-gabcdef0", "0.40.21-dynres-3-g1234567", "0.40.21-dynres.1-0-gabcdef0"),
        "rocm7-0-40-25": ("0.40.25-dynres-0-gabcdef0", "0.40.25-dynres-3-g1234567", "0.40.25-dynres.1-0-gabcdef0"),
        "rocm7-0-40-26": ("0.40.26-dynres-0-gabcdef0", "0.40.26-dynres-3-g1234567", "0.40.26-dynres.1-0-gabcdef0"),
    }
    REJECT = (
        "0.40.3-dynres-17-g3a80cc3",       # the v0.40.5 fold's interim build: rocm7-0-40-2 claims it
        "0.40.3-dynres-21-g833a5d2",       # the v0.40.13 fold's interim build: the same
        "0.40.2-dynres.1-6-g9f3baaf",      # production on the v0.40.3 fold: the b11351 payload
        "0.40.5-dynres-0-gabcdef0-dirty",  # a dirty tree describes nothing
        "0.40.14-dynres-0-gabcdef0",       # an upstream release no fold of ours took: measure first
        "0.40.17-dynres-0-gabcdef0",       # an upstream release no fold of ours took: measure first
        "0.40.20-dynres-0-gabcdef0",       # an upstream release no fold of ours took: measure first
        "0.40.22-dynres-0-gabcdef0",       # an upstream release no fold of ours took: measure first
        "0.40.24-dynres-0-gabcdef0",       # an upstream release no fold of ours took: measure first
        "0.40.27-dynres-0-gabcdef0",       # the next upstream release: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        for pid, admit in self.ADMIT.items():
            pat = re.compile(self.exp["profiles"][pid]["version_pattern"])
            for stamp in admit:
                self.assertRegex(stamp, pat, f"{pid} must admit {stamp}")
            others = [s for p, a in self.ADMIT.items() if p != pid for s in a]
            for stamp in self.REJECT + tuple(others):
                self.assertNotRegex(stamp, pat, f"{pid} must reject {stamp}")

    def test_the_resolver_picks_these_profiles_and_keeps_interim_stamps_on_0402(self):
        import preflight
        for pid, admit in self.ADMIT.items():
            self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", admit[0])[0], pid)
        for stamp in ("0.40.3-dynres-17-g3a80cc3", "0.40.3-dynres-21-g833a5d2", "0.40.2-dynres.1-6-g9f3baaf"):
            self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", stamp)[0], "rocm7-0-40-2", stamp)
        # the v0.40.16 fold's interim stamp sits on the v0.40.13 lineage, so rocm7-0-40-13 keeps it
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.40.13-dynres-8-ga774f7a")[0], "rocm7-0-40-13")
        # and the v0.40.19 fold's on the v0.40.16 lineage, so rocm7-0-40-16 keeps it (its pin rejects b12734)
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.40.16-dynres-7-gf63bedd")[0], "rocm7-0-40-16")
        # and the v0.40.21 fold's on the v0.40.19 lineage, so rocm7-0-40-19 keeps it (its pin rejects b12973)
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.40.19-dynres-5-g163369c")[0], "rocm7-0-40-19")
        # and the v0.40.25 fold's on the v0.40.21 lineage, so rocm7-0-40-21 keeps it (its pin rejects b13494)
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.40.21-dynres-13-g23af686")[0], "rocm7-0-40-21")
        # and the v0.40.26 fold's on the v0.40.25 lineage, so rocm7-0-40-25 keeps it (its pin rejects b13665)
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.40.25-dynres-8-gadcec04")[0], "rocm7-0-40-25")

    def test_the_payload_pins(self):
        for pid, pin in self.PIN.items():
            self.assertEqual(self.exp["profiles"][pid]["llama_cpp_build"], pin, pid)
            self.assertEqual(self.exp["profiles"][pid]["toolchain_build"], "rocm-7.2.4", pid)

    def test_nemotron_keeps_no_custom_bounds(self):
        for pid in self.PIN:
            self.assertNotIn("custom_bounds", self.exp["expect"][pid]["nemotron_h_omni"], pid)

    def test_qwen35_sets_both_bounds_since_the_v0_40_25_fold(self):
        """The fork passes --image-max-tokens for the Qwen family since b13494. With the older row, payload_proof finds
        no matching load on a correct build (seen 2026-12-20); without a custom_bounds line it requires both flags."""
        for pid in self.PIN:
            row = self.exp["expect"][pid]["qwen35"]
            if pid in ("rocm7-0-40-25", "rocm7-0-40-26"):
                self.assertNotIn("custom_bounds", row, pid)
            else:
                self.assertEqual(row["custom_bounds"], ["min"], pid)
            self.assertEqual((row["image_min_pixels"], row["image_max_pixels"]), (1048576, 4194304), pid)

    def test_rows_equal_the_previous_payloads(self):
        """Measured, and byte-identical to the predecessors': a split is a finding, not a typo to align."""
        for pid, prev in self.PREDECESSOR.items():
            new, old = self.exp["expect"][pid], self.exp["expect"][prev]
            self.assertEqual(sorted(new), sorted(old), pid)
            for arch in new:
                for key in ("ladder", "aspect_ladder", "budget_min_tokens", "budget_max_tokens", "scaling"):
                    self.assertEqual(new[arch][key], old[arch][key], f"{pid} {arch} {key}")
                self.assertEqual(new[arch]["measured_on"], self.MEASURED_ON[pid], f"{pid} {arch}")
            self.assertEqual(self.exp["quality"][pid], self.exp["quality"][prev], pid)
            self.assertEqual(self.exp["poison"][pid]["model"], self.exp["poison"][prev]["model"], pid)


class TestRocm7ProfileForTheV0402Fold(unittest.TestCase):
    """ADR 0011 and ADR 0032 on gfx1151. The v0.40.2 fold (#460) moves llama.cpp b11081 -> b11351, so its builds get
    their own profile, rocm7-0-40-2, measured on 0.40.2-dynres-1-g9e80e78 (the tag plus #475, which ROCm needs to
    build). The pattern admits the tag's lineage and the point tag v0.40.2-dynres.N that ADR 0032 cuts for a release
    build that is not the fold commit. rocm7-0-34-4-dynres must keep 0.35.0 and refuse 0.40.2.

    nemotron's row keeps rocm7-0-34-4-dynres's custom bounds (no custom_bounds line). On the converted child the
    build launched none (#480); a `custom_bounds = []` row would have passed payload_proof on that regression.
    """

    PROFILE = "rocm7-0-40-2"
    ADMIT = (
        "0.40.2-dynres-0-g5623192",    # the tag's stamp
        "0.40.2-dynres-1-g9e80e78",    # the measured build: the tag plus #475
        "0.40.2-dynres.1-0-gabcdef0",  # the point tag ADR 0032 cuts for the release build
        "0.40.2-dynres.1-5-gfd14dc6",  # the v0.40.3 fold's interim build
        "0.40.3-dynres-0-gabcdef0",    # the v0.40.3 fold: Go-only, the same payload (ADR 0032)
    )
    REJECT = (
        "0.35.0-dynres-0-g043f441",        # production's payload: rocm7-0-34-4-dynres
        "0.40.2-dynres-0-g5623192-dirty",  # a dirty tree describes nothing
        "0.40.4-dynres-0-gabcdef0",        # v0.40.4 moves llama.cpp to b11521: measure first
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_pattern(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertRegex(stamp, pat, f"{self.PROFILE} must admit {stamp}")
        for stamp in self.REJECT:
            self.assertNotRegex(stamp, pat, f"{self.PROFILE} must reject {stamp}")

    def test_the_resolver_picks_this_profile_and_keeps_0350_on_its_own(self):
        import preflight
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.40.2-dynres-1-g9e80e78")[0], self.PROFILE)
        self.assertEqual(preflight.resolve_profile(self.exp, "rocm7", "0.35.0-dynres-0-g043f441")[0],
                         "rocm7-0-34-4-dynres")

    def test_the_payload_pin_is_b11351(self):
        self.assertEqual(self.exp["profiles"][self.PROFILE]["llama_cpp_build"], "631109b34")

    def test_ladders_equal_the_previous_payloads(self):
        """Measured, and byte-identical to rocm7-0-34-4-dynres's: a split is a finding, not a typo to align."""
        new, old = self.exp["expect"][self.PROFILE], self.exp["expect"]["rocm7-0-34-4-dynres"]
        for arch in self.exp["profiles"][self.PROFILE]["arches"]:
            for key in ("ladder", "aspect_ladder", "budget_min_tokens", "budget_max_tokens", "patch_stride"):
                self.assertEqual(new[arch][key], old[arch][key], f"{arch}.{key}")

    def test_nemotron_keeps_the_custom_bounds_the_fork_launches(self):
        """#480: an empty custom_bounds would encode the converted child's missing flags as correct."""
        self.assertNotIn("custom_bounds", self.exp["expect"][self.PROFILE]["nemotron_h_omni"])
        self.assertEqual(self.exp["expect"][self.PROFILE]["nemotron_h_omni"],
                         {**self.exp["expect"]["rocm7-0-34-4-dynres"]["nemotron_h_omni"],
                          "measured_on": "2026-10-13"})

class TestMlxMetalProfileAdmitsTheV0350Fold(unittest.TestCase):
    """ADR 0032 on Apple Silicon. The v0.35.0 fold (#427) moves no native input: MLX stays 59d600b5 and
    llama.cpp b11081. So its builds share mlx-metal-0-34-4, and the pattern widens to 0.35.0, as
    rocm7-0-34-4-dynres's did. The Metal release build is a Go-only build at the tag, served on production's payload.

    The profile must keep admitting production's build and admit the fold's builds, interim and tagged. It must
    keep refusing 0.35.1, whose rc0 moves MLX to 64ea011c and llama.cpp to b11232: that payload needs its own profile.
    """

    PROFILE = "mlx-metal-0-34-4"
    ADMIT = (
        "0.34.4-dynres-0-gb43ee8e",    # production's build
        "0.34.4-dynres-41-gfedbe05",   # the v0.35.0 fold's interim build
        "0.35.0-dynres-0-g043f441",    # the fold's tag stamp: the Metal release build
        "0.35.0-dynres-3-gabcdef0",    # a build after that tag
    )
    REJECT = (
        "0.35.1-dynres-0-gabcdef0",        # the next fold moves MLX and llama.cpp: a new profile
        "0.34.2-dynres-0-gf67b1ae",        # a previous payload
        "0.35.0-dynres-0-g043f441-dirty",  # a dirty tree describes nothing
        "0.35.0-dynres.1-0-g043f441",      # a point tag is a new deploy: widen deliberately
        "0.35.0-maxusai-043f441a",         # the native stamp ADR 0032 retired
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_profile_admits_production_and_the_v0350_fold(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertRegex(stamp, pat, f"{self.PROFILE} must admit {stamp}")

    def test_profile_refuses_the_next_fold_and_other_payloads(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.REJECT:
            self.assertNotRegex(stamp, pat, f"{self.PROFILE} must reject {stamp}")

    def test_the_fold_tag_stamp_resolves_to_this_profile_through_preflight(self):
        """Through the resolver the gate uses, so no other mlx-metal profile claims the stamp first."""
        import preflight
        pid, _ = preflight.resolve_profile(self.exp, "mlx-metal", "0.35.0-dynres-0-g043f441")
        self.assertEqual(pid, self.PROFILE)

    def test_the_patchset_stays_empty(self):
        """llama.cpp's compat patches, 805 included, do not apply to MLX."""
        self.assertEqual(self.exp["profiles"][self.PROFILE]["patchset"], [])


class TestMlxMetalProfileForTheV0402Fold(unittest.TestCase):
    """ADR 0011 on Apple Silicon. The v0.40.2 fold (#460) moves BOTH native inputs: MLX 59d600b5 -> a59cc231 and
    llama.cpp b11081 -> b11351. So it gets its own profile, mlx-metal-0-40-2, rather than a widened 0-34-4.

    The new profile admits the v0.40.2-dynres tag's lineage and its .N point tags (v0.40.2-dynres.1 moves Go only on
    Metal; its one native change is in ggml-cuda), and nothing else. 0-34-4 keeps production's 0.35.0 build and must not
    admit 0.40.2: that payload is not its own. The fold's interim builds stamp 0.35.0-dynres-N, which 0-34-4 admits and
    whose pins they fail; they were validated with a campaign copy of this file, not by widening either pattern.
    """

    PROFILE = "mlx-metal-0-40-2"
    ADMIT = (
        "0.40.2-dynres-0-gabcdef0",    # the fold's tag stamp
        "0.40.2-dynres-5-g0123456",    # a build after that tag
        "0.40.2-dynres.1-0-gabcdef0",  # the v0.40.2-dynres.1 point tag (Go-only on Metal)
        "0.40.2-dynres.1-6-g9f3baaf",  # the v0.40.3 fold's head, measured here (#488)
        "0.40.3-dynres-0-gabcdef0",    # the v0.40.3 fold: Go-only, the same payload (ADR 0032)
    )
    REJECT = (
        "0.40.4-dynres-0-gabcdef0",          # v0.40.4 moves llama.cpp to b11521: measure first
        "0.35.0-dynres-0-g043f441",          # production's build: mlx-metal-0-34-4's
        "0.35.0-dynres-27-g948ef3a",         # the fold's interim stamp: not admitted by widening
        "0.40.1-dynres-0-gabcdef0",          # an upstream release this fold passed through
        "0.40.2-dynres-0-gabcdef0-dirty",    # a dirty tree describes nothing
        "0.40.2-dynres.1-0-gabcdef0-dirty",  # nor does a dirty point-tag tree
    )

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_profile_admits_the_v0402_lineage(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertRegex(stamp, pat, f"{self.PROFILE} must admit {stamp}")

    def test_profile_refuses_other_payloads_and_the_interim_stamp(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.REJECT:
            self.assertNotRegex(stamp, pat, f"{self.PROFILE} must reject {stamp}")

    def test_the_previous_profile_does_not_claim_v0402(self):
        pat = re.compile(self.exp["profiles"]["mlx-metal-0-34-4"]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertNotRegex(stamp, pat, f"mlx-metal-0-34-4 must not admit {stamp}")

    def test_the_tag_stamp_resolves_to_this_profile_through_preflight(self):
        import preflight
        for stamp in ("0.40.2-dynres-0-gabcdef0", "0.40.2-dynres.1-0-gabcdef0"):
            pid, _ = preflight.resolve_profile(self.exp, "mlx-metal", stamp)
            self.assertEqual(pid, self.PROFILE, stamp)

    def test_the_pins_name_the_fold_payload(self):
        prof = self.exp["profiles"][self.PROFILE]
        self.assertEqual(prof["mlx_build"], "a59cc23190f1e26fabcba8693607bb4c34b2ac2b")
        self.assertEqual(prof["llama_cpp_build"], "631109b34")
        self.assertEqual(prof["patchset"], [])


class TestMetalProfileForTheV0402Fold(unittest.TestCase):
    """The llama.cpp half of Apple Silicon on the v0.40.2 payload. Before metal-0-40-2, `--platform metal` exited 2
    on production's 0.40.2-dynres build while mlx-metal-0-40-2 resolved: one binary, two stacks, one gated. The GGUF
    profile admits the same lineage as its MLX sibling and pins the same llama.cpp payload, and lists only the arch
    measured on it (muse-glimmer, #463)."""

    PROFILE = "metal-0-40-2"
    ADMIT = ("0.40.2-dynres-0-g5623192", "0.40.2-dynres-5-g0123456",
             "0.40.2-dynres.1-0-g3960244",  # the point tag, as mlx-metal-0-40-2 admits it (#486)
             "0.40.3-dynres-0-gabcdef0")    # the Go-only v0.40.3 fold (#488)
    REJECT = ("0.35.0-dynres-0-g043f441", "0.32.14-maxusai-abcdef0", "0.40.2-dynres-0-gabcdef0-dirty",
              "0.40.2-dynres.1-0-gabcdef0-dirty", "0.40.4-dynres-0-gabcdef0")

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_profile_admits_the_v0402_lineage_and_nothing_else(self):
        pat = re.compile(self.exp["profiles"][self.PROFILE]["version_pattern"])
        for stamp in self.ADMIT:
            self.assertRegex(stamp, pat, f"{self.PROFILE} must admit {stamp}")
        for stamp in self.REJECT:
            self.assertNotRegex(stamp, pat, f"{self.PROFILE} must reject {stamp}")

    def test_the_tag_stamp_resolves_to_this_profile_on_the_metal_platform(self):
        import preflight
        pid, _ = preflight.resolve_profile(self.exp, "metal", "0.40.2-dynres-0-g5623192")
        self.assertEqual(pid, self.PROFILE)

    def test_it_pins_the_payload_its_mlx_sibling_pins(self):
        mine, mlx = self.exp["profiles"][self.PROFILE], self.exp["profiles"]["mlx-metal-0-40-2"]
        self.assertEqual(mine["llama_cpp_build"], mlx["llama_cpp_build"])
        self.assertEqual(mine["version_pattern"], mlx["version_pattern"])

    def test_glimmer_measures_the_same_on_both_runners(self):
        # One sizing algorithm on both paths (mlxrunner/model/glimmer/media.go and llama.cpp's muse-glimmer
        # projector): if a payload move ever splits these rows, that is a finding, not a typo to align.
        gguf = self.exp["expect"][self.PROFILE]["muse-glimmer"]
        mlx = self.exp["expect"]["mlx-metal-0-40-2"]["muse-glimmer"]
        for key in ("ladder", "patch_stride", "budget_min_tokens", "budget_max_tokens"):
            self.assertEqual(gguf[key], mlx[key], key)


class TestReleaseMatrixTensorColumn(unittest.TestCase):
    """A gate nothing renders is a gate nobody reads. release_matrix.py is the
    fold's headline artifact, and a check absent from GROUPS is simply not in
    it — the quiet version of the false green TestReleaseMatrixColumns exists
    to forbid.
    """

    COLUMN = "M5 tensor path"

    def render(self, results, platform):
        return TestReleaseMatrixColumns.render(
            TestReleaseMatrixColumns(), results, platform=platform,
            version="0.34.1-dynres-0-gsynthet")

    @staticmethod
    def rec(check, status, summary="synthetic"):
        return {"check": check, "arch": None, "status": status, "summary": summary}

    BASE = [{"check": "version", "arch": None, "status": PASS, "summary": "s"},
            {"check": "token_ladder", "arch": "gemma4", "status": PASS, "summary": "s"}]

    def test_a_healthy_metal_host_reads_green(self):
        row = self.render(self.BASE + [
            self.rec("metal_tensor_host", PASS),
            self.rec("metal_tensor_payload", PASS),
            self.rec("metal_tensor_runtime", PASS)], "mlx-metal")
        self.assertEqual(row[self.COLUMN], "green")

    def test_a_lost_tensor_path_is_not_green(self):
        """The whole point of rendering it: 2.14x of prefill, gone, with every
        other column legitimately green beside it."""
        row = self.render(self.BASE + [
            self.rec("metal_tensor_host", PASS),
            self.rec("metal_tensor_payload", PASS),
            self.rec("metal_tensor_runtime", FAIL,
                     summary="this server disabled the Metal tensor API")], "mlx-metal")
        self.assertEqual(row[self.COLUMN], "**FAIL**")
        self.assertEqual(row["Image size ladder"], "green")

    def test_a_surface_with_no_metal_reads_n_a_not_a_gap(self):
        """cuda cannot have this path. N/A is neutral; a plain skip would read
        as coverage this surface owes and does not."""
        row = self.render(self.BASE + [
            self.rec("metal_tensor_host", SKIP, summary="does not apply on cuda"),
            self.rec("metal_tensor_payload", SKIP, summary="does not apply on cuda"),
            self.rec("metal_tensor_runtime", SKIP, summary="does not apply on cuda")],
            "cuda")
        self.assertEqual(row[self.COLUMN], "n/a")
        self.assertEqual(row["Image size ladder"], "green")

    def test_an_older_run_reads_not_run_rather_than_green(self):
        """Every run recorded before this gate existed carries none of the three."""
        row = self.render(self.BASE, "mlx-metal")
        self.assertEqual(row[self.COLUMN], "not run")


class TestReleaseMatrixEquivalentStamps(unittest.TestCase):
    """A release matrix filters runs by version prefix, and ADR 0032 records
    equivalent stamps of one build. For the v0.34.1 fold the CUDA run stamps
    0.34.1-dynres-0-g8a7ba94 and the Metal run 0.34.0-maxusai-8a7ba949, so a
    single `--version 0.34.1-dynres` rendered the Metal row "not run" for a
    surface with a PASS on record. `--version` is repeatable: each names a
    stamp prefix of the release, and a run matching any of them counts.
    """

    CUDA = ("cuda", "0.34.1-dynres-0-g8a7ba94")
    METAL = ("mlx-metal", "0.34.0-maxusai-8a7ba949")

    def rows(self, versions):
        """{surface: measured-on cell} for two synthetic PASS runs."""
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for platform, version in (self.CUDA, self.METAL):
                run = {"meta": {"platform": platform, "version": version,
                                "started_utc": "20260919T000000"},
                       "results": [{"check": "think_format", "status": "PASS"}]}
                path = os.path.join(tmp, f"{platform}.json")
                with open(path, "w") as fh:
                    json.dump(run, fh)
                paths.append(path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                release_matrix.main(paths, versions)
        got = {}
        for line in out.getvalue().splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0].startswith("**"):
                got[cells[0].strip("*")] = cells[-1]
        return got

    def test_every_named_stamp_is_admitted(self):
        got = self.rows(["0.34.1-dynres", "0.34.0-maxusai-8a7ba949"])
        self.assertIn(self.CUDA[1], got["cuda"])
        self.assertIn(self.METAL[1], got["mlx-metal"])

    def test_one_prefix_still_drops_the_other_stamp(self):
        """Filtering is unchanged: a release does not borrow a foreign build's cells."""
        got = self.rows(["0.34.1-dynres"])
        self.assertIn(self.CUDA[1], got["cuda"])
        self.assertEqual(got["mlx-metal"], "—")

    def test_a_bare_string_version_still_works(self):
        got = self.rows("0.34.1-dynres")
        self.assertIn(self.CUDA[1], got["cuda"])
        self.assertEqual(got["mlx-metal"], "—")

    def test_cli_accepts_version_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for platform, version in (self.CUDA, self.METAL):
                path = os.path.join(tmp, f"{platform}.json")
                with open(path, "w") as fh:
                    json.dump({"meta": {"platform": platform, "version": version,
                                        "started_utc": "20260919T000000"},
                               "results": [{"check": "think_format", "status": "PASS"}]}, fh)
                paths.append(path)
            got = subprocess.run([sys.executable, "release_matrix.py",
                                  "--version", "0.34.1-dynres",
                                  "--version", "0.34.0-maxusai-8a7ba949", *paths],
                                 cwd=pathlib.Path(__file__).parent,
                                 capture_output=True, text=True)
        self.assertEqual(got.returncode, 0, got.stderr)
        self.assertIn(self.METAL[1], got.stdout)
        self.assertIn(self.CUDA[1], got.stdout)

class TestMetalTensorGate(unittest.TestCase):
    """The M5 Neural Accelerators are worth 2.14x prefill on the GGUF path
    (docs/maxusai/m5-neural-accelerators.md, measured 2026-09-19: 275.2 vs
    128.6 tok/s) and every way of losing them is SILENT.

    Three independent ways, which is why this is three checks and not one:

      host     ggml disables the tensor path when its dummy matmul2d kernel
               fails to compile at runtime — a toolchain or OS regression
               costs 2x prefill with nothing in the log. nax_probe.m asks the
               same four questions in the same order, in ~100 ms.
      payload  a llama.cpp that predates b10864, or one built without the
               Metal 4 source, carries no tensor kernels at all. The built
               llama-server holds GGML_METAL_HAS_TENSOR; a payload without
               them holds none.
      runtime  THIS fork turns the path off for every runner of a server
               process when GPU discovery hits a Metal init error
               (discover/runner.go recordPersistentRunnerEnv, via
               llm.ShouldRetryWithMetalTensorDisabled). One WARN line at
               startup, then half the prefill for the life of the process.

    A green preflight and half the prefill is the exact shape of a defect this
    suite exists to refuse.
    """

    PROF = {"expect_metal_tensor_api": True}
    LOCAL = "http://127.0.0.1:11437"
    OK = {"device": "Apple M5 Max", "supports_metal4_family": True,
          "name_allowlisted": True, "dummy_kernel_compiles": True,
          "pipeline_ms": 96.1, "has_tensor": True}

    ANCHOR = ('time=2026-09-19T17:44:41.135+10:00 level=INFO source=routes.go:2380 '
              'msg="Listening on [::]:11437 (version 0.34.0-maxusai-8a7ba949)"\n')
    OTHER = ('time=2026-09-19T17:44:41.135+10:00 level=INFO source=routes.go:2380 '
             'msg="Listening on [::]:11435 (version 0.34.0-maxusai-8a7ba949)"\n')
    DISCOVER = ('time=2026-09-19T17:44:41.136+10:00 level=INFO source=runner.go:60 '
                'msg="discovering available GPUs..."\n')
    RETRY = ('time=2026-09-19T17:44:41.200+10:00 level=WARN source=runner.go:511 '
             'msg="retrying llama-server GPU discovery with Metal tensor API disabled" '
             'error="failed to initialize ggml backend device: Metal" '
             'detail="input types must match cooperative tensor types"\n')
    LAUNCH = ('time=2026-09-19T18:16:04.610+10:00 level=INFO source=llama_server.go:436 '
              'msg="starting llama-server" cmd="/srv/build-under-test/lib/ollama/llama-server '
              '--model /m/blob --image-max-tokens 3328"\n')

    # ---- host: does this machine enable the accelerators at all ----

    ENV = {"PATH": "/usr/bin"}          # a readable environment, nothing set

    def host(self, profile=None, host=None, platform="darwin", container=None,
             server_env=ENV, exe="/opt/github/MaxusAI/ollama/ollama", **probe_kw):
        """The platform is pinned because these tests must answer the same on a
        Linux CI runner as on the Mac host — and the check's darwin gate is
        real, so it gets a test of its own rather than a free pass here."""
        with mock.patch("sys.platform", platform), \
             mock.patch.object(checks, "local_listener_exe", return_value=exe), \
             mock.patch.object(checks, "server_env", return_value=server_env), \
             mock.patch.object(checks, "nax_probe", **probe_kw) as probe:
            r = checks.check_metal_tensor_host(
                self.PROF if profile is None else profile, host or self.LOCAL,
                container)
        return r, probe

    def test_the_probe_answers_for_the_servers_environment_not_the_harnesss(self):
        """nax_probe reads GGML_METAL_TENSOR_* from its OWN environment, so a
        server started by launchd with GGML_METAL_TENSOR_DISABLE=1 would be
        running without the accelerators while a probe launched from the
        operator's shell cheerfully reported true. The one variable that turns
        the path off is the one the check has to read from the SERVER."""
        r, probe = self.host(return_value=dict(self.OK, has_tensor=False),
                             server_env={"GGML_METAL_TENSOR_DISABLE": "1",
                                         "PATH": "/usr/bin"})
        self.assertEqual(probe.call_args.kwargs["env"]["GGML_METAL_TENSOR_DISABLE"], "1")
        self.assertEqual(r["status"], FAIL)

    def test_a_variable_the_server_lacks_is_removed_not_inherited(self):
        """The mirror image, and the one that would produce a FALSE ALARM: the
        operator exports the variable in their own shell to test something, and
        every preflight run after that reports the server has lost the
        accelerators. None means delete."""
        _, probe = self.host(return_value=self.OK, server_env={"PATH": "/usr/bin"})
        self.assertIsNone(probe.call_args.kwargs["env"]["GGML_METAL_TENSOR_DISABLE"])

    def test_an_unreadable_server_environment_never_inherits_the_harnesss(self):
        """The hardware half of the answer is still good, so it runs — but the
        operator's shell must not stand in for the server's environment. The
        m5 doc's own A/B has the operator export GGML_METAL_TENSOR_DISABLE=1;
        inheriting it would fail a healthy host from that shell, and inheriting
        an exported _ENABLE would mask a real loss. Both variables are cleared,
        and the result says the environment could not be read."""
        r, probe = self.host(return_value=self.OK, server_env=None)
        self.assertEqual(probe.call_args.kwargs["env"],
                         {"GGML_METAL_TENSOR_DISABLE": None,
                          "GGML_METAL_TENSOR_ENABLE": None})
        self.assertEqual(r["status"], PASS)
        self.assertIn("could not be read", r["summary"])

    def test_a_listener_that_is_not_ollama_skips(self):
        """`ssh -L 11437:localhost:11437 remote` makes a REMOTE server answer on
        127.0.0.1. The probe would then measure this laptop's GPU and call it
        the server's, and the payload route would resolve ssh's own directory."""
        r, probe = self.host(return_value=self.OK, exe="/usr/bin/ssh")
        self.assertEqual(r["status"], SKIP)
        self.assertIn("ssh", r["summary"] + (r.get("diagnosis") or ""))
        probe.assert_not_called()

    def test_host_that_accelerates_passes(self):
        r, _ = self.host(return_value=self.OK)
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("Apple M5 Max", r["summary"])

    def test_a_host_with_no_metal_at_all_skips(self):
        """The Linux side of the fleet runs this same harness."""
        r, probe = self.host(return_value=self.OK, platform="linux")
        self.assertEqual(r["status"], SKIP)
        probe.assert_not_called()

    def test_host_that_should_accelerate_and_does_not_fails(self):
        """The whole point: this must go red, not print."""
        probe = dict(self.OK, dummy_kernel_compiles=False, has_tensor=False,
                     error="program_source:7:10: fatal error: 'metal_tensor' file not found")
        r, _ = self.host(return_value=probe)
        self.assertEqual(r["status"], FAIL)
        # and it must say WHICH of the four gate steps said no, or the operator
        # is left bisecting a toolchain by hand
        self.assertIn("dummy_kernel_compiles", r.get("diagnosis", "") + r["summary"])
        self.assertIn("metal_tensor", r.get("diagnosis", "") + r["summary"])

    def test_probe_toolchain_missing_skips_rather_than_fails(self):
        """No compiler on the host is a gap in the harness, not a verdict about
        the host. Failing here would train the operator to ignore the check."""
        r, _ = self.host(side_effect=probes.ProbeError(
            'xcrun: error: unable to find utility "clang"'))
        self.assertEqual(r["status"], SKIP, r["summary"])
        self.assertIn("clang", r["summary"] + r.get("diagnosis", ""))

    def test_a_metal_profile_that_declares_nothing_skips_loudly(self):
        """Same contract as payload_pin: a profile that declares nothing is not
        silently passed, and is told what to add."""
        r, _ = self.host(profile={"platform": "mlx-metal"}, return_value=self.OK)
        self.assertEqual(r["status"], SKIP)
        self.assertIn("expect_metal_tensor_api", r.get("diagnosis", ""))

    def test_a_non_metal_profile_says_does_not_apply(self):
        """cuda and rocm have no Metal tensor API to lose, and telling their
        operator to add a field would be wrong advice. The exact phrase matters:
        release_matrix.effective() reads "does not apply" to mean N/A, which is
        neutral in a column rather than a coverage gap dragging it down."""
        r, _ = self.host(profile={"platform": "cuda"}, return_value=self.OK)
        self.assertEqual(r["status"], SKIP)
        self.assertIn("does not apply", r["summary"])
        self.assertNotIn("expect_metal_tensor_api", r.get("diagnosis", "") or "")

    def test_remote_server_skips_because_the_probe_measures_the_wrong_machine(self):
        """nax_probe runs where the HARNESS runs. Against a server on another
        host that is a different GPU, and a PASS would be a lie."""
        r, probe = self.host(return_value=self.OK, host="http://10.8.0.6:11437")
        self.assertEqual(r["status"], SKIP)
        probe.assert_not_called()

    def test_a_containerised_server_skips_here_too(self):
        """A container published on a local port passes the localhost test and
        is still not this machine's GPU: lsof would find the port forwarder and
        the probe would describe the host kernel. Today no Metal profile runs in
        a container — which is exactly what was assumed about the payload half
        before it was caught reading a container path off the harness's disk."""
        r, probe = self.host(return_value=self.OK, container="ollama-metal?")
        self.assertEqual(r["status"], SKIP)
        probe.assert_not_called()

    def test_unexpected_acceleration_also_fails(self):
        """Symmetric, for the same reason payload_pin is: the profile records
        the conditions its numbers were measured under. A host that gained the
        accelerators is a re-measure, not a shrug."""
        r, _ = self.host(profile={"expect_metal_tensor_api": False},
                         return_value=self.OK)
        self.assertEqual(r["status"], FAIL)

    def test_a_trailing_slash_does_not_make_a_local_host_look_remote(self):
        """http://127.0.0.1:11437/ is the same machine. Reading it as remote
        would turn the gate into a silent skip on the host it was written for."""
        for h in ("http://127.0.0.1:11437", "http://127.0.0.1:11437/",
                  "http://localhost:11435", "127.0.0.1:11436"):
            self.assertTrue(checks.local_port(h), h)
        for h in ("http://10.8.0.6:11437", "http://10.8.0.6:11437/", "", None):
            self.assertIsNone(checks.local_port(h), h)

    # ---- payload: does the built llama-server carry the tensor kernels ----

    def payload(self, count, log="", exe=None, profile=None):
        with mock.patch.object(probes, "container_logs", return_value=log), \
             mock.patch.object(checks, "binary_marker_count", return_value=count) as c, \
             mock.patch.object(checks, "local_listener_exe", return_value=exe):
            r = checks.check_metal_tensor_payload(
                self.PROF if profile is None else profile,
                self.LOCAL, None, 0, log_cmd="cat serve.log")
        return r, c

    def test_payload_carrying_the_kernels_passes(self):
        r, _ = self.payload(28, log=self.LAUNCH)
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_payload_without_the_kernels_fails(self):
        """A pre-b10864 llama.cpp, or one built without the Metal 4 source."""
        r, _ = self.payload(0, log=self.LAUNCH)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("GGML_METAL_HAS_TENSOR", r["summary"])
        self.assertEqual(r["actual"], 0)

    def test_the_inspected_binary_is_the_one_the_server_launched(self):
        """Not a llama-server found by searching: the one this run's log names.
        Inspecting a checkout's build/ while the server under test runs from a
        self-contained dir elsewhere is how a check reports PASS about a binary
        nothing is running."""
        r, c = self.payload(28, log=self.LAUNCH)
        c.assert_called_once()
        self.assertEqual(c.call_args[0][0],
                         "/srv/build-under-test/lib/ollama/llama-server")
        self.assertIn("/srv/build-under-test/lib/ollama/llama-server", r["summary"])

    def test_no_runner_launched_falls_back_to_the_servers_own_payload(self):
        """An all-MLX profile never spawns llama-server — every model in
        mlx-metal-0-34-0 is nvfp4 or mlx-bf16 — so the log names nothing. The
        fallback resolves the payload the way ollama itself does, from the
        executable that is listening (ml/path.go)."""
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "lib", "ollama"))
            open(os.path.join(d, "lib", "ollama", "llama-server"), "w").close()
            r, c = self.payload(28, log="", exe=os.path.join(d, "ollama"))
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertTrue(c.call_args[0][0].endswith("lib/ollama/llama-server"))

    def test_unresolvable_payload_skips(self):
        """Nothing in the log, nothing listening we can read: say so."""
        r, c = self.payload(28, log="", exe=None)
        self.assertEqual(r["status"], SKIP)
        c.assert_not_called()

    def test_a_containerised_server_skips_rather_than_reading_a_local_path(self):
        """The one way this check could tell a confident lie. `strings` runs on
        the HARNESS host, so an in-container path like
        /usr/lib/ollama/llama-server either does not exist here or — far worse —
        exists and belongs to something else entirely. README.md already says
        binary inspection is not to be trusted inside the images; this is the
        boundary that keeps that true.
        """
        log = ('msg="starting llama-server" cmd="/usr/lib/ollama/llama-server '
               '--model /m"\n')
        with mock.patch.object(probes, "container_logs", return_value=log), \
             mock.patch.object(checks, "binary_marker_count", return_value=0) as c:
            r = checks.check_metal_tensor_payload(
                self.PROF, "http://10.8.0.6:11434", "ollama-cuda", 0,
                log_cmd="docker logs {container}")
        self.assertEqual(r["status"], SKIP, r["summary"])
        c.assert_not_called()

    def test_all_three_checks_are_actually_called_by_the_driver(self):
        """A check that exists and is never called is a check that never runs.
        This file has shipped exactly that before — PoisonNodeCorroboration's
        six tests sat below unittest.main() and were silently uncollected
        between #230 and the comment that now guards the main block."""
        driver = pathlib.Path(__file__).with_name("preflight.py").read_text()
        for name in ("check_metal_tensor_host", "check_metal_tensor_payload",
                     "check_metal_tensor_runtime"):
            self.assertIn(f"checks.{name}(", driver, f"{name} is never called")

    # ---- runtime: did THIS server process turn the path off ----

    def runtime(self, log, profile=None, host=None):
        with mock.patch.object(probes, "container_logs", return_value=log):
            return checks.check_metal_tensor_runtime(
                self.PROF if profile is None else profile, host or self.LOCAL,
                None, log_cmd="cat serve.log")

    def test_clean_discovery_passes(self):
        r = self.runtime(self.ANCHOR + self.DISCOVER + self.LAUNCH)
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_discovery_fallback_fails(self):
        r = self.runtime(self.ANCHOR + self.DISCOVER + self.RETRY)
        self.assertEqual(r["status"], FAIL)
        # the operator needs the cause, which the WARN carries in `detail`
        self.assertIn("cooperative tensor", r.get("actual", "") + r.get("diagnosis", ""))

    def test_a_fallback_from_a_previous_server_process_is_not_this_one(self):
        """25 MB of serve.err.log on the Mac host spans 69 restarts. Reading
        the whole file for this line would attribute a long-dead process's
        discovery to the build under test — the same misattribution
        parse_load_segments exists to prevent."""
        r = self.runtime(self.ANCHOR + self.RETRY + self.ANCHOR + self.DISCOVER)
        self.assertEqual(r["status"], PASS, r["summary"])

    def test_an_anchor_for_a_different_server_is_not_this_one(self):
        """Four ollama servers share this host and one launchd log. Anchoring on
        the last "Listening on" of whatever file the operator names attributes
        another server's discovery to the build under test — and, because the
        anchor is the LAST one, a fallback logged by the server under test then
        falls outside the window and reads PASS. The anchor carries the port;
        use it."""
        r = self.runtime(self.ANCHOR + self.RETRY + self.OTHER + self.DISCOVER)
        self.assertEqual(r["status"], FAIL, r["summary"])

    def test_a_log_naming_only_another_server_skips(self):
        r = self.runtime(self.OTHER + self.DISCOVER)
        self.assertEqual(r["status"], SKIP)
        self.assertIn("11437", r["summary"] + (r.get("diagnosis") or ""))

    def test_no_listen_anchor_skips(self):
        """Without the anchor there is no way to tell this process's discovery
        from the previous one's, and a guess either way is worse than a skip."""
        r = self.runtime(self.RETRY)
        self.assertEqual(r["status"], SKIP)

    def test_no_container_and_no_log_cmd_skips(self):
        """The invocation this harness actually uses on the Mac host is
        --log-cmd alone; forget it and the check must say "no log source", the
        way mlx_payload_pin does. It reached `docker logs ... None` instead and
        came back ERROR, which fails the whole run on a healthy server."""
        r = checks.check_metal_tensor_runtime(self.PROF, self.LOCAL, None,
                                              log_cmd=None)
        self.assertEqual(r["status"], SKIP, r["summary"])
        self.assertIn("--log-cmd", r["summary"] + r.get("diagnosis", ""))

    def test_no_log_skips(self):
        r = self.runtime("")
        self.assertEqual(r["status"], SKIP)

    def test_runtime_without_an_expectation_skips(self):
        """Gated on the same field as the other two, so a cuda or rocm profile
        gets a skip and not a vacuous PASS about a Metal path it never had."""
        r = self.runtime(self.ANCHOR + self.DISCOVER, profile={})
        self.assertEqual(r["status"], SKIP)

    def test_fallback_fails_even_where_no_accelerators_are_expected(self):
        """expect_metal_tensor_api = false says the profile was measured without
        them, not that a Metal init failure is fine. The line means discovery
        asked and failed, which is a defect on any Metal host."""
        r = self.runtime(self.ANCHOR + self.RETRY,
                         profile={"expect_metal_tensor_api": False})
        self.assertEqual(r["status"], FAIL)


class TestTensorProbeRoutes(unittest.TestCase):
    """The routes the three checks take to their evidence. Each of these was a
    real defect in this file's first draft, and every one of them fails toward
    a confident wrong answer rather than a loud one.
    """

    # ---- server_env: the environment, and nothing but the environment ----

    def ps(self, cmd, both):
        """`ps -ww -o command=` and `ps -wwE -o command=` for one pid."""
        calls = []

        def fake_run(argv, **kw):
            calls.append(argv)
            if argv[0] == "lsof":
                out = "12345"
            else:
                out = both if "-wwE" in argv else cmd
            return subprocess.CompletedProcess(argv, 0, stdout=out + "\n", stderr="")

        with mock.patch.object(probes, "local_listener_exe", return_value="/x/ollama"), \
             mock.patch.object(probes.subprocess, "run", fake_run):
            return probes.server_env(11435)

    def test_the_environment_is_the_suffix_after_the_command_line(self):
        """Captured from this host: ps -wwE prints argv and env run together
        with no delimiter, so the only safe split is the argv prefix."""
        cmd = "/opt/github/MaxusAI/ollama/ollama serve"
        env = self.ps(cmd, cmd + " OSLogRateLimit=64 OLLAMA_HOST=0.0.0.0:11435 "
                            "GGML_METAL_TENSOR_DISABLE=1")
        self.assertEqual(env["GGML_METAL_TENSOR_DISABLE"], "1")
        self.assertEqual(env["OLLAMA_HOST"], "0.0.0.0:11435")

    def test_an_equals_in_the_command_line_is_not_an_environment_variable(self):
        """`sh -c 'OLLAMA_HOST=... ollama serve'` puts a VAR=VALUE token in
        argv. Harvesting every =-bearing token would read it as environment —
        and, worse, make an unreadable environment look readable, which then
        DELETES the variables the probe was supposed to honour."""
        cmd = "/bin/sh -c GGML_METAL_TENSOR_DISABLE=1 ollama serve"
        self.assertIsNone(self.ps(cmd, cmd))

    def test_an_invisible_environment_is_none_not_empty(self):
        """macOS hides it for platform binaries (codesign 'Platform
        identifier'), so this is a real state and not a hypothetical. None and
        {} must not collapse: {} would read as "the server sets nothing"."""
        self.assertIsNone(self.ps("/bin/sleep 8", "/bin/sleep 8"))

    def test_two_processes_on_one_port_is_cannot_tell(self):
        """During a kickstart the old and new servers both appear for a moment.
        Taking the first would let a dying process supply the binary AND the
        environment for a verdict about the new one — and the two lsof calls
        could even disagree about which. Ambiguous is not an answer."""
        def two_pids(argv, **kw):
            out = "111\n222\n" if argv[0] == "lsof" else "/x/ollama\n"
            return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

        with mock.patch.object(probes.subprocess, "run", two_pids):
            self.assertIsNone(probes.local_listener_exe(11435))
            self.assertIsNone(probes.server_env(11435))

    # ---- launched_runner_paths: the window has to be real ----

    LAUNCH = ('time=%s level=INFO source=llama_server.go:436 '
              'msg="starting llama-server" cmd="%s --model /m"\n')

    def launched(self, text, since):
        with mock.patch.object(probes, "container_logs", return_value=text):
            return probes.launched_runner_paths("c", since, log_cmd="cat serve.log")

    def test_a_launch_from_a_previous_run_is_not_this_runs_binary(self):
        """`cat <serve log>` cannot apply {since}, so container_logs returns the
        WHOLE file — 69 restarts of it. mlx_build's docstring records this exact
        trap costing a PASS from a month-old line; filtering per line on its own
        slog timestamp is the fix there and here."""
        old = self.LAUNCH % ("2026-09-19T18:16:04.610+10:00", "/archived/llama-server")
        new = self.LAUNCH % ("2026-09-20T09:00:00.000+10:00", "/under-test/llama-server")
        cutoff = datetime.datetime.fromisoformat("2026-09-20T08:00:00+10:00").timestamp()
        self.assertEqual(self.launched(old + new, cutoff), ["/under-test/llama-server"])
        self.assertEqual(self.launched(old, cutoff), [])

    def test_an_untimestamped_launch_is_outside_the_window(self):
        """Cannot-confirm must never read as confirmed."""
        self.assertEqual(self.launched('msg="starting llama-server" cmd="/x/llama-server"\n',
                                       1_700_000_000), [])

    def test_the_newest_launch_wins_not_the_first_seen(self):
        a = self.LAUNCH % ("2026-09-20T09:00:00.000+10:00", "/a/llama-server")
        b = self.LAUNCH % ("2026-09-20T09:30:00.000+10:00", "/b/llama-server")
        again = self.LAUNCH % ("2026-09-20T10:00:00.000+10:00", "/a/llama-server")
        self.assertEqual(self.launched(a + b + again, 0)[-1], "/a/llama-server")

    # ---- binary_marker_count: zero matches is not "cannot read" ----

    def test_an_unreadable_binary_raises_rather_than_counting_zero(self):
        """`strings missing | grep -c` prints 0 and `|| true` swallows the exit
        code, so a missing file, a missing `strings`, or a path that has since
        been archived all read as "this payload has no tensor kernels" — a FAIL
        against a healthy build, and one that contradicts the host check, which
        deliberately SKIPs when the toolchain is absent."""
        with self.assertRaises(probes.ProbeError):
            probes.binary_marker_count("/no/such/binary", "GGML_METAL_HAS_TENSOR")

    def test_a_real_binary_without_the_marker_counts_zero(self):
        """The other side of it: zero must still be reachable, or the check
        could never go red."""
        self.assertEqual(probes.binary_marker_count("/bin/ls", "GGML_METAL_HAS_TENSOR"), 0)

    # ---- lib_ollama_llama_server: mirror path.go, including where it stops ----

    def test_a_symlinked_executable_resolves_like_ollama_does(self):
        """ml/path.go EvalSymlinks() before deriving exeDir, and the deploy flow
        archives binaries and swaps them by name. Searching beside the symlink
        looks in the wrong directory."""
        with tempfile.TemporaryDirectory() as d:
            real = os.path.join(d, "binaries")
            os.makedirs(os.path.join(real, "lib", "ollama"))
            open(os.path.join(real, "lib", "ollama", "llama-server"), "w").close()
            os.makedirs(os.path.join(d, "current"))
            link = os.path.join(d, "current", "ollama")
            os.symlink(os.path.join(real, "ollama-0.34"), link)
            open(os.path.join(real, "ollama-0.34"), "w").close()
            # realpath, because that is the point: macOS symlinks /var to
            # /private/var, and ollama resolves before it searches.
            self.assertEqual(probes.lib_ollama_llama_server(link),
                             os.path.realpath(os.path.join(real, "lib", "ollama"))
                             + "/llama-server")

    def test_it_stops_where_ollama_stops_even_if_that_directory_is_empty(self):
        """libOllamaPathExists() is os.Stat().IsDir(): path.go takes the first
        existing DIRECTORY and looks no further. Walking past it to find some
        other llama-server reports PASS about a binary ollama would never load."""
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "lib", "ollama"))              # empty
            os.makedirs(os.path.join(d, "build", "lib", "ollama"))
            open(os.path.join(d, "build", "lib", "ollama", "llama-server"), "w").close()
            self.assertEqual(probes.lib_ollama_llama_server(os.path.join(d, "ollama")),
                             os.path.realpath(os.path.join(d, "lib", "ollama"))
                             + "/llama-server")


class TestNativeLinuxRoutes(unittest.TestCase):
    """The native routes on a Linux host, where the server is a systemd service
    rather than a container. Measured 2026-09-30 against a service running
    /usr/local/bin/ollama, as root: payload_pin skipped with "no llama-server
    resolved beside the executable listening on :11434", because on Linux
    `ps -o comm=` prints the 15-character comm ("ollama") rather than a path;
    and mlx_payload_pin failed on cuda-dynres-903 with "no MLX engine-init line
    in the log window, and no MLX payload to read", because the shipped-library
    fallback only ran through docker exec.
    """

    @contextlib.contextmanager
    def linux_listener(self, link, running=None):
        """Linux, one listener on the port, and /proc/<pid>/exe reading `link`
        (a path, or an exception to raise) for a process whose binary is the
        file `running` names (default: `link` itself). Everything outside /proc
        reaches the real os functions, which realpath and exists need."""
        real_readlink, real_stat, real_run = os.readlink, os.stat, subprocess.run

        def readlink(path, *args, **kwargs):
            if not str(path).startswith("/proc/"):
                return real_readlink(path, *args, **kwargs)
            if isinstance(link, BaseException):
                raise link
            return link

        def stat(path, *args, **kwargs):
            if str(path).startswith("/proc/"):
                return real_stat(running or link)
            return real_stat(path, *args, **kwargs)

        def run(argv, **kw):
            if argv[0] == "lsof":
                return subprocess.CompletedProcess(argv, 0, stdout="4242\n", stderr="")
            if argv[0] == "ps":   # what Linux's comm holds
                return subprocess.CompletedProcess(argv, 0, stdout="ollama\n", stderr="")
            return real_run(argv, **kw)

        with mock.patch.object(probes.sys, "platform", "linux"), \
             mock.patch.object(probes.subprocess, "run", run), \
             mock.patch.object(probes.os, "readlink", readlink), \
             mock.patch.object(probes.os, "stat", stat):
            yield

    @staticmethod
    def touch(*parts, content=""):
        path = os.path.join(*parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        return path

    # ---- local_listener_exe: /proc/<pid>/exe, since comm is not a path ----

    def test_linux_reads_the_executable_from_proc(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.touch(d, "bin", "ollama")
            with self.linux_listener(exe):
                self.assertEqual(probes.local_listener_exe(11434), exe)

    def test_a_binary_replaced_under_the_server_is_cannot_tell(self):
        """A deploy that swaps the binary under a running server leaves
        /proc/<pid>/exe reading "<path> (deleted)". The file at <path> is then
        not the one serving, and neither is the payload beside it."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.touch(d, "bin", "ollama")
            with self.linux_listener(exe + " (deleted)", running=exe):
                self.assertIsNone(probes.local_listener_exe(11434))

    def test_a_path_that_names_another_file_is_cannot_tell(self):
        """A server in another mount namespace (a container on the host's
        network) reports a path that names a different file here."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.touch(d, "bin", "ollama")
            other = self.touch(d, "elsewhere", "ollama")
            with self.linux_listener(exe, running=other):
                self.assertIsNone(probes.local_listener_exe(11434))

    def test_an_unreadable_proc_entry_is_cannot_tell(self):
        """/proc/<pid>/exe needs root or the server's own user."""
        with self.linux_listener(PermissionError(13, "Permission denied")):
            self.assertIsNone(probes.local_listener_exe(11434))

    # ---- lib_ollama_dir: path.go's linux order is not darwin's ----

    def test_linux_tries_the_sibling_lib_before_its_own(self):
        """ml/path.go on linux tries exeDir/../lib/ollama before
        exeDir/lib/ollama, the reverse of darwin. With both present the two
        orders name different payloads, and only one is what ollama loads."""
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "bin", "lib", "ollama"))
            os.makedirs(os.path.join(d, "lib", "ollama"))
            exe = self.touch(d, "bin", "ollama")
            with mock.patch.object(probes.sys, "platform", "linux"):
                self.assertEqual(probes.lib_ollama_dir(exe),
                                 os.path.realpath(os.path.join(d, "lib", "ollama")))
            with mock.patch.object(probes.sys, "platform", "darwin"):
                self.assertEqual(probes.lib_ollama_dir(exe),
                                 os.path.realpath(os.path.join(d, "bin", "lib", "ollama")))

    def test_linux_with_no_candidate_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            exe = self.touch(d, "a", "b", "ollama")
            with mock.patch.object(probes.sys, "platform", "linux"):
                self.assertIsNone(probes.lib_ollama_dir(exe))

    # ---- payload_pin on a Linux service ----

    def service(self, d, exe_name="ollama", sha="161755f29"):
        """A service layout: <d>/bin/<exe_name> and a <d>/lib/ollama/llama-server
        that prints `sha` the way b11081 does."""
        exe = self.touch(d, "bin", exe_name)
        server = self.touch(d, "lib", "ollama", "llama-server",
                            content=f"#!/bin/sh\necho 'version: 0.1.0-dev (build 1, commit {sha})'\n")
        os.chmod(server, 0o755)
        return exe

    def test_payload_pin_reads_a_linux_services_llama_server(self):
        """The reported case end to end: the executable from /proc, lib/ollama
        by path.go's linux order, and the sha from that llama-server itself."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.service(d)
            with self.linux_listener(exe):
                r = checks.check_payload_pin({"llama_cpp_build": "161755f29"}, None,
                                             host="http://127.0.0.1:11434")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn(":11434", r["summary"])

    def test_payload_pin_skips_a_listener_that_is_not_ollama(self):
        """An ssh -L forward answers on 127.0.0.1; the lib/ollama beside ssh
        (on linux, /usr/lib/ollama beside /usr/bin/ssh) is not the server's."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.service(d, exe_name="ssh")
            with self.linux_listener(exe):
                r = checks.check_payload_pin({"llama_cpp_build": "161755f29"}, None,
                                             host="http://127.0.0.1:11434")
        self.assertEqual(r["status"], SKIP)
        self.assertIn("not ollama", r["summary"])

    def test_payload_pin_says_when_the_executable_cannot_be_resolved(self):
        with self.linux_listener(PermissionError(13, "Permission denied")):
            r = checks.check_payload_pin({"llama_cpp_build": "161755f29"}, None,
                                         host="http://127.0.0.1:11434")
        self.assertEqual(r["status"], SKIP)
        self.assertIn("could not be resolved", r["summary"])

    def test_root_does_not_run_a_llama_server_it_does_not_own(self):
        """As root, whatever holds the port chooses the binary that runs. A
        payload another user owns is not run; this test's files are the test
        user's, so as "root" they must be refused."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.service(d)
            with self.linux_listener(exe), mock.patch.object(probes.os, "geteuid", lambda: 0, create=True):
                r = checks.check_payload_pin({"llama_cpp_build": "161755f29"}, None,
                                             host="http://127.0.0.1:11434")
        self.assertEqual(r["status"], SKIP)
        self.assertIn("as root", r["summary"])

    @contextlib.contextmanager
    def as_root(self, owner=lambda path: 0, mode=lambda path: 0o755):
        """euid 0, with lstat reporting `owner(path)` and `mode(path)` for every
        path, so a test can give root a tree it does not really own."""
        real_lstat = os.lstat

        def lstat(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            kind = st.st_mode & ~0o7777
            return os.stat_result((kind | mode(str(path)), st.st_ino, st.st_dev, st.st_nlink,
                                   owner(str(path)), 0, st.st_size, 0, 0, 0))
        with mock.patch.object(probes.os, "geteuid", lambda: 0, create=True), \
             mock.patch.object(probes.os, "lstat", lstat):
            yield

    def symlinked_payload(self, d):
        """<d>/canary/lib/ollama, a symlink to <d>/system/lib/ollama: a canary
        that borrows an installed payload, the way the H100's did."""
        server = self.touch(d, "system", "lib", "ollama", "llama-server")
        os.makedirs(os.path.join(d, "canary", "lib"))
        os.symlink(os.path.join(d, "system", "lib", "ollama"), os.path.join(d, "canary", "lib", "ollama"))
        return os.path.join(d, "canary", "lib", "ollama", "llama-server"), os.path.realpath(server)

    def test_any_other_user_runs_the_path_as_given(self):
        with tempfile.TemporaryDirectory() as d:
            link, _ = self.symlinked_payload(d)
            with mock.patch.object(probes.os, "geteuid", lambda: 1000, create=True):
                self.assertEqual(probes.root_runnable(link), (link, None))

    def test_as_root_the_resolved_file_runs_when_its_whole_path_is_roots(self):
        """The symlink is resolved and the TARGET is what runs, so re-pointing
        the link after the check changes nothing."""
        with tempfile.TemporaryDirectory() as d:
            link, real = self.symlinked_payload(d)
            with self.as_root():
                self.assertEqual(probes.root_runnable(link), (real, None))

    def test_as_root_a_directory_above_the_payload_owned_by_a_user_refuses(self):
        """The binary and its own directory were all the old check looked at.
        A user who owns any directory above them can swap the payload out from
        under the check."""
        with tempfile.TemporaryDirectory() as d:
            link, real = self.symlinked_payload(d)
            above = os.path.dirname(os.path.dirname(os.path.dirname(real)))   # <d>/system
            with self.as_root(owner=lambda p: 1000 if p == above else 0):
                run, why = probes.root_runnable(link)
        self.assertIsNone(run)
        self.assertEqual(why, f"{above} is owned by uid 1000, not root")

    def test_as_root_a_group_writable_directory_above_the_payload_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            _, real = self.symlinked_payload(d)
            lib = os.path.dirname(os.path.dirname(real))                     # <d>/system/lib
            with self.as_root(mode=lambda p: 0o775 if p == lib else 0o755):
                run, why = probes.root_runnable(real)
        self.assertIsNone(run)
        self.assertEqual(why, f"{lib} is writable by group or others")

    def test_as_root_payload_pin_runs_exactly_the_path_it_checked(self):
        """End to end through payload_pin: the llama-server that runs is the
        resolved one, not the symlinked path the listener's directory names."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.service(d)
            lib = os.path.join(d, "lib")
            os.rename(os.path.join(lib, "ollama"), os.path.join(lib, "ollama-real"))
            os.symlink(os.path.join(lib, "ollama-real"), os.path.join(lib, "ollama"))
            ran = []
            with self.linux_listener(exe), self.as_root(), \
                 mock.patch.object(checks, "llama_cpp_build",
                                   lambda container, path=None, exec_cmd=None: ran.append(path) or "161755f29"):
                r = checks.check_payload_pin({"llama_cpp_build": "161755f29"}, None,
                                             host="http://127.0.0.1:11434")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertEqual(ran, [os.path.realpath(os.path.join(lib, "ollama-real", "llama-server"))])

    # ---- native_mlx_build: the library the executable loads, read in place ----

    @staticmethod
    def fake_mlx_payload(lib, version, variant="mlx_cuda_v13", name="libmlx.so"):
        """A libmlx whose only version-shaped string is `version`, between NULs
        the way the real one stores it."""
        os.makedirs(os.path.join(lib, variant), exist_ok=True)
        with open(os.path.join(lib, variant, name), "wb") as f:
            f.write(b"\x7fELF" + b"\x00" * 60 + version.encode() + b"\x00" * 60)

    def test_native_reads_the_version_from_the_library_itself(self):
        with tempfile.TemporaryDirectory() as d:
            self.fake_mlx_payload(d, "0.32.2-65-g59d600b")
            self.assertEqual(probes.mlx_version_in(os.path.join(d, "mlx_cuda_v13", "libmlx.so")),
                             "0.32.2-65-g59d600b")

    def test_the_library_read_keeps_the_dirty_and_carry_suffixes(self):
        """The fallback used to stop at the -g<sha>, so a -dirty library read
        as the bare pin and passed. The suffix is part of the identity."""
        for version in ("0.32.5-48-g6a4891e-dirty", "0.32.5-48-g6a4891e-carry.da003eda"):
            with tempfile.TemporaryDirectory() as d:
                self.fake_mlx_payload(d, version)
                self.assertEqual(probes.mlx_version_in(
                    os.path.join(d, "mlx_cuda_v13", "libmlx.so")), version)

    def test_a_library_without_a_version_is_none_not_a_guess(self):
        with tempfile.TemporaryDirectory() as d:
            lib = self.touch(d, "libmlx.so", content="\x7fELF no version here")
            self.assertIsNone(probes.mlx_version_in(lib))
            self.assertIsNone(probes.mlx_version_in(os.path.join(d, "missing.so")))

    def test_linux_reads_mlx_only_where_mlx_loads_it(self):
        """mlx/dynamic.go's only root beside the executable on linux is
        exeDir/../lib/ollama. A libmlx.so in exeDir/lib/ollama is one the
        runner never loads."""
        with tempfile.TemporaryDirectory() as d:
            exe = self.touch(d, "bin", "ollama")
            self.fake_mlx_payload(os.path.join(d, "bin", "lib", "ollama"), "0.32.0-12-g27fec90")
            with mock.patch.object(probes.sys, "platform", "linux"):
                self.assertEqual(probes.native_mlx_build(exe), (None, None))
                self.fake_mlx_payload(os.path.join(d, "lib", "ollama"), "0.32.2-65-g59d600b")
                version, lib = probes.native_mlx_build(exe)
        self.assertEqual(version, "0.32.2-65-g59d600b")
        self.assertTrue(lib.endswith(os.path.join("lib", "ollama", "mlx_cuda_v13", "libmlx.so")), lib)

    # ---- check_mlx_payload_pin: the fallback a native host was missing ----

    PIN = "59d600b5e64c238427d0f8d897ab7c682ef4d3d2"
    JOURNAL = "journalctl -u ollama -b --no-pager -o cat"
    MLX_LINE = ('time=%s level=INFO source=server.go:46 msg="MLX engine initialized" '
                '"MLX version"=%s device=gpu\n')

    def native_mlx_pin(self, log, version, host="http://127.0.0.1:11434", since=None,
                       platform="linux", profile_platform="cuda", exe_name="ollama"):
        """check_mlx_payload_pin as a native run calls it: no container, the
        journal as --log-cmd, and a payload `version` (None: no MLX payload)
        where mlx/dynamic.go looks beside the listening executable."""
        name = "libmlx.dylib" if platform == "darwin" else "libmlx.so"
        with tempfile.TemporaryDirectory() as d:
            exe = self.touch(d, "bin", exe_name)
            lib = os.path.join(d, "lib", "ollama")
            os.makedirs(lib)
            if version:
                self.fake_mlx_payload(lib, version, name=name)
            with mock.patch.object(probes, "container_logs", return_value=log), \
                 mock.patch.object(checks, "local_listener_exe", return_value=exe) as listener, \
                 mock.patch.object(probes.sys, "platform", platform):
                r = checks.check_mlx_payload_pin(
                    {"mlx_build": self.PIN, "platform": profile_platform}, None,
                    time.time() - 5 if since is None else since, log_cmd=self.JOURNAL, host=host)
            return r, listener

    def test_a_native_run_that_never_touched_mlx_reads_the_library_it_loads(self):
        r, _ = self.native_mlx_pin("no mlx here\n", "0.32.2-65-g59d600b")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("libmlx.so", r["summary"])
        self.assertIn(":11434", r["summary"])
        self.assertIn("skew", r["summary"],
                      "a library read cannot see binary/payload skew, and the summary must say which source answered")

    def test_engine_init_lines_from_before_the_run_do_not_stop_the_library_read(self):
        """journalctl -b returns the whole boot, so an MLX model served earlier
        leaves engine-init lines that predate the window. They say nothing
        about this run, and the library the executable loads still answers."""
        early = self.MLX_LINE % ("2026-09-30T12:46:23.634Z", "0.32.2-65-g59d600b")
        r, _ = self.native_mlx_pin(early + early, "0.32.2-65-g59d600b")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("2 engine-init line(s)", r["summary"])

    def test_the_native_library_still_catches_a_different_build(self):
        r, _ = self.native_mlx_pin("no mlx here\n", "0.32.0-12-g27fec90")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("27fec90", r.get("actual", ""))

    def test_no_native_library_still_fails_and_says_why(self):
        r, _ = self.native_mlx_pin("no mlx here\n", None)
        self.assertEqual(r["status"], FAIL)
        self.assertIn("loads no MLX library", r.get("diagnosis", ""))

    def test_a_remote_server_reads_no_library_on_this_machine(self):
        """The library would belong to whatever runs HERE, not the server."""
        r, listener = self.native_mlx_pin("no mlx here\n", "0.32.2-65-g59d600b",
                                          host="http://10.0.0.5:11434")
        self.assertEqual(r["status"], FAIL)
        listener.assert_not_called()

    def test_a_listener_that_is_not_ollama_supplies_no_library(self):
        r, _ = self.native_mlx_pin("no mlx here\n", "0.32.2-65-g59d600b", exe_name="ssh")
        self.assertEqual(r["status"], FAIL)
        self.assertIn("not ollama", r.get("diagnosis", ""))

    def test_an_mlx_platform_gets_no_library_fallback(self):
        """An mlx-* run loads MLX inside its window, so the engine-init line is
        the evidence and only it can see binary/payload skew: without it the
        check fails, on linux and on macOS alike."""
        for platform, profile_platform in (("linux", "mlx-cuda"), ("darwin", "mlx-metal")):
            with self.subTest(profile_platform):
                r, _ = self.native_mlx_pin("no mlx here\n", "0.32.2-65-g59d600b",
                                           platform=platform, profile_platform=profile_platform)
                self.assertEqual(r["status"], FAIL)

    def test_macos_reads_libmlx_dylib_for_a_llama_cpp_profile(self):
        r, _ = self.native_mlx_pin("no mlx here\n", "0.32.2-65-g59d600b",
                                   platform="darwin", profile_platform="metal")
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("libmlx.dylib", r["summary"])

    def test_a_live_line_still_wins_over_the_native_library(self):
        live = self.MLX_LINE % ("2026-09-30T14:40:00.000Z", "0.32.2-65-g59d600b")
        r, _ = self.native_mlx_pin(live, "0.32.0-12-g27fec90", since=0)
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertIn("engine-init", r["summary"])


class TestMetalTensorDiscoveryParse(unittest.TestCase):
    """The log shapes the runtime check stands on, pinned separately so a
    format drift names itself instead of surfacing as a mysterious skip."""

    def test_anchor_is_the_last_listen_line(self):
        text = ('msg="Listening on [::]:11435 (version a)"\nfirst\n'
                'msg="Listening on [::]:11435 (version b)"\nsecond\n')
        d = probes.parse_metal_tensor_discovery(text, "11435")
        self.assertTrue(d["anchored"])
        self.assertIn("second", d["window"])
        self.assertNotIn("first", d["window"])

    def test_fallback_line_is_returned_whole(self):
        text = ('msg="Listening on [::]:11435 (version a)"\n'
                'time=t level=WARN msg="retrying llama-server GPU discovery with '
                'Metal tensor API disabled" error="e" detail="d"\n')
        d = probes.parse_metal_tensor_discovery(text, "11435")
        self.assertIn('detail="d"', d["fallback"])

    def test_no_fallback_is_none_not_empty(self):
        d = probes.parse_metal_tensor_discovery(
            'msg="Listening on [::]:11435 (version a)"\n', "11435")
        self.assertIsNone(d["fallback"])


class TestToolchainPin(unittest.TestCase):
    """The GPU toolchain is a third identity and nothing recorded it.

    llama_cpp_build pins the payload source, mlx_build pins the MLX library, and
    until 2026-09-20 a rebuild of an UNCHANGED payload against a different ROCm
    or CUDA matched its profile and passed. rocBLAS and hipBLASLt select Tensile
    kernels per matrix shape, so a point release reshuffles which kernel serves
    which GEMM -- with the ollama version string and the llama.cpp SHA both
    unmoved. Surfaced while scoping a ROCm 7.2 -> 7.14 upgrade.
    """

    def _check(self, profile, toolchain):
        with mock.patch.object(checks, "gpu_toolchain", return_value=toolchain):
            return checks.check_toolchain_pin(profile, "somecontainer")

    def test_matching_toolchain_passes(self):
        self.assertEqual(self._check({"toolchain_build": "rocm-7.2.4"},
                                     "rocm-7.2.4")["status"], checks.PASS)

    def test_a_point_release_under_an_unchanged_payload_fails(self):
        # The exact case: same commit, same llama.cpp SHA, ROCm 7.2.4 -> 7.2.1.
        # Every other check in the profile would pass.
        r = self._check({"toolchain_build": "rocm-7.2.4"}, "rocm-7.2.1")
        self.assertEqual(r["status"], checks.FAIL)
        self.assertEqual(r["actual"], "rocm-7.2.1")

    def test_a_cuda_toolkit_bump_fails(self):
        self.assertEqual(self._check({"toolchain_build": "cuda-13.0"},
                                     "cuda-12.8")["status"], checks.FAIL)

    def test_an_unset_pin_skips_and_says_how_to_set_it(self):
        # metal and cpu legitimately have no GPU math toolchain and keep the
        # skip. The diagnosis must name the field, or the skip reads as
        # "nothing to do here" rather than "nobody recorded this yet".
        r = self._check({}, "rocm-7.2.4")
        self.assertEqual(r["status"], checks.SKIP)
        self.assertIn("toolchain_build", r.get("diagnosis", ""))

    def test_an_unreadable_toolchain_errors_rather_than_passing(self):
        # A payload with no rocBLAS/cudart beside it, against a profile that
        # declares one, is a layout change or the wrong profile -- never a pass.
        self.assertEqual(self._check({"toolchain_build": "rocm-7.2.4"},
                                     None)["status"], checks.ERROR)


class TestGPUToolchainParse(unittest.TestCase):
    """SONAME decoding. The ROCm form is verified on hardware; the CUDA form is
    not, and probes.gpu_toolchain's docstring says so."""

    def _probe(self, listing):
        with mock.patch("probes.subprocess.run") as run:
            run.return_value = mock.Mock(stdout=listing)
            return probes.gpu_toolchain("c")

    def test_rocblas_soname_decodes_to_the_rocm_version(self):
        # Both verified on hardware 2026-09-20 against two images differing
        # only in ROCMVERSION.
        self.assertEqual(self._probe(
            "/usr/lib/ollama/rocm_v7_2/librocblas.so.5.2.70204\n"), "rocm-7.2.4")
        self.assertEqual(self._probe(
            "/usr/lib/ollama/rocm_v7_2/librocblas.so.5.2.70201\n"), "rocm-7.2.1")

    def test_a_two_digit_major_decodes(self):
        # TheRock's current stable is 10.0.0, so this is not hypothetical.
        self.assertEqual(self._probe(
            "/usr/lib/ollama/rocm_v10/librocblas.so.5.2.100000\n"), "rocm-10.0.0")

    def test_the_unversioned_symlink_is_ignored(self):
        # librocblas.so.5 carries no version and must not match, or the answer
        # depends on ls ordering.
        self.assertIsNone(self._probe("/usr/lib/ollama/rocm_v7_2/librocblas.so.5\n"))

    def test_cudart_soname_reads_the_toolkit_version(self):
        self.assertEqual(self._probe(
            "/usr/lib/ollama/cuda_v13/libcudart.so.13.0.48\n"), "cuda-13.0")

    def test_nothing_found_returns_none_not_a_guess(self):
        self.assertIsNone(self._probe(""))

    def test_rocm_10_soname_carries_no_version_and_is_not_guessed(self):
        # Verified on rocm/dev-ubuntu-24.04:10.0.0-full, 2026-09-20:
        # librocblas.so.5.6 is the rocBLAS LIBRARY version. No sibling encodes
        # the release either. TheRock decoupled component SONAMEs from the
        # release on purpose, so there is nothing to parse -- and returning a
        # guess here would be worse than returning nothing, because
        # check_toolchain_pin turns None into ERROR and a guess into a silent
        # PASS against the wrong toolchain.
        self.assertIsNone(self._probe(
            "/usr/lib/ollama/rocm_v10_0/librocblas.so.5.6\n"))

    def test_a_build_stamp_is_preferred_over_the_soname(self):
        # From ROCm 10 the build must stamp the version beside the payload,
        # because the artifact no longer contains it. The stamp wins when both
        # are present.
        self.assertEqual(self._probe(
            "10.0.0\n/usr/lib/ollama/rocm_v10_0/librocblas.so.5.6\n"), "rocm-10.0.0")

    def test_a_stamp_reports_the_patch_level_the_soname_could_not(self):
        # 7.2.4 is recoverable from the SONAME; 10.0.1 would not be, since
        # /opt/rocm/core-10.0 carries major.minor only. The stamp is the only
        # route to a patch level on TheRock.
        self.assertEqual(self._probe(
            "10.0.1\n/usr/lib/ollama/rocm_v10_0/librocblas.so.5.6\n"), "rocm-10.0.1")


class TestPayloadPinNative(unittest.TestCase):
    """payload_pin must be able to read the payload on a NATIVE host.

    It could not until now: the check returned SKIP whenever `container` was
    falsy, and the native Metal path has none. That is why not one of the seven
    metal/mlx-metal profiles carries a llama_cpp_build -- the field would have
    asserted nothing, so nobody added it.

    The cost surfaced promoting 0.34.2 on Metal. Its LLAMA_CPP_VERSION moved
    b10864 -> b10969: a Metal fusion subsystem that did not exist before and is
    default-on, and a restructured tensor-path matmul inside kernel_mul_mm_id.
    Every Metal expectation was inherited across that move untouched, and
    nothing in the harness said so -- the move was found by diffing the file by
    hand. This is the same class of accident payload_pin was written for
    (b10091/b10353 under one version string), on the platform it could not run.

    The resolution already existed for check_metal_tensor_payload:
    local_listener_exe() -> lib_ollama_llama_server(), which is ollama's own
    exeDir rule. This binds it to payload_pin too.
    """
    PIN = "391fac164"
    LOCAL = "http://127.0.0.1:11437"
    EXE = "/inst/ollama"
    MISSING = object()   # "resolved a path, but nothing is there"

    def pin(self, actual, host=None, server=MISSING, profile=None):
        """`server` defaults to a REAL file on disk: lib_ollama_llama_server may
        return a path that does not exist (its docstring says so), and this
        check treats that as cannot-answer, so a fake path would only ever
        exercise the skip."""
        with tempfile.TemporaryDirectory() as d:
            if server is self.MISSING:
                server = os.path.join(d, "llama-server")
                open(server, "w").close()
            with mock.patch.object(checks, "local_listener_exe", return_value=self.EXE), \
                 mock.patch.object(checks, "lib_ollama_llama_server", return_value=server), \
                 mock.patch.object(checks, "llama_cpp_build", return_value=actual):
                return checks.check_payload_pin(
                    {"llama_cpp_build": self.PIN} if profile is None else profile,
                    None, host=self.LOCAL if host is None else host)

    def test_native_payload_matching_the_pin_passes(self):
        r = self.pin(self.PIN)
        self.assertEqual(r["status"], PASS, r["summary"])
        self.assertEqual(r["actual"], self.PIN)

    def test_native_payload_that_moved_fails(self):
        """A b10864 payload under a profile measured on b10969 -- the exact
        case that went undetected."""
        r = self.pin("5d806aa25")
        self.assertEqual(r["status"], FAIL, r["summary"])
        self.assertEqual(r["actual"], "5d806aa25")

    def test_a_remote_host_still_skips(self):
        """The version call runs on the HARNESS host, so a remote server's path
        either does not exist here or belongs to something else entirely."""
        r = self.pin(self.PIN, host="http://10.8.0.6:11437")
        self.assertEqual(r["status"], SKIP)

    def test_no_resolvable_payload_skips_rather_than_erroring(self):
        """No lib/ollama beside the executable is 'cannot answer', not 'wrong
        payload' -- same contract as check_metal_tensor_payload."""
        r = self.pin(self.PIN, server=None)
        self.assertEqual(r["status"], SKIP)

    def test_a_resolved_path_that_does_not_exist_skips(self):
        """ollama takes the first lib/ollama DIRECTORY that exists and looks no
        further, so the resolved llama-server may genuinely be absent. Reading
        that as a payload mismatch would fail a build for being unreadable."""
        r = self.pin(self.PIN, server="/nonexistent/lib/ollama/llama-server")
        self.assertEqual(r["status"], SKIP)
        self.assertIn("no llama-server resolved", r["summary"])

    def test_a_profile_without_the_pin_still_skips(self):
        """Unchanged behaviour: a profile that declares nothing is not asserted."""
        r = self.pin(self.PIN, profile={})
        self.assertEqual(r["status"], SKIP)


class TestLlamaCppBuildNative(unittest.TestCase):
    """llama_cpp_build must read a payload that is not inside a container.

    With no container and no exec_cmd it used to build ["docker", "exec", None,
    ...] and die on the None in argv -- the same shape as the container_logs
    bug fixed in #341. payload_pin's native route needs this branch.
    """
    BANNER = ("version: 0.4.1-dev (build 1, commit 391fac164)\n"
              "built with AppleClang 21.0.0.21000334 for Darwin arm64\n")

    def fake_server(self, d, banner=None):
        p = os.path.join(d, "llama-server")
        with open(p, "w") as fh:
            fh.write("#!/bin/sh\ncat <<'EOF'\n%s\nEOF\n"
                     % (self.BANNER if banner is None else banner).rstrip("\n"))
        os.chmod(p, 0o755)
        return p

    def test_native_reads_the_sha_from_the_binary_itself(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(
                probes.llama_cpp_build(None, path=self.fake_server(d)),
                "391fac164")

    def test_native_reads_the_older_banner_format_too(self):
        """b10353 said "version: 1 (f8def7fe1)"; the fork spans both formats."""
        with tempfile.TemporaryDirectory() as d:
            p = self.fake_server(d, "version: 1 (f8def7fe1)\n")
            self.assertEqual(probes.llama_cpp_build(None, path=p), "f8def7fe1")

    def test_native_with_no_sha_raises_rather_than_returning_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.fake_server(d, "totally unrelated output\n")
            with self.assertRaises(probes.ProbeError):
                probes.llama_cpp_build(None, path=p)

    # b11081 logs a line before the version. The sha must come from the
    # `version:` line wherever it falls, and from nowhere else.
    B11081 = ("0.00.000.067 I srv  llama_server: initializing ...\n"
              "version: 0.4.1-dev (build 1, commit 161755f29)\n"
              "built with GNU 13.3.0 for Linux x86_64\n")

    def test_native_reads_past_a_log_line_before_the_version(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.fake_server(d, self.B11081)
            self.assertEqual(probes.llama_cpp_build(None, path=p), "161755f29")

    def test_a_commit_elsewhere_in_the_output_is_not_the_payloads(self):
        banner = ("0.00.000.012 I srv  loading plugin from commit 0123456aa\n"
                  "0.00.000.067 I srv  llama_server: initializing ...\n"
                  "0.00.000.068 I srv  more preamble a future bump might add\n"
                  "version: 0.4.1-dev (build 1, commit 161755f29)\n")
        with tempfile.TemporaryDirectory() as d:
            p = self.fake_server(d, banner)
            self.assertEqual(probes.llama_cpp_build(None, path=p), "161755f29")

    def test_container_route_reads_the_whole_banner(self):
        """The container route used to keep only `head -2` of the output, which
        b11081's preamble line left one line of margin. It must read it all."""
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            banner = "0.00.000.067 I srv  preamble\n" * 3 + self.B11081
            return subprocess.CompletedProcess(cmd, 0, stdout=banner, stderr="")

        with mock.patch.object(probes.subprocess, "run", side_effect=fake_run):
            self.assertEqual(probes.llama_cpp_build("ollama-canary"), "161755f29")
        self.assertNotIn("head", seen["cmd"][-1])


class TestPlatformChoicesFollowExpectations(unittest.TestCase):
    """`--platform` choices must come from the file `--expectations` names.

    They were built from the DEFAULT expectations file, so
    `--expectations other.toml --platform newthing` failed at argparse before
    the file naming that platform was ever opened. A new platform could not be
    bootstrapped without first editing the committed file — the opposite of
    what an override is for. Found while bootstrapping rocm10.
    """

    def _choices(self, argv):
        import preflight
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", argv):
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
                preflight.main()
        return buf.getvalue()

    def test_an_override_can_introduce_a_platform(self):
        with open(pathlib.Path(__file__).parent / "expectations.toml") as fh:
            src = fh.read()
        with tempfile.TemporaryDirectory() as d:
            alt = os.path.join(d, "alt.toml")
            with open(alt, "w") as fh:
                fh.write(src + '\n[profiles.zz-probe]\n'
                         'platform = "zzplatform"\n'
                         "version_pattern = '^never$'\n"
                         'patchset = []\n'
                         'arches = []\n')
            out = self._choices(["preflight.py", "--expectations", alt, "--help"])
        self.assertIn("zzplatform", out,
                      "a platform named only by --expectations was not offered")

    def test_the_default_file_does_not_offer_unknown_platforms(self):
        out = self._choices(["preflight.py", "--help"])
        self.assertNotIn("zzplatform", out)
        self.assertIn("rocm7", out)


class TestPlatformSplitRocm(unittest.TestCase):
    """`rocm` split into `rocm7`/`rocm10`, and what that must not break.

    The ollama version string does not encode the ROCm release: a 7.2.4 build
    and a 10.0.0 build of the same fold both stamp `0.34.2-dynres-<sha>`.
    `resolve_profile` matches on (platform, version_pattern) and returns the
    FIRST hit, so two profiles on one platform would have been resolved by dict
    order — silently, and with the wrong toolchain pin. Same shape as
    `mlx-cuda`: one version string, two payloads, told apart by the platform.
    """

    @classmethod
    def setUpClass(cls):
        with open(pathlib.Path(__file__).parent / "expectations.toml", "rb") as fh:
            cls.exp = tomllib.load(fh)

    def test_no_two_profiles_share_a_platform_and_pattern(self):
        """The ambiguity this split exists to prevent, asserted structurally."""
        seen = {}
        for pid, prof in self.exp["profiles"].items():
            key = (prof["platform"], prof["version_pattern"])
            self.assertNotIn(
                key, seen,
                f"{pid} and {seen.get(key)} share platform+version_pattern; "
                f"resolve_profile returns whichever comes first in dict order")
            seen[key] = pid

    def test_the_old_rocm_name_still_resolves(self):
        import preflight
        self.assertEqual(preflight.PLATFORM_ALIASES.get("rocm"), "rocm7")
        pid, prof = preflight.resolve_profile(self.exp, "rocm", "0.34.1-dynres-16649e8c")
        self.assertEqual(prof["platform"], "rocm7")
        self.assertEqual(pid, "rocm-0-34-1-dynres")

    def test_no_profile_is_left_on_the_bare_rocm_platform(self):
        stale = [p for p, v in self.exp["profiles"].items() if v["platform"] == "rocm"]
        self.assertEqual(stale, [], f"{stale} still on the pre-split platform name")

    def test_recorded_runs_under_the_old_name_land_in_the_renamed_row(self):
        """A run records the name it was measured under; those are not rewritten."""
        run = {"meta": {"platform": "rocm", "version": "0.34.1-dynres-16649e8c",
                        "image_tag": "0.34.1-dynres-16649e8c"},
               "checks": [{"name": "version", "status": "PASS"}]}
        with tempfile.TemporaryDirectory() as d:
            fp = os.path.join(d, "run.json")
            with open(fp, "w") as fh:
                json.dump(run, fh)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                release_matrix.main([fp])
            out = buf.getvalue()
        # the legacy run must not appear as its own surface...
        self.assertNotRegex(out, r"\|\s\*\*rocm\*\*\s\|",
                            "legacy 'rocm' run became its own surface row")
        # ...and rocm7 must not read "not run" while that measurement exists
        rocm7 = [l for l in out.splitlines() if "**rocm7**" in l]
        self.assertTrue(rocm7, "rocm7 row missing entirely")
        self.assertIn("0.34.1-dynres-16649e8c", rocm7[0],
                      f"rocm7 row did not pick up the legacy run: {rocm7[0]}")

    def test_rocm10_is_listed_even_with_no_run(self):
        """Absence is shown, never assumed green — the SURFACES contract."""
        self.assertIn("rocm10", release_matrix.SURFACES)
        self.assertIn("rocm7", release_matrix.SURFACES)


# The main block must stay at the END of the file: unittest.main() runs the
# classes defined ABOVE it, so a class appended after it silently never runs
# as a script — which is exactly what happened to PoisonNodeCorroboration's
# six tests between #230 and this line (58 defined, 52 collected).
if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestTextBaselineCalibration(unittest.TestCase):
    """checks.text_baseline: the in-image prefix every image count is read against.

    2026-10-14, CUDA production on v0.40.3: a client's gemma4 q8 shared the GPU, some
    gemma4 q4 launches got -b 1024 (image_max_tokens capped 1120 -> 1024), and the three
    calibration requests mixed caps. The prefix read -554, the check still said PASS,
    and gemma4's ladder and pinned budget then failed by a constant +573 for a reason
    that was not theirs. A negative prefix is now an ERROR that names itself.
    """

    DETAIL = {"size_a": "256x144", "size_b": "512x288", "one_a": 1121, "one_b": 1121}

    def rec(self, baseline, text_only, both):
        return checks.text_baseline(baseline, text_only, dict(self.DETAIL, both=both), "gemma4")

    def test_the_production_calibration_is_an_error(self):
        r = self.rec(-554, 19, 2796)
        self.assertEqual(r["status"], checks.ERROR)
        self.assertEqual(r["actual"], -554)
        self.assertIn("negative prefix is impossible", r["summary"])
        self.assertEqual(r["calibration"], {"one_a": 1121, "one_b": 1121, "both": 2796})

    def test_a_clean_calibration_passes_and_keeps_its_counts(self):
        r = self.rec(19, 19, 2223)
        self.assertEqual(r["status"], PASS)
        self.assertEqual(r["actual"], 19)
        self.assertEqual(r["calibration"]["both"], 2223)
        self.assertNotIn("MUST NOT", r["summary"])

    def test_a_text_only_skew_still_passes_with_its_warning(self):
        r = self.rec(19, 20, 2223)   # nemotron: text-only is +1 (B8)
        self.assertEqual(r["status"], PASS)
        self.assertIn("text-only is +1 and MUST NOT be used (B8)", r["summary"])

    def test_a_zero_prefix_is_not_refused(self):
        self.assertEqual(self.rec(0, 0, 2242)["status"], PASS)
