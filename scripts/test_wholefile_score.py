import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = importlib.util.spec_from_file_location("wholefile_score", os.path.join(_HERE, "wholefile_score.py"))
wholefile_score = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wholefile_score)
_SPEC2 = importlib.util.spec_from_file_location("test_usable_score", os.path.join(_HERE, "test_usable_score.py"))
tus = importlib.util.module_from_spec(_SPEC2)
_SPEC2.loader.exec_module(tus)

from swebench_docker.constants import ANY_TESTS_PASSED, TESTS_CONFIG, TESTS_PASSED, UNFILTERED_TESTS_FAILED  # noqa: E402

classify_file = wholefile_score.classify_file
usable_score = wholefile_score.usable_score


def whole_file(*mutation, coverage="\nCoverageLOG: 61.5%\n", started=True):
    """A passing sample of a MUTATION_SCOPE=file run, in the order run_tests_task and
    run_mutation_testing log it: whole-file coverage, then the target function's coverage,
    then mutation."""
    messages = ["TestsTime: 12.3", f"\n{TESTS_PASSED}\n"]
    if coverage:
        messages += [coverage, "\nFunctionCoverageLOG: 80.0%\n"]
    if started:
        messages.append("Running mutation testing")
    messages += list(mutation)
    messages += [f"\n{ANY_TESTS_PASSED}\n", "Test script run successful", UNFILTERED_TESTS_FAILED]
    return tus.block(*messages)


FINISHED = ("\nMutationNum: 40", "\nMutationLOG: 72.5%", "\nMutationUncertainty: 3.1",
            "\nFunctionMutationLOG: 50.0%", "\nFunctionMutationNum: 4", "\nFunctionMutationTotal: 4")
# _run_cosmic_ray_exec logs MutationTimeout, then run_mutation_testing still runs cr-rate on
# the mutants that finished and logs a MutationLOG from them.
TIMED_OUT = ("MutationTimeout",) + FINISHED


def outcome(block):
    return usable_score.classify(block)[0]


def both(block):
    return classify_file(block, outcome(block))


class TestClassifyFile(unittest.TestCase):
    def test_finished_whole_file_run_gives_both_values(self):
        self.assertEqual(both(whole_file(*FINISHED)), (("score", 61.5), ("score", 72.5)))

    def test_a_timed_out_run_keeps_coverage_but_its_mutation_log_is_unknown(self):
        # The regression this script exists for: a MutationLOG number after a timeout is
        # cr-rate's estimate from the finished mutants, not a whole-file measurement.
        self.assertEqual(both(whole_file(*TIMED_OUT)),
                         (("score", 61.5), ("unknown_mutation_incomplete", None)))

    def test_function_lines_are_never_read_as_whole_file_lines(self):
        block = whole_file("\nFunctionMutationLOG: 50.0%", "\nFunctionMutationNum: 4",
                           "\nFunctionMutationTotal: 4", coverage=None)
        cov, mut = both(block)
        self.assertEqual(cov, ("unknown_no_coverage", None))
        self.assertEqual(mut, ("unknown_mutation_killed", None))

    def test_mutation_fail_is_unknown(self):
        cov, mut = both(whole_file("\nMutationFAIL"))
        self.assertEqual(mut, ("unknown_mutation_failed", None))
        cov, mut = both(whole_file("\nMutationFAIL: harness step timed out after 60s: cosmic-ray init\n"))
        self.assertEqual(mut, ("unknown_mutation_failed", None))
        self.assertEqual(cov, ("score", 61.5))

    def test_coverage_failure_leaves_both_unknown(self):
        block = whole_file(coverage="\nCoverageFAIL:a.py no coverage.json written\n", started=False)
        self.assertEqual(both(block), (("unknown_no_coverage", None), ("unknown_not_started", None)))

    def test_samples_that_score_zero_are_zero_for_both(self):
        for block in (tus.NO_TEST_PASSED, tus.SUITE_FAILED, tus.TEST_TIMEOUT):
            self.assertEqual(both(block), (("zero", 0.0), ("zero", 0.0)), block)
        not_executed = whole_file(coverage="\nCoverageFAIL:a.py not found in coverage data\n", started=False)
        self.assertEqual(outcome(not_executed), "zero_target_not_executed")
        self.assertEqual(both(not_executed), (("zero", 0.0), ("zero", 0.0)))

    def test_a_suite_that_never_passed_for_a_harness_reason_is_unknown(self):
        self.assertEqual(both(tus.HARNESS_ERROR)[0][0], "unknown_harness_error")
        cut = tus.block("TestsTime: 12.3")
        self.assertEqual(both(cut), (("unknown_cut_off", None), ("unknown_cut_off", None)))

    def test_mutation_started_but_nothing_logged_is_unknown(self):
        self.assertEqual(both(whole_file())[1], ("unknown_mutation_killed", None))

    def test_a_failed_function_score_does_not_make_the_whole_file_values_unknown(self):
        block = whole_file("\nMutationNum: 40", "\nMutationLOG: 72.5%",
                           "\nFunctionMutationFAIL: subprocess exited 1, boom\n")
        self.assertEqual(outcome(block), "unknown_function_score_failed")
        self.assertEqual(both(block), (("score", 61.5), ("score", 72.5)))


def row(arm, instance, sample, cov_o, cov, mut_o, mut, passed=1):
    return {"run": "M", "arm": arm, "instance": instance, "repo": instance.rsplit("-", 2)[0],
            "sample": sample, "outcome": "score", "passed": passed, "func_total": 4.0,
            "func_done": 4.0, "count_outcome": "counted", "target_count": 4.0,
            "cov_outcome": cov_o, "cov": cov, "mut_outcome": mut_o, "mut": mut}


class TestAnalyse(unittest.TestCase):
    A, B, C = "django__django-1-1", "django__django-2-2", "sympy__sympy-3-3"

    def rows(self):
        rs = []
        for i, (ins, kg) in {self.A: (40.0, 50.0), self.B: (60.0, 50.0), self.C: (10.0, 30.0)}.items():
            for s in range(2):
                rs.append(row("instruct", i, s, "score", ins, "score", ins))
                rs.append(row("kg_only", i, s, "score", kg, "score", kg))
        return rs

    def test_usable_and_both_pass_with_complete_samples(self):
        res = wholefile_score.analyse(self.rows(), 2, {self.A, self.B, self.C})["M"]
        u = res["mut"]["usable"]
        self.assertEqual(u["instances"], 3)
        self.assertAlmostEqual(u["mean_d"], (10 - 10 + 20) / 3)
        self.assertEqual(res["mut"]["both_pass"]["instances"], 3)

    def test_any_unknown_leaves_the_instance_out_of_usable_but_not_coverage(self):
        rs = self.rows()
        rs[0] = row("instruct", self.A, 0, "score", 40.0, "unknown_mutation_incomplete", None)
        res = wholefile_score.analyse(rs, 2, {self.A, self.B, self.C})["M"]
        self.assertEqual(res["mut"]["usable"]["instances"], 2)
        self.assertEqual(res["cov"]["usable"]["instances"], 3)
        # Unknown as 0: A's instruct mean is (0 + 40) / 2.
        z = res["mut"]["usable_unknown_as_zero"]
        self.assertEqual(z["instances"], 3)
        self.assertAlmostEqual(z["instruct"], (20 + 60 + 10) / 3)
        # Both-pass uses A's one measured instruct sample.
        self.assertEqual(res["mut"]["both_pass"]["instances"], 3)
        self.assertEqual(res["completion"]["instruct"], {"started": 6, "finished": 5})

    def test_zero_counts_in_usable_and_not_in_both_pass(self):
        rs = self.rows()
        for s in range(2):
            rs[[n for n, r in enumerate(rs) if r["arm"] == "kg_only" and r["instance"] == self.C][s]] = \
                row("kg_only", self.C, s, "zero", 0.0, "zero", 0.0, passed=0)
        res = wholefile_score.analyse(rs, 2, {self.A, self.B, self.C})["M"]
        self.assertEqual(res["mut"]["usable"]["instances"], 3)
        self.assertAlmostEqual(res["mut"]["usable"]["kg_only"], (50 + 50 + 0) / 3)
        self.assertEqual(res["mut"]["both_pass"]["instances"], 2)

    def test_only_sample_ids_count_and_dev_overlap_is_refused(self):
        res = wholefile_score.analyse(self.rows(), 2, {self.A, self.B})["M"]
        self.assertEqual(res["in_both_arms"], 2)
        self.assertEqual(res["logged_outside_sample"], 1)
        with self.assertRaises(SystemExit):
            wholefile_score.analyse(self.rows(), 2, {self.A}, dev={self.A})

    def test_an_instance_without_target_mutants_is_not_eligible(self):
        rs = [dict(r, target_count=0.0) if r["instance"] == self.C else r for r in self.rows()]
        res = wholefile_score.analyse(rs, 2, {self.A, self.B, self.C})["M"]
        self.assertEqual(res["status"], {"eligible": 2, "no target mutants": 1})
        self.assertEqual(res["mut"]["usable"]["instances"], 2)


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.ids = ["django__django-1-1", "django__django-2-2"]
        for arm, blocks in (("instruct", [whole_file(*FINISHED), whole_file(*TIMED_OUT)]),
                            ("kg_only", [whole_file(*FINISHED), tus.NO_TEST_PASSED])):
            for i in self.ids:
                tus.write_log(self.tmp, arm, i, blocks, before=tus.counted(4))
        self.sample = os.path.join(self.tmp, "ids.txt")
        with open(self.sample, "w") as f:
            f.write("\n".join(self.ids) + "\n")

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            wholefile_score.main(list(argv))
        return out.getvalue()

    def test_logs_to_csv_and_back_give_the_same_result(self):
        csv_path, j1, j2 = (os.path.join(self.tmp, n) for n in ("w.csv", "a.json", "b.json"))
        runs = [f"M:{arm}:{os.path.join(self.tmp, arm)}" for arm in usable_score.ARMS]
        text = self.run_main("--out", csv_path, "--k", "2", "--sample-ids", self.sample, "--json", j1, *runs)
        self.assertIn("Run identity: NOT checked", text)
        self.run_main("--from-csv", csv_path, "--k", "2", "--sample-ids", self.sample, "--json", j2)
        with open(j1) as f1, open(j2) as f2:
            a, b = json.load(f1), json.load(f2)
        self.assertEqual(a, b)
        m = a["M"]["mut"]
        # instruct: sample 1 timed out -> unknown -> both instances out of usable mutation.
        self.assertEqual(m["usable"]["instances"], 0)
        # Unknown as 0: instruct (72.5 + 0) / 2, kg_only (72.5 + 0) / 2.
        self.assertAlmostEqual(m["usable_unknown_as_zero"]["mean_d"], 0.0)
        c = a["M"]["cov"]["usable"]
        self.assertEqual(c["instances"], 2)
        self.assertAlmostEqual(c["instruct"], 61.5)
        self.assertAlmostEqual(c["kg_only"], 61.5 / 2)


if __name__ == "__main__":
    unittest.main()


class TestIdentity(unittest.TestCase):
    """The run-identity check is usable_score's, reached through this script's main. The
    fixture is test_usable_score's, without re-running its tests here."""

    MODEL, A, B, SOURCE = (tus.TestRunIdentity.MODEL, tus.TestRunIdentity.A,
                           tus.TestRunIdentity.B, tus.TestRunIdentity.SOURCE)
    identity = tus.TestRunIdentity.identity
    setUp = tus.TestRunIdentity.setUp
    write_run = tus.TestRunIdentity.write_run

    def main_args(self, kg_identity):
        out = os.path.join(self.tmp, "w.csv")
        ids = os.path.join(self.tmp, "ids.txt")
        with open(ids, "w") as f:
            f.write(f"{self.A}\n{self.B}\n")
        args = ["--out", out, "--k", "2", "--sample-ids", ids, "--source", json.dumps(self.SOURCE),
                "--identity", "M:instruct:" + json.dumps(self.identity("instruct")),
                "--identity", "M:kg_only:" + json.dumps(kg_identity)]
        args += [f"M:{arm}:{os.path.join(self.tmp, 'logs', arm)}" for arm in usable_score.ARMS]
        return out, args

    def test_checked_identity_writes_the_csv(self):
        out, args = self.main_args(self.identity("kg_only"))
        with contextlib.redirect_stdout(io.StringIO()) as s:
            wholefile_score.main(args)
        self.assertIn("every scored log traced", s.getvalue())
        self.assertTrue(os.path.exists(out))

    def test_a_failed_check_writes_nothing(self):
        out, args = self.main_args(dict(self.identity("kg_only"), kg_prompts_md5="bbb"))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                wholefile_score.main(args)
        self.assertFalse(os.path.exists(out))
