from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import evaluate
from metrics import aggregate, fixture_oracle, grouped_bootstrap, homologous_anchors, interval_union_length, score_pair
from prepare import _neighborhood, generate_reference, make_fixtures, mutate

ROOT = Path(__file__).resolve().parents[1]


def python_syncmers(sequence: str, s: int) -> set[int]:
    ranks = [(hashlib.sha256(sequence[i:i+s].encode()).digest(), sequence[i:i+s])
             for i in range(len(sequence) - s + 1)]
    selected = set()
    for start in range(max(0, len(sequence) - 20)):
        minimum = min(range(21 - s + 1), key=lambda offset: ranks[start + offset])
        if minimum in (0, 21 - s): selected.add(start)
    return selected


class MetricTests(unittest.TestCase):
    def test_arithmetic_examples(self):
        def loss(h, c, starts, seeds): return (h-c)/h + seeds/starts
        self.assertEqual(loss(4000, 3000, 8000, 1000), 0.375)
        self.assertEqual(loss(4000, 3200, 8000, 1000), 0.325)
        self.assertEqual(loss(4000, 3000, 8000, 800), 0.35)

    def test_interval_union(self):
        self.assertEqual(interval_union_length([]), 0)
        self.assertEqual(interval_union_length([0, 1]), 22)
        self.assertEqual(interval_union_length([0, 30]), 42)

    def test_mean_of_ratios_not_pooled(self):
        rows = [dict(loss=0.0, coverage_fraction=1.0, uncovered_fraction=0.0, density=0.0,
                     nX=0,nY=0,H=1,C=1,anchor_count=1),
                dict(loss=1.0, coverage_fraction=0.0, uncovered_fraction=1.0, density=0.0,
                     nX=0,nY=0,H=99,C=0,anchor_count=0)]
        self.assertEqual(aggregate(rows)["mean_loss"], 0.5)
        self.assertNotEqual(aggregate(rows)["mean_loss"], 0.99)

    def test_fixture_oracle_and_production_on_fixed_sets(self):
        lines, fixtures = make_fixtures()
        for fixture in fixtures:
            x, y = lines[fixture["x_line"]], lines[fixture["y_line"]]
            sx, sy = set(range(len(x)-20)), set(range(len(y)-20))
            anchors, covered = fixture_oracle(x, y, fixture["map"], sx, sy)
            production = score_pair(x, y, fixture["map"], sx, sy)
            self.assertEqual(production["anchors"], anchors)
            self.assertEqual(production["C"], covered)
        identical = fixtures[0]
        x, y = lines[0], lines[1]
        self.assertEqual(fixture_oracle(x, y, identical["map"], {0,1}, {0,1})[1], 22)
        repeat = fixtures[-1]
        self.assertEqual(fixture_oracle(lines[8], lines[9], repeat["map"], {0}, {42}), ([], 0))

    def test_indels_break_crossing_anchors(self):
        lines, fixtures = make_fixtures()
        insertion = fixtures[2]; x, y = lines[4], lines[5]
        anchors, _ = fixture_oracle(x, y, insertion["map"], set(range(len(x)-20)), set(range(len(y)-20)))
        self.assertFalse(any(i <= 40 < i + 20 for i, _ in anchors))
        deletion = fixtures[3]; x, y = lines[6], lines[7]
        anchors, _ = fixture_oracle(x, y, deletion["map"], set(range(len(x)-20)), set(range(len(y)-20)))
        self.assertFalse(any(i <= 40 < i + 21 for i, _ in anchors))

    def test_broken_scorers_disagree(self):
        lines, fixtures = make_fixtures(); repeat = fixtures[-1]
        correct = fixture_oracle(lines[8], lines[9], repeat["map"], {0}, {42})
        equality_only = ([(0,42)] if lines[8][:21] == lines[9][42:63] else [], 21)
        self.assertNotEqual(correct, equality_only)
        self.assertNotEqual(interval_union_length([0,1]), 42)  # naive interval sum
        insertion = fixtures[2]
        x,y=lines[4],lines[5]
        correct_anchors,_=fixture_oracle(x,y,insertion["map"],set(range(len(x)-20)),set(range(len(y)-20)))
        string_only=[(i,j) for i in range(len(x)-20) for j in range(len(y)-20) if x[i:i+21]==y[j:j+21]]
        self.assertNotEqual(correct_anchors,string_only)

    def test_bootstrap_pairing(self):
        values = [float(i % 7) / 10 for i in range(288)]
        self.assertEqual(grouped_bootstrap(values, values), (0.0, 0.0))
        self.assertFalse(grouped_bootstrap(values, values)[1] < 0)


class PreparationTests(unittest.TestCase):
    def test_generation_is_deterministic_and_event_maps_consistent(self):
        self.assertEqual(generate_reference(0,0), generate_reference(0,0))
        for c in range(3):
            reference = generate_reference(c, 1, 200)
            descendant, mapping = mutate(reference, c, 1, 2)
            self.assertEqual(len(mapping), 200)
            retained = [value for value in mapping if value >= 0]
            self.assertEqual(retained, sorted(set(retained)))
            self.assertTrue(all(value < len(descendant) for value in retained))

    def test_boundary_neighborhoods(self):
        sequence = "A" * 100
        left, left_center = _neighborhood(sequence, 0)
        right, right_center = _neighborhood(sequence, 79)
        self.assertEqual((len(left), left_center), (41, 0))
        self.assertEqual((len(right), right_center), (41, 20))


class ContractTests(unittest.TestCase):
    def parse(self, text: str, sequences: list[str]):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"out"; path.write_text(text)
            return evaluate.parse_output(path, sequences)

    def test_empty_line_is_record_but_missing_line_is_not(self):
        self.assertEqual(self.parse("\n", ["A"*21]), [set()])
        with self.assertRaises(evaluate.EvaluationError): self.parse("", ["A"*21])

    def test_invalid_outputs_rejected(self):
        for text in ("-1\n", "1\n", "0 0\n", "x\n", "0", "\n\n", "\r\n"):
            with self.subTest(text=text), self.assertRaises(evaluate.EvaluationError):
                self.parse(text, ["A"*21])

    def test_phase_and_batch_order_fail_semantic_checks(self):
        self.assertFalse(evaluate.local_membership_agrees([{0}], [[0,0]], [True]))
        original=[{0},set()]; reversed_bad=[set(),set()]
        self.assertNotEqual(original,list(reversed(reversed_bad)))

    def test_global_sequence_property_fails_isolated_probe(self):
        # A selector gated on full-sequence length can agree on the 21-mer but
        # must disagree when that occurrence is called in its <=61-base probe.
        original = [{0}]
        self.assertFalse(evaluate.local_membership_agrees(original, [[0]], [False]))

    def test_crash_build_failure_and_short_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            cwd=Path(directory)
            for command in (["sh","-c","exit 7"],["c++",str(cwd/"missing.cpp")]):
                with self.assertRaises(evaluate.EvaluationError):
                    evaluate.controlled_process(command,cwd)
            old=evaluate.LIMIT_SECONDS
            try:
                evaluate.LIMIT_SECONDS=0.01
                with self.assertRaises(evaluate.EvaluationError):
                    evaluate.controlled_process(["sh","-c","sleep 1"],cwd)
            finally: evaluate.LIMIT_SECONDS=old

    def test_mock_digest_collision_uses_word_then_leftmost(self):
        digest=b"x"*32
        ranks=[(digest,"T"),(digest,"A"),(digest,"A")]
        self.assertEqual(min(range(3),key=lambda i:ranks[i]),1)

    def test_failure_result_is_finite_noncompetitive(self):
        result=evaluate.empty_result("broken","crash")
        self.assertFalse(result["correct"]); self.assertEqual(result["combined_score"],3.0)
        self.assertTrue(math.isfinite(result["combined_score"]))

    def test_missing_data_overwrites_old_success(self):
        old=evaluate.RESULTS
        with tempfile.TemporaryDirectory() as directory:
            evaluate.RESULTS=Path(directory)/"results.json"
            evaluate.atomic_json(evaluate.RESULTS,{"correct":True,"combined_score":0.1})
            evaluate.run_command(ROOT/"baseline_method",Path(directory)/"missing")
            result=json.loads(evaluate.RESULTS.read_text())
            self.assertFalse(result["correct"]); self.assertEqual(result["combined_score"],3.0)
        evaluate.RESULTS=old


class NativeBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.binary=Path(cls.temp.name)/"selector"
        subprocess.run(["c++","-O2","-std=c++17",str(ROOT/"baseline_method/main.cpp"),"-o",str(cls.binary)],check=True)

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def run_selector(self,sequences,s):
        directory=Path(self.temp.name); inp=directory/"input"; out=directory/"output"; cfg=directory/"config"
        inp.write_text("".join(x+"\n" for x in sequences)); cfg.write_text(json.dumps({"s":s}))
        subprocess.run([str(self.binary),"--input",str(inp),"--output",str(out),"--config",str(cfg)],check=True)
        return evaluate.parse_output(out,sequences)

    def test_selection_matches_python_oracle_all_s(self):
        lines,_=make_fixtures(); sequences=lines+["A"*80,"ACGT"*30]
        for s in (7,9,11,13,15,17,19):
            self.assertEqual(self.run_selector(sequences,s),[python_syncmers(x,s) for x in sequences])

    def test_sha_vectors_and_fixture_smers(self):
        source=Path(self.temp.name)/"hash.cpp"; binary=Path(self.temp.name)/"hash"
        source.write_text('#include "sha256.h"\n#include <iomanip>\n#include <iostream>\n#include <string>\nint main(){std::string s;while(std::getline(std::cin,s)){for(auto b:sha256(s))std::cout<<std::hex<<std::setw(2)<<std::setfill(\'0\')<<(int)b;std::cout<<"\\n";}}')
        subprocess.run(["c++","-std=c++17","-I",str(ROOT/"baseline_method"),str(source),"-o",str(binary)],check=True)
        lines,_=make_fixtures(); words=["","abc"]
        for s in (7,9,11,13,15,17,19):
            words.extend(line[i:i+s] for line in lines for i in range(len(line)-s+1))
        completed=subprocess.run([str(binary)],input="\n".join(words)+"\n",text=True,capture_output=True,check=True)
        self.assertEqual(completed.stdout.splitlines(),[hashlib.sha256(word.encode()).hexdigest() for word in words])

    def test_homopolymer_leftmost_and_no_reverse_complement_canonicalization(self):
        sequence="A"*60
        self.assertEqual(self.run_selector([sequence],11)[0],set(range(40)))
        sequence="ACGTTGCAACGTAGCTTACGAGGGGGGGGGGGGGGGGGGGGG"
        reverse_complement=sequence.translate(str.maketrans("ACGT","TGCA"))[::-1]
        # The implementation is independently applied forward; no symmetry is imposed.
        self.assertEqual(self.run_selector([sequence],11)[0],python_syncmers(sequence,11))
        self.assertEqual(self.run_selector([reverse_complement],11)[0],python_syncmers(reverse_complement,11))


if __name__ == "__main__": unittest.main()
