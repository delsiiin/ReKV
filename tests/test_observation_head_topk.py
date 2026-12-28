import json
from pathlib import Path
import shutil
import subprocess
import unittest

from observation.plot_head_retrieval import (ACTUAL, ACTUAL_ONLY, BOTH, EVICTED, HEAD_EVICTED, HEAD_ONLY,
                                            NEITHER, RECENT, head_overlap_labels, selection_matrix)


class IndependentHeadSelectionTests(unittest.TestCase):
    # The first GQA group selects frame 10 only after adding both Query heads.
    # The second ties on 30 and 20; the recorded candidate order puts 30 first.
    trace = dict(kv_heads=2, recent_frame_ids=[90])
    layer = dict(frame_ids=[40, 10, 30, 20], selected_frame_ids=[30, 90],
                 scores=[[100, -90, 0, 0], [-100, 100, 9, 0], [0, 0, 4, 4], [0, 0, 4, 4]])
    positions = {10: 0, 20: 1, 30: 2, 40: 3, 50: 4, 90: 5}

    def test_export_uses_recorded_selection_and_candidate_order(self):
        actual, head0, head1 = selection_matrix(self.layer, self.trace, self.positions).tolist()
        self.assertEqual(actual, [NEITHER, NEITHER, ACTUAL, NEITHER, EVICTED, RECENT])
        self.assertEqual(head0, [HEAD_ONLY, NEITHER, ACTUAL_ONLY, NEITHER, EVICTED, RECENT])
        self.assertEqual(head1, [NEITHER, NEITHER, BOTH, NEITHER, EVICTED, RECENT])
        observed = dict(self.layer, selected_frame_ids=[20, 90])
        self.assertEqual(selection_matrix(observed, self.trace, self.positions)[2].tolist(),
                         [NEITHER, ACTUAL_ONLY, HEAD_ONLY, NEITHER, EVICTED, RECENT])

    def test_recent_only_and_fewer_candidates_than_budget(self):
        empty = dict(frame_ids=[], selected_frame_ids=[90], scores=[[], [], [], []])
        self.assertEqual(selection_matrix(empty, self.trace, {90: 0}).tolist(), [[RECENT]] * 3)
        all_selected = dict(self.layer, selected_frame_ids=[*self.layer['frame_ids'], 90])
        cells = selection_matrix(all_selected, self.trace, self.positions)
        self.assertEqual(cells[1:].tolist(), [[BOTH, BOTH, BOTH, BOTH, EVICTED, RECENT]] * 2)

    def test_overlap_labels_include_protected_and_handle_empty_picks(self):
        cells = selection_matrix(self.layer, self.trace, self.positions)
        self.assertEqual(head_overlap_labels(cells), ['Actual', 'KV 0   50.00% | 0.00%', 'KV 1   100.00% | 100.00%'])
        empty = dict(frame_ids=[], selected_frame_ids=[90], scores=[[], [], [], []])
        self.assertEqual(head_overlap_labels(selection_matrix(empty, self.trace, {90: 0}))[1], 'KV 0   100.00% | —')
        no_picks = selection_matrix(dict(empty, selected_frame_ids=[]), dict(self.trace, recent_frame_ids=[]), {90: 0})
        self.assertEqual(head_overlap_labels(no_picks)[1], 'KV 0   — | —')

    @unittest.skipUnless(shutil.which('gjs'), 'GJS unavailable')
    def test_browser_head_sets_and_overlap(self):
        source = (Path(__file__).resolve().parents[1] / 'observation/dist/head-retrieval.js').read_text()
        script = """
const $ = () => ({addEventListener() {}});
const document = {addEventListener() {}};
""" + source + """
const result = compareKvHeadTopk(%s, %s);
print(JSON.stringify(result.heads.map(h => [[...h.picked], h.common, h.headOnly, h.actualOnly])));
print([formatHeadOverlap(29, 32), formatHeadOverlap(0, 1), formatHeadOverlap(0, 0)].join(' '));
""" % (json.dumps(self.layer), json.dumps(self.trace))
        result = subprocess.run(['gjs', '-c', script], check=True, capture_output=True, text=True)
        sets, labels = result.stdout.splitlines()
        self.assertEqual(json.loads(sets), [[[10], [], [10], [30]], [[30], [30], [], []]])
        self.assertEqual(labels, '90.63%（29/32） 0.00%（0/1） —（0/0）')

    def test_per_head_budget_selection_matrix_and_head_eviction(self):
        layer = dict(
            frame_ids=[10, 20, 30, 40],
            selected_frame_ids=[10, 30, 90],
            selected_by_head=[[10, 30, 90], [30, 90]],
            budget_tokens=512,
            sink_tokens=10,
            head_token_counts={'10': [100, 0], '20': [90, 90], '30': [80, 80], '40': [70, 70], '90': [196, 196]},
            scores=[[0, 0, 0, 0]] * 4,
        )
        cells = selection_matrix(layer, self.trace, self.positions).tolist()
        # positions: 10->0, 20->1, 30->2, 40->3, 50->4 (whole evicted), 90->5 (recent)
        self.assertEqual(cells[0], [ACTUAL, NEITHER, ACTUAL, NEITHER, EVICTED, RECENT])
        self.assertEqual(cells[1], [HEAD_ONLY, NEITHER, BOTH, NEITHER, EVICTED, RECENT])
        self.assertEqual(cells[2], [HEAD_EVICTED, NEITHER, BOTH, NEITHER, EVICTED, RECENT])
        if shutil.which('gjs'):
            source = (Path(__file__).resolve().parents[1] / 'observation/dist/head-retrieval.js').read_text()
            script = """
const $ = () => ({addEventListener() {}});
const document = {addEventListener() {}};
""" + source + """
const res = compareKvHeadTopk(%s, %s);
print(JSON.stringify({
  mode: res.mode,
  budget: res.budgetTokens,
  sharedAll: [...res.sharedAll],
  heads: res.heads.map(h => ({picked: [...h.picked], evicted: [...h.evicted], usedTokens: h.usedTokens})),
}));
""" % (json.dumps(layer), json.dumps(self.trace))
            out = subprocess.run(['gjs', '-c', script], check=True, capture_output=True, text=True).stdout.strip()
            parsed = json.loads(out)
            self.assertEqual(parsed['mode'], 'per_head_budget')
            self.assertEqual(parsed['budget'], 512)
            self.assertEqual(parsed['sharedAll'], [30])
            self.assertEqual(parsed['heads'][0], {'picked': [10, 30], 'evicted': [], 'usedTokens': 386})
            self.assertEqual(parsed['heads'][1], {'picked': [30], 'evicted': [10], 'usedTokens': 286})
