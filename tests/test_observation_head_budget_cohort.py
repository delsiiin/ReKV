"""The aggregate panels and drill-down must use the same held-out video prefix."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest


class HeadBudgetCohortTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gjs'), 'GJS unavailable')
    def test_cohort_changes_every_panel_and_clamps_drill_down(self):
        source = (Path(__file__).resolve().parents[1]/'observation/dist/head-budget-cohort.js').read_text()
        case = """
const data={samples:[{video_id:'A'},{video_id:'B'},{video_id:'C'}],summary:{coverage:{retained_history_mass:{}}}};
const run={calibration:4}, nodes={}, seen=[];
const el=id=>nodes[id]??={replaceChildren(){this.items=[];}};
function addOptions(node,values){node.items=values;}
function render(){}
function showRetained(){}
subsetCoverage=s=>seen.push(s.map(d=>d.video_id).join(''));
subsetSwaps=s=>seen.push(s.map(d=>d.video_id).join(''));
subsetPolicies=s=>seen.push(s.map(d=>d.video_id).join(''));
el('sample').value=2;
el('cohortCount').value=2;
updateCohort();
print(JSON.stringify([seen,el('sample').value,el('sample').items,el('coverageAll').hidden,el('swapsSubset').hidden]));
el('cohortCount').value=3; updateCohort();
print(JSON.stringify([el('sample').items.length,el('policiesAll').hidden,el('policiesSubset').hidden]));
print(JSON.stringify([meanInterval([.2]),meanInterval([-1,1]),meanInterval([-1,1])]));
"""
        result = subprocess.run(['gjs','-c',source+case], capture_output=True, text=True, check=True)
        subset, full, intervals = map(json.loads, result.stdout.splitlines())
        self.assertEqual(subset, [['AB']*3, 1, ['1 · A','2 · B'], True, False])
        self.assertEqual(full, [3, False, True])
        self.assertEqual(intervals[0], {'mean': .2})
        self.assertEqual(intervals[1:], [{'mean': 0, 'low': -1, 'high': 1}]*2)
