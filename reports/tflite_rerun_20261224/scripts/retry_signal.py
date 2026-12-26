"""Resume the two missing Signal ImVisible V3 evaluations, preserving original evaluator identity."""
import sys
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
import evaluate_branch_tflite as ev
original=ev.reference_row
def reference(local,job,filename):
    if job.run=="signal_imvisible_mixing_v1/gt_raw/mixed-batch" and filename=="external_test_results.csv":
        path=local/Path(job.run).parent/filename
        rows=[row for row in ev.read_rows(path) if row["model"]=="mixed-batch" and int(row["seed"])==job.seed and int(row["selected_epoch"])==job.selected_epoch]
        if len(rows)!=1:raise ValueError(f"Ambiguous matching mixed-batch reference: {job.seed}")
        assert sum(int(rows[0][f"light_{label}_support"]) for label in ev.EXTERNAL_COUNTS)==1044
        return rows[0]
    return original(local,job,filename)
if __name__=="__main__":
    ev.reference_row=reference
    ev.main()
