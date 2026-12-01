"""I verify multiclass metrics and conditional probability composition."""

import unittest
import numpy as np

from src.experiment_evaluation import LABELS, classification_metrics, compose_hierarchy, outer_evaluation


class EvaluationTests(unittest.TestCase):
    def test_metrics_against_hand_calculated_confusion(self):
        true = [LABELS[i] for i in [0,0,1,1,1,2]]
        pred = [LABELS[i] for i in [0,1,1,1,2,2]]
        m = classification_metrics(true,pred)
        self.assertEqual(m["confusion_count"],[[1,1,0],[0,2,1],[0,0,1]])
        np.testing.assert_allclose(m["confusion_row_normalized"],[[.5,.5,0],[0,2/3,1/3],[0,0,1]])
        self.assertAlmostEqual(m["macro_recall"],(.5+2/3+1)/3)
        self.assertEqual(m["balanced_accuracy"],m["macro_recall"])
        self.assertAlmostEqual(m["macro_f1"],(2/3+2/3+2/3)/3)
        self.assertEqual(m["per_class"][LABELS[1]]["support"],3)

    def test_missing_predicted_class_zero_division_and_invalid_labels(self):
        m = classification_metrics(LABELS,[LABELS[0]]*3)
        self.assertEqual(m["per_class"][LABELS[2]]["precision"],0)
        for true,pred in [([],[]),(["unknown"],["unknown"]),([LABELS[0]],[LABELS[0]]),
                          (LABELS,LABELS[:2]),(LABELS,["unknown"]*3)]:
            with self.assertRaises(ValueError): classification_metrics(true,pred)

    def test_hierarchy_exact_endpoints_and_probability_sum(self):
        actual = compose_hierarchy([0,1,1,.6],[.2,1,0,.25])
        np.testing.assert_allclose(actual,[[1,0,0],[0,1,0],[0,0,1],[.4,.15,.45]])
        rng = np.random.default_rng(42)
        a = compose_hierarchy(rng.random(100),rng.random(100))
        np.testing.assert_allclose(a.sum(1),1)
        self.assertTrue(np.isfinite(a).all())

    def test_hierarchy_rejects_nonfinite_range_and_broadcasting(self):
        for p,b in [([float("nan")],[.5]),([1.01],[.2]),([.5],[-.1]),([.5,.6],[.5]),([],[]),(.5,.5)]:
            with self.assertRaises(ValueError): compose_hierarchy(p,b)

    def test_outer_interface_is_unconditionally_locked(self):
        with self.assertRaises(PermissionError): outer_evaluation(locked=True)


if __name__ == "__main__": unittest.main()
