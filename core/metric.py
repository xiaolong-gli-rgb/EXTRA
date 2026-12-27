"""
* @name: metric.py
* @description: Evaluation metrics. Note: The code source from MMSA (https://github.com/thuiar/MMSA/tree/master).
"""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

__all__ = ["MetricsTop"]


class MetricsTop:
    def __init__(self):
        self.metrics_dict = {
            "MOSI": self.__eval_mosi_regression,
            "MOSEI": self.__eval_mosei_regression,
        }

    def __multiclass_acc(self, y_pred, y_true):
        """
        Compute the multiclass accuracy w.r.t. groundtruth
        :param preds: Float array representing the predictions, dimension (N,)
        :param truths: Float/int array representing the groundtruth classes, dimension (N,)
        :return: Classification accuracy
        """
        # -3 -2 -1 0 1 2 3
        # [-3, -2.5)、[-2.5, -1.5]、(-1.5, -0.5)、[-0.5, 0.5]、(0.5, 1.5)、[1.5, 2.5]、(2.5, 3]
        return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))

    def __eval_mosei_regression(self, y_pred, y_true, exclude_zero=False):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()

        test_preds_a7 = np.clip(test_preds, a_min=-3.0, a_max=3.0)
        test_truth_a7 = np.clip(test_truth, a_min=-3.0, a_max=3.0)
        test_preds_a5 = np.clip(test_preds, a_min=-2.0, a_max=2.0)
        test_truth_a5 = np.clip(test_truth, a_min=-2.0, a_max=2.0)
        test_preds_a3 = np.clip(test_preds, a_min=-1.0, a_max=1.0)
        test_truth_a3 = np.clip(test_truth, a_min=-1.0, a_max=1.0)

        mae = np.mean(
            np.absolute(test_preds - test_truth)
        )  # Average L1 distance between preds and truths
        corr = np.corrcoef(test_preds, test_truth)[0][1]  # Correlation Coefficient
        mult_a7 = self.__multiclass_acc(test_preds_a7, test_truth_a7)
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)

        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])
        non_zeros_binary_truth = test_truth[non_zeros] > 0
        non_zeros_binary_preds = test_preds[non_zeros] > 0

        non_zeros_acc2 = accuracy_score(non_zeros_binary_preds, non_zeros_binary_truth)
        non_zeros_f1_score = f1_score(
            non_zeros_binary_preds, non_zeros_binary_truth, average="weighted"
        )

        binary_truth = test_truth >= 0
        binary_preds = test_preds >= 0
        acc2 = accuracy_score(binary_preds, binary_truth)
        f_score = f1_score(binary_preds, binary_truth, average="weighted")

        eval_results = {
            "Has0_acc_2": round(acc2, 4),
            "Has0_F1_score": round(f_score, 4),
            "Non0_acc_2": round(non_zeros_acc2, 4),
            "Non0_F1_score": round(non_zeros_f1_score, 4),
            "Mult_acc_3": round(mult_a3, 4),
            "Mult_acc_5": round(mult_a5, 4),
            "Mult_acc_7": round(mult_a7, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4),
        }
        return eval_results

    def __eval_mosi_regression(self, y_pred, y_true):
        return self.__eval_mosei_regression(y_pred, y_true)

    def getMetics(self, datasetName):
        return self.metrics_dict[datasetName.upper()]
