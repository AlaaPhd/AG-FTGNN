from sklearn.metrics import average_precision_score


def xgb_ap(scores, matrix):
    return "ap", float(average_precision_score(matrix.get_label(), scores))
