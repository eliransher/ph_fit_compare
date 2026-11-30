"""
A collections of methods for measuring shape fit.
Input for all methods:
   orig, fit: PDFs as x, y_orig, y_fit <np.array>
"""

import pandas as pd
import numpy as np
from scipy.stats import wasserstein_distance



class DistributionShapeCompareMetrics(object):
    def __init__(self, x, y_orig, y_fit):
        self.x = x
        self.y_orig = y_orig
        self.y_fit = y_fit

    def max_deviation(self):
        return np.abs(self.y_orig - self.y_fit).max()

    def max_deviation_above_eps(self, eps = 0.01):
        return np.abs(self.y_orig[self.y_orig>eps] - np.array(self.y_fit)[self.y_orig>eps]).max()

    def mean_square_deviation(self):
        return ((self.y_orig - self.y_fit) ** 2).mean()

    def max_deviation_percent(self):
        percent_deviation = (self.y_fit - self.y_orig) / self.y_orig * 100.
        return percent_deviation.max()

    def max_deviation_percent_above_eps(self, eps = 0.01):
        percent_deviation = (np.array(self.y_fit)[self.y_orig>eps] - self.y_orig[self.y_orig>eps]) / np.array(self.y_orig)[self.y_orig>eps] * 100.
        return percent_deviation.max()

    def earth_movers_distance(self):
        """" Wasserstein Distance """
        return wasserstein_distance(self.x, self.x, self.y_fit, self.y_orig)

    def total_variation(self):
        return np.abs(self.y_orig - self.y_fit).mean()

    def get_all_metrics(self):
        m1 = self.max_deviation()
        m1a = self.max_deviation_above_eps()
        m2 = self.max_deviation_percent()
        m2a = self.max_deviation_percent_above_eps()
        m3 = self.earth_movers_distance()
        m4 = self.total_variation()
        m5 = self.mean_square_deviation()
        distances = pd.Series([m1,m1a, m2,m2a, m3, m4, m5],
                              index=["Max deviation",
                                     "max deviation above eps (%)",
                                     "max deviation (%)",
                                     "max deviation above eps(%)",
                                     "Wasserstein",
                                     "Total variation (mean abs)",
                                     "Mean square deviation"])
        return distances

    def __str__(self):
        distances = self.get_all_metrics()
        return str(distances)



if __name__ == "__main__":
    scm = DistributionShapeCompareMetrics(x=np.array([1, 2, 3]),
                                          y_orig=np.array([.1, .2, .7]),
                                          y_fit=np.array([.2, .3, .5]))
    print(scm)

    scm = DistributionShapeCompareMetrics(x=np.array([1, 2, 3]),
                                          y_orig=np.array([.1, .2, .7]),
                                          y_fit=np.array([.2, .3, .5]))
    print(scm)




