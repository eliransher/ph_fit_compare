from sklearn.neighbors import KernelDensity
import numpy as np

NUM_POINTS_LINSPACE = 500


class PointExtrctorPDFCDF(object):
    def __init__(self, trace, minx=0, maxx=5, kde_bandwidth=.05):
        kde = KernelDensity(bandwidth=kde_bandwidth, kernel='gaussian')

        trace_with_mirror = np.hstack((trace, -trace))
        kde.fit(trace_with_mirror.reshape(-1, 1))

        x = np.linspace(minx, maxx, NUM_POINTS_LINSPACE).reshape(-1, 1)
        log_dens = kde.score_samples(x)

        pdf = np.exp(log_dens) * 2          # Because of mirror trick
        cdf = np.cumsum(pdf) / np.sum(pdf)

        self.trace = trace
        self.x = x.flatten()
        self.pdf = pdf
        self.cdf = cdf

    def add_midpoints_to_significant_points(self, points, max_dx=0.3, max_dy=0.25):
        """
        points: list of tuples (x, pdf_value)
        self.x: array-like of x values
        self.pdf: array-like of pdf values

        Returns an expanded list of points where no adjacent selected points
        differ by more than max_dx in x or max_dy in pdf value.
        """

        # Make sure points are sorted by x
        points = sorted(points, key=lambda z: z[0])

        # Dictionary for fast lookup: x -> pdf
        x_to_pdf = dict(zip(self.x, self.pdf))

        changed = True

        while changed:
            changed = False
            new_points = []

            for i in range(len(points) - 1):
                x1, y1 = points[i]
                x2, y2 = points[i + 1]

                new_points.append((x1, y1))

                if abs(x2 - x1) > max_dx or abs(y2 - y1) > max_dy:
                    # Find the x-value from self.x closest to the middle
                    x_mid_target = 0.5 * (x1 + x2)

                    # only consider x-values between x1 and x2
                    candidates = [x for x in self.x if x1 < x < x2]

                    if candidates:
                        x_mid = min(candidates, key=lambda x: abs(x - x_mid_target))
                        y_mid = x_to_pdf[x_mid]

                        new_points.append((x_mid, y_mid))
                        changed = True

            new_points.append(points[-1])

            # remove duplicates and sort
            points = sorted(set(new_points), key=lambda z: z[0])

        return points


    def get_points_cdf(self, quantiles):
        points = []
        for q in quantiles:
            idx = np.argmin(np.abs(self.cdf - q))
            points.append((self.x[idx], self.cdf[idx]))

        return points

    def get_points_pdf(self, extremum=True, start=True, start_00=False, tail=False, stop_at=5., extra_pdf_ix=None, cdf_limit=0.995):
        """
        Extract points from the PDF + extras
        """
        points = []

        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(self.x, self.pdf, label='pdf')
        plt.savefig('pdf.png')



        # Extremum points: for each extremum point collect it + go right/left far enough to move .1 in y axis
        if extremum:
            for i in range(10, len(self.x) - 10):
                if self.cdf[i] > cdf_limit:
                    break
                if self.x[i] > stop_at:
                    break

                if (self.pdf[i+1] - self.pdf[i+2]) * (self.pdf[i+1] - self.pdf[i]) > 0:
                    points.append((self.x[i+1], self.pdf[i+1]))

                    # right
                    y = self.pdf[i+1]
                    j = i + 1
                    while np.abs(self.pdf[i+1] - y) < .1 and j < self.pdf.shape[0] - 1:
                        j += 1
                        y = self.pdf[j]
                    points.append((self.x[j], self.pdf[j]))

                    # left
                    y = self.pdf[i+1]
                    j = i + 1
                    while np.abs(self.pdf[i+1] - y) < .1 and j < self.pdf.shape[0] - 1:
                        j -= 1
                        y = self.pdf[j]
                    points.append((self.x[j], self.pdf[j]))

        # Start point
        if start:
            if start_00:
                points.append((0., 0.))
                points.append((self.x[5], self.pdf[5]))
                points.append((self.x[10], self.pdf[10]))

            else:
                points.append((self.x[0], self.pdf[0]))
                points.append((self.x[5], self.pdf[5]))
                points.append((self.x[10], self.pdf[10]))

        # Tail? x = 1.75, 2, 2.5, 3.0
        if tail:
            points.append((self.x[175], self.pdf[175]))
            points.append((self.x[200], self.pdf[200]))
            points.append((self.x[250], self.pdf[250]))



        if extra_pdf_ix is not None:
            for ix in extra_pdf_ix:
                points.append((self.x[ix], self.pdf[ix]))

        points  = self.add_midpoints_to_significant_points(points)

        return points
                