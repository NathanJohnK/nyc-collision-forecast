"""Two baselines and four models, all with the same fit / predict interface."""
import numpy as np
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import CALENDAR, WEATHER, WEEKDAYS


class OverallMean:
    """Always guess the training average."""
    def fit(self, x, y):
        self.mean = y.mean()
        return self

    def predict(self, x):
        return np.full(len(x), self.mean)


class WeekdayLevel:
    """Recent average, scaled by how busy that weekday usually is."""
    def fit(self, x, y):
        ratio = y / np.exp(x["log_level"])
        self.factor = ratio.groupby(self._day(x)).mean()
        return self

    def predict(self, x):
        return np.exp(x["log_level"]).to_numpy() * self.factor.loc[self._day(x)].to_numpy()

    @staticmethod
    def _day(x):
        return (x[WEEKDAYS[1:]].to_numpy() * np.arange(1, 7)).sum(axis=1).astype(int)


class NegativeBinomial:
    """Count regression. Counts vary more than Poisson allows, hence negative binomial."""
    def __init__(self, columns):
        self.columns = columns

    def _design(self, x):
        return sm.add_constant(x[self.columns], has_constant="add")

    def fit(self, x, y):
        design = self._design(x)
        mu = sm.GLM(y, design, family=sm.families.Poisson()).fit().mu
        alpha = max(float((((y - mu) ** 2 - y) / mu**2).mean()), 1e-6)
        self.result = sm.GLM(y, design, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
        return self

    def predict(self, x):
        return self.result.predict(self._design(x)).to_numpy()


class BoostedTrees:
    """Gradient boosting on the ratio to the recent level, so it can follow a trend."""
    def __init__(self, columns):
        self.columns = [c for c in columns if c != "log_level"]

    def fit(self, x, y):
        self.model = HistGradientBoostingRegressor(
            loss="poisson", learning_rate=0.03, max_iter=200, max_leaf_nodes=8,
            min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        self.model.fit(x[self.columns], y / np.exp(x["log_level"]))
        return self

    def predict(self, x):
        return self.model.predict(x[self.columns]) * np.exp(x["log_level"]).to_numpy()


class NeuralNetwork:
    """Deep neural network: two hidden layers of 32, on the ratio to the recent level.

    Training starts from random weights, so one network can be lucky or unlucky.
    Averaging five gives a steadier answer.
    """
    def __init__(self, columns, networks=5):
        self.columns = [c for c in columns if c != "log_level"]
        self.networks = networks

    def fit(self, x, y):
        ratio = y / np.exp(x["log_level"])
        self.models = [
            make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu", loss="poisson",
                             alpha=0.01, learning_rate_init=0.001, max_iter=150, random_state=seed),
            ).fit(x[self.columns], ratio)
            for seed in range(self.networks)
        ]
        return self

    def predict(self, x):
        ratio = np.mean([m.predict(x[self.columns]) for m in self.models], axis=0)
        return ratio * np.exp(x["log_level"]).to_numpy()


MODELS = {
    "Overall average": OverallMean,
    "Weekday average (baseline)": WeekdayLevel,
    "Regression, calendar only": lambda: NegativeBinomial(CALENDAR),
    "Regression, calendar + weather": lambda: NegativeBinomial(CALENDAR + WEATHER),
    "Boosted trees, calendar + weather": lambda: BoostedTrees(CALENDAR + WEATHER),
    "Neural network, calendar + weather": lambda: NeuralNetwork(CALENDAR + WEATHER),
}
