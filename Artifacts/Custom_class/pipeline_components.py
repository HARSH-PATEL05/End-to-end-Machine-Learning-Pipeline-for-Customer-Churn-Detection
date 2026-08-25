from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class AdditionalServicesTransformer(BaseEstimator, TransformerMixin):

    def __init__(self):
        self.additional_services = [
            'Multiple Lines',
            'Online Security',
            'Online Backup',
            'Device Protection',
            'Tech Support',
            'Streaming TV',
            'Streaming Movies'
        ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        X['Additional Services Count'] = (
            X[self.additional_services] == 'Yes'
        ).sum(axis=1)

        return X


class FeatureSelector(BaseEstimator, TransformerMixin):

    def __init__(self, features):
        self.features = features

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        return X[self.features]


class ThresholdClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, model, threshold=0.25):
        self.model = model
        self.threshold = threshold

    def fit(self, X=None, y=None):
        return self

    def __sklearn_is_fitted__(self):
        check_is_fitted(self.model)
        return True

    def predict_proba(self, X):
        check_is_fitted(self.model)
        return self.model.predict_proba(X)

    def predict(self, X):

        check_is_fitted(self.model)

        churn_probability = self.model.predict_proba(X)[:, 1]

        return (
            churn_probability >= self.threshold
        ).astype(int)