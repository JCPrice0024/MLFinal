import numpy as np
from typing import Tuple, Union

from utils import load_and_preprocess, plot_confusion_matrix
from sklearn.metrics import (
    accuracy_score,
)

def compute_log_priors(y: np.ndarray) -> np.ndarray:
    _, counts = np.unique(y, return_counts=True)
    return np.log(counts/len(y))

def log_gaussian(
    x: np.ndarray, 
    mu: Union[np.ndarray, float], 
    sigma: Union[np.ndarray, float],
) -> np.ndarray:
    return -.5*(np.log(sigma**2 * 2 * np.pi)) - .5 * ((x - mu)/(sigma+ .75))**2



def compute_parameters(
    X: np.ndarray, 
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    means = []
    stds = []
    K, N = np.unique(y, return_counts=True)
    flat_y = y.flatten()
    for k in range(len(K)):
        X_k = X[flat_y == K[k]]
        mean = np.mean(X_k, axis=0)
        std  = np.std(X_k, axis=0) + .75
        means.append(mean)
        stds.append(std)
    return np.array(means), np.array(stds)


def compute_log_likelihoods(X, means, stds):

    log_likelihoods = []
    for mean, std in zip(means, stds):
        feature_log_likelihoods = log_gaussian(X, mean, std)

        class_log_likelihoods = np.sum(feature_log_likelihoods, axis=1)

        log_likelihoods.append(class_log_likelihoods)
    return np.array(log_likelihoods).T

class GaussianNaiveBayes():

    def __init__(self):
        self.log_priors = None
        self.means = None
        self.stds = None
        self.classes = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> object:
        self.classes = np.unique(y)

        self.log_priors = compute_log_priors(y)
        self.means, self.stds = compute_parameters(X, y)

        return self
        
    def predict(self, X: np.ndarray):
        log_likelihoods = compute_log_likelihoods(X, self.means, self.stds)
        idx = np.argmax(log_likelihoods + self.log_priors, axis=1)
        return self.classes[idx]


X_trn, X_tst, y_trn, y_tst = load_and_preprocess()


naiveBayes = GaussianNaiveBayes()
naiveBayes.fit(X_trn, y_trn.to_numpy())

y_hat_tst = naiveBayes.predict(X_tst)

print(f'Accuracy: {accuracy_score(y_tst, y_hat_tst)}')
plot_confusion_matrix(y=y_tst, y_hat=y_hat_tst)