from typing import List
import numpy as np
from utils import load_and_preprocess, plot_confusion_matrix

from sklearn.metrics import (
    accuracy_score,
)




def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(z)/(1+np.exp(z))


def nll_loss(y: np.ndarray, probs: np.ndarray) -> float:
    return (-1/len(y)) * np.sum(y*np.log(np.clip(probs, 1e-15, 1.0)) + (1-y)*np.log(np.clip(1 - probs, 1e-15, 1.0)))


def get_batches(data_len: int, batch_size: int = 32) -> List[np.ndarray]:
    indices = np.arange(data_len)
    np.random.shuffle(indices)
    return [indices[i:i+batch_size] for i in range(0, data_len, batch_size)]

class SigmoidRegression():

    def __init__(
        self, 
        alpha: float,
        batch_size: int,
        epochs: int = 1,
        seed: int = 42,
    ):

        self.alpha = alpha
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        
        self.W = None
        self.trn_loss = None
    
    def fit(
         self, 
         X: np.ndarray, 
         y: np.ndarray, 
     ) -> object:
        
        np.random.seed(self.seed)
        self.trn_loss = []


        self.W = np.random.randn( X.shape[1] , 1)


        for e in range(self.epochs):
            batches = get_batches(len(X), self.batch_size)
            for b in batches:
                z = X[b] @ self.W

                y_probs = sigmoid(z)
                self.W = self.W - self.alpha * 1/len(b) * X[b].T @ (y_probs - y[b]) 
    
            trn_probs = sigmoid(X @ self.W)
            trn_loss = nll_loss(y, trn_probs)
            self.trn_loss.append(trn_loss)

        return self
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.W >= 0.5).astype(int)



X_trn, X_tst, y_trn, y_tst = load_and_preprocess()

smax = SigmoidRegression(epochs=200, batch_size=16, alpha=0.1)
smax.fit(X_trn, y_trn.to_numpy().reshape(-1, 1))

y_hat_tst = smax.predict(X_tst)

print(f'Accuracy: {accuracy_score(y_tst, y_hat_tst)}')

plot_confusion_matrix(y=y_tst, y_hat=y_hat_tst)