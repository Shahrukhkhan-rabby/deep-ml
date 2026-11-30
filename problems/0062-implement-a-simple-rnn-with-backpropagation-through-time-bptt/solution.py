import numpy as np


class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initializes the RNN with random weights and zero biases.
        """
        self.hidden_size = hidden_size
        self.W_xh = np.random.randn(hidden_size, input_size) * 0.01
        self.W_hh = np.random.randn(hidden_size, hidden_size) * 0.01
        self.W_hy = np.random.randn(output_size, hidden_size) * 0.01
        self.b_h = np.zeros((hidden_size, 1))
        self.b_y = np.zeros((output_size, 1))

        self.cache = None

    def forward(self, x):
        """
        Forward pass through the RNN for a given sequence of inputs.
        x has shape (T, input_size).
        Returns outputs as a NumPy array of shape (T, output_size, 1).
        """
        T, input_size = x.shape
        output_size = self.W_hy.shape[0]

        h_prev = np.zeros((self.hidden_size, 1))
        hs = {}
        hs[-1] = h_prev
        xs = {}
        ys = np.zeros((T, output_size, 1))

        for t in range(T):
            xt = x[t].reshape(input_size, 1)
            xs[t] = xt
            ht = np.tanh(self.W_xh @ xt + self.W_hh @ h_prev + self.b_h)
            yt = self.W_hy @ ht + self.b_y

            hs[t] = ht
            ys[t] = yt
            h_prev = ht

        self.cache = (xs, hs, ys)
        return ys

    def backward(self, x, y, learning_rate):
        """
        Backpropagation through time to adjust weights based on error gradient.
        y has shape (T, output_size).
        """
        if self.cache is None:
            self.forward(x)

        xs, hs, ys = self.cache
        T, output_size = y.shape

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        dh_next = np.zeros((self.hidden_size, 1))

        for t in reversed(range(T)):
            yt_hat = ys[t]
            yt_true = y[t].reshape(output_size, 1)

            # dL / dy_hat_t = y_hat_t - y_t
            dy = yt_hat - yt_true

            dW_hy += dy @ hs[t].T
            db_y += dy

            # Total gradient flowing into h_t: from output at step t and next hidden step
            dh = self.W_hy.T @ dy + dh_next

            # Through tanh: d(tanh(z))/dz = 1 - h_t^2
            dtanh = (1.0 - hs[t] ** 2) * dh

            dW_xh += dtanh @ xs[t].T
            dW_hh += dtanh @ hs[t - 1].T
            db_h += dtanh

            dh_next = self.W_hh.T @ dtanh

        for param, grad in [
            (self.W_xh, dW_xh),
            (self.W_hh, dW_hh),
            (self.W_hy, dW_hy),
            (self.b_h, db_h),
            (self.b_y, db_y),
        ]:
            param -= learning_rate * grad