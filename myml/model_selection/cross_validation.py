import numpy as np
class KFold:
    def __init__(self,n_splits = 5,shuffle = True,random_state = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
    
    def split(self, x):

        x = np.asarray(x)

        if x.ndim == 0:
            raise ValueError("X must contain samples.")

        if isinstance(self.n_splits, (bool, np.bool_)) or not isinstance(
            self.n_splits, (int, np.integer)
        ):
            raise ValueError("n_splits must be an integer.")

        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2.")

        if self.n_splits > len(x):
            raise ValueError("n_splits cannot exceed the number of samples.")

        rng = np.random.default_rng(self.random_state)
        indices = np.arange(len(x))

        if self.shuffle:
            indices = rng.permutation(indices)

        folds = np.array_split(indices, self.n_splits)

        for i in range(self.n_splits):
            validation_indices = folds[i]

            training_indices = np.concatenate(
                [folds[j] for j in range(self.n_splits) if j != i]
            )

            yield training_indices, validation_indices