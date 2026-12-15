import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as sklogi
from sklearn.preprocessing import StandardScaler as skscaler
from myml.linear_model import LogisticRegression

x,y = make_classification(
    n_samples=500,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    n_clusters_per_class=1,
    random_state=42
)
scaler = skscaler()
x = scaler.fit_transform(x)

sk_model = sklogi()
sk_model.fit(x,y)

sk_prediction = sk_model.predict(x)

my_model = LogisticRegression(alpha = 0.01, iteration = 5000)
my_model.fit(x,y)

our_probability = my_model.predict_prob(x)
our_prediction = my_model.predict(x)

print("OUR MODEL")
print("Weights:", my_model.w)
print("Bias:", my_model.b)
print("Loss:", my_model.loss(y, our_probability))
print("Accuracy:", np.mean(our_prediction == y))

print("\nSKLEARN MODEL")
print("Weights:", sk_model.coef_)
print("Bias:", sk_model.intercept_)
print("Accuracy:", sk_model.score(x, y))