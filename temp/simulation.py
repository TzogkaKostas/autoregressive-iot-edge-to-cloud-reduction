import pandas as pd
import random
from sklearn.metrics.cluster import adjusted_rand_score
from sklearn.cluster import KMeans
import numpy as np
from statsmodels.tsa.api import VAR


buffer_size_K = 40


def compare_divergence():
	rand_in = random.random()
	return True if rand_in > 0.95 else False

# Algorithm R
def draw_item(i, k):
	j = random.randint(0, i)
	
	if j <= k:
		return True
	
	return False

def print_items(cloud):
	for item in cloud:
		print(item[-1])

	print(len(cloud))


DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min.csv"
DATA_PATH = "../input_data/DATASET_CMA_CGM_NERVAL_5min_cropped.csv"
df = pd.read_csv(
	DATA_PATH,
	index_col=-1,
	parse_dates=[-1]
)
df.columns = df.columns.str.strip()
print(df) 
print(df.columns)


original_stream = df.values.tolist()
buffer = original_stream[0:buffer_size_K]
stream = original_stream[buffer_size_K:]

cloud = []


X_train = np.array([vec[:-1] for vec in original_stream])

model = VAR(X_train)
results = model.fit(maxlags=10)

print("\nStep 3: Forecasting")
lag_order = results.k_ar
forecast = results.forecast(X_train[-lag_order:], steps=10)

print(lag_order)
print(forecast)

# exit()

# print_items(buffer)
print(len(buffer))

for index, item in enumerate(stream):
	if (not draw_item(index, buffer_size_K)):
		continue

	if len(buffer) == buffer_size_K:
		del buffer[0]
	buffer.append(item)

	if compare_divergence():
		print(len(buffer))
		print("divergence")
		cloud += buffer
		buffer = []




print("final buffer")
print(len(buffer))
# for item in buffer:
	# print(item[-1])	


print("cloud")
print_items(cloud)


print("score:")
print(len(cloud), len(original_stream))


labels_true = [0]*len(original_stream) + [1]*len(cloud)

kmeans = KMeans(n_clusters=2, n_init="auto", random_state=42)
X = np.array([vec[:-1] for vec in (original_stream + cloud)])
labels_pred = kmeans.fit_predict(X)

ari = adjusted_rand_score(labels_true, labels_pred)
print("ARI:", ari)