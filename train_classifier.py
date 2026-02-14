import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# 1. Load the data we just created
print("Loading data...")
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Convert to numpy arrays (this is where the 42 vs 84 error usually happens if data is mixed)
# We use Try/Except to catch data errors
try:
    data = np.asarray(data_dict['data'])
    labels = np.asarray(data_dict['labels'])
except Exception as e:
    print("Error loading data. Make sure all images were processed correctly.")
    print(e)
    exit()

# 2. Split into training and test sets
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

# 3. Train the model
print("Training model...")
model = RandomForestClassifier()
model.fit(x_train, y_train)

# 4. Test accuracy
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print('{}% of samples were classified correctly!'.format(score * 100))

# 5. Save the model
f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
print("Success! Model saved as 'model.p'.")