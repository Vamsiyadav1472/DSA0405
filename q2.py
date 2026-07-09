import pandas as pd
from sklearn.linear_model import LogisticRegression

data = {
    'Num_Links': [1, 6, 0, 4, 2],
    'Num_Caps_Words': [3, 15, 1, 10, 5],
    'Email_Length': [120, 300, 80, 250, 160],
    'Spam': [0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[['Num_Links', 'Num_Caps_Words', 'Email_Length']]
y = df['Spam']

model = LogisticRegression()
model.fit(X, y)

new_email = [[5, 12, 280]]

result = model.predict(new_email)

print("Prediction:", result[0])
