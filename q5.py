import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

data = {
    'Income': [45000, 30000, 60000, 28000, 52000],
    'Credit_Score': [720, 650, 780, 620, 710],
    'Existing_Loans': [0, 1, 0, 2, 1],
    'Approved': [1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

X = df[['Income', 'Credit_Score', 'Existing_Loans']]
y = df['Approved']

model = DecisionTreeClassifier(criterion='gini', random_state=42)
model.fit(X, y)

income = int(input("Enter Income: "))
credit = int(input("Enter Credit Score: "))
loans = int(input("Enter Existing Loans: "))

new_applicant = pd.DataFrame({
    'Income': [income],
     'Credit_Score': [credit],
    'Existing_Loans': [loans]
})

prediction = model.predict(new_applicant)

if prediction[0] == 1:
    print("\nLoan Approved")
else:
    print("\nLoan Rejected")

print("\nDecision Rules:")
rules = export_text(
    model,
    feature_names=['Income', 'Credit_Score', 'Existing_Loans']
)
print(rules)
