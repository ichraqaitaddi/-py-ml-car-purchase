import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_graphviz
import joblib
import graphviz

df = pd.read_csv('car-purchase-decision.csv')

print(df.head())

X = df[['Age', 'Gender']].copy()  # Colonnes d'entrée
y = df['Purchased']               # Colonne cible

X.loc[:, 'Gender'] = X['Gender'].map({'Male': 0, 'Female': 1})


model = DecisionTreeClassifier()
model.fit(X, y)

joblib.dump(model, 'car-purchase.joblib')
print("✅ Modèle entraîné et sauvegardé avec succès !")

export_graphviz(
    model,
    out_file='car-purchase.dot',
    feature_names=['Age', 'Gender'],
    class_names=['Not Purchased', 'Purchased'],
    filled=True,
    rounded=True,
    special_characters=True
)


with open("car-purchase.dot") as f:
    dot_graph = f.read()

graph = graphviz.Source(dot_graph)
graph.render("car-purchase", format="png", cleanup=True)

