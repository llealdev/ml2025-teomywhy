# %% 
import pandas as pd 

df = pd.read_excel('data/dados_frutas.xlsx')
df 
# %%
from sklearn import tree 

arvore = tree.DecisionTreeClassifier(random_state=42) 
# %%
y = df['Fruta']

x = df[['Arredondada','Suculenta','Vermelha','Doce']]
# %%

arvore.fit(x, y)
# %%
result = arvore.predict([[1,1,1,1]])
print(result)
# %%
result = arvore.predict([[0,1,0,0]])
print(result)
# %%
result = arvore.predict([[0,1,1,0]])
print(result)

# %%
result = arvore.predict([[0,0,0,1]])
print(result)
# %%
import matplotlib.pyplot as plt 

caracteristicas =['Arredondada','Suculenta','Vermelha','Doce']

plt.figure(dpi=400)
tree.plot_tree(arvore,
               feature_names=caracteristicas,
               class_names=arvore.classes_,
               filled=True)

# %%
proba = arvore.predict_proba([[0,0,0,1]])[0]
pd.Series(proba, index=arvore.classes_)

# %%
proba = arvore.predict_proba([[1,1,1,1]])[0]
pd.Series(proba, index=arvore.classes_)
# %%
