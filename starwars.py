# %%
import pyarrow.parquet as pq
import pandas as pd
 
table = pq.read_table('data/dados_clones.parquet')
df = table.to_pandas(ignore_metadata=True)
df 
# %% 
df.rename(columns={'Status ': 'Status'}, inplace=True)
# %%
features = ['Massa(em kilos)', 'Estatura(cm)']
target = 'Status'


x = df[features]
y = df[target]

# %%
from sklearn import tree

model = tree.DecisionTreeClassifier()
model.fit(X=x, y=y)
    
# %%
import matplotlib.pyplot as plt 

plt.figure(dpi=400)

tree.plot_tree(model, feature_names=features,
               class_names=model.classes_, filled=True, max_depth=3)

# %%
