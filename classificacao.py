# %% 
import pandas as pd 

df = pd.read_excel('data/dados_cerveja_nota.xlsx')
df.head()
# %%

df['aprovado'] = (df['nota'] >= 5).astype(int)
df.head()
# %%

import matplotlib.pyplot as plt 

plt.plot(df['cerveja'], df['aprovado'], 'o', color='royalblue')
plt.grid(True)
plt.title('Cerveja vs Aprovação')
plt.xlabel('Cerveja')
plt.ylabel('Aprovado')
# %%
from sklearn import linear_model
from sklearn import tree
from sklearn import naive_bayes      
reg_predict = reg.predict(df[['cerveja']].drop_duplicates())
reg_proba = reg.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

arvore_full = tree.DecisionTreeClassifier(random_state=42)
arvore_full.fit(df[['cerveja']], df['aprovado'])
arvore_full_predict = arvore_full.predict(df[['cerveja']].drop_duplicates())
arvore_full_proba = arvore_full.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

arvore_d2 = tree.DecisionTreeClassifier(random_state=42, max_depth=2)
arvore_d2.fit(df[['cerveja']], df['aprovado'])
arvore_d2_predict = arvore_d2.predict(df[['cerveja']].drop_duplicates())
arvore_d2_proba = arvore_d2.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

navie = naive_bayes.GaussianNB()
navie.fit(df[['cerveja']], df['aprovado'])
navie_predict = navie.predict(df[['cerveja']].drop_duplicates())
navie_proba = navie.predict_proba(df[['cerveja']].drop_duplicates())[:,1]

plt.figure(dpi=400)
plt.plot(df['cerveja'], df['aprovado'], 'o', color='royalblue')
plt.grid(True)
plt.title('Cerveja vs Aprovação')
plt.xlabel('Cerveja')
plt.ylabel('Aprovado')
plt.plot(df['cerveja'].drop_duplicates(), reg_predict, color='tomato')
plt.plot(df['cerveja'].drop_duplicates(), reg_proba, color='red')
# plt.plot(df['cerveja'].drop_duplicates(), arvore_full_predict, color='magenta')
# plt.plot(df['cerveja'].drop_duplicates(), arvore_full_proba, color='blue')
plt.plot(df['cerveja'].drop_duplicates(), arvore_d2_predict, color='green')
plt.plot(df['cerveja'].drop_duplicates(), arvore_d2_proba, color='orange')
plt.plot(df['cerveja'].drop_duplicates(), navie_predict, color='purple')
plt.plot(df['cerveja'].drop_duplicates(), navie_proba, color='violet')
plt.hlines(0.5, xmin=1, xmax=9, linestyles='--', colors='black')

plt.legend(['Observação', 
            'Reg Predict', 
            'Reg Proba', 
           # 'Arvore Full Predict', 
           # 'Arvore  Full Proba', 
            'Arvore D2 Predict', 
            'Arvore D2 Proba',
            'Navie Predict',
            'Navie Proba'
           ])
# %%
