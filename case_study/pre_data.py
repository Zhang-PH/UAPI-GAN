import numpy as np
import pandas as pd

data_temperature = np.load('Data_Xingang/Xingang_Temperature.npy')
column_train = ['x', 'y', 'z', 't', 'T']
df_former_u = pd.DataFrame(columns=column_train)
df_latter_u = pd.DataFrame(columns=column_train)
df_latter_f = pd.DataFrame(columns=column_train)
for i in range(3):
    for j in range(6):
        for k in range(3):
            print(i, j, k)
            if (i == 1 and k == 1) and (j != 0 and j != 5):
                for t in range(538, 2306):
                    df_latter_f.loc[len(df_latter_f.index)] = [0.4 + 4.9 * i, 0.4 + 4.9 * j, 0.4 + 1.9 * k,
                                                               t, data_temperature[i, j, k, t]]
                continue
            # for t in range(538):
                # df_former_u.loc[len(df_former_u.index)] = [0.4+4.9*i, 0.4+4.9*j, 0.4+1.9*k, t, data_temperature[i, j, k, t]]
            for t in range(538, 2306):
                df_latter_u.loc[len(df_latter_u.index)] = [0.4+4.9*i, 0.4+4.9*j, 0.4+1.9*k, t, data_temperature[i, j, k, t]]

df_latter_u.to_csv('latter_train_u.csv')
df_latter_f.to_csv('latter_train_f.csv')
print(df_latter_u)