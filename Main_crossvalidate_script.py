# ---------------------------------------------------------------- import libraries
import functions
import os
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt
import pickle
import pandas as pd

from sklearn.preprocessing import StandardScaler

import warnings
import time

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- Initialize
Task = 'Rubin'
data_exist = 1

# set params
params = functions.set_params(Task)

params['resample'] = -1 # -1 for under sampling
params['KBEST_threshold'] = [25, 50, 100, 200, 400, 800]
params['last_N_seconds'] = 7

params['data_mode'] = 'FC' # Activity | FC | Activity_FC
params['Approach'] = 'pooled'
params['kfold'] = 20

if params['data_mode'] == 'activity_only':
    params['KBEST_threshold'] = [val for val in params['KBEST_threshold'] if val <= 256]


# set paths
global Path
Path = {}
Path['Main'] = os.getcwd()
Path['Results'] = os.path.join(Path['Main'], 'Results')
Path['Figures'] = os.path.join(Path['Main'], 'Figures')






# ---------------------------------------------------------------- Load/create cleaned data
st = time.time()
st_total = st
Data, Subjects = functions.Preprocess_data(data_exist, params, Data_path=Path['Results'], mode=params['data_mode'])
params['target_labels'] = list( Subjects[0].conditions.keys() )
Time = np.arange(-5, params['last_N_seconds'] - 5)
et = time.time()
elapsed_time = et - st
print(f'\n\n\n\n\nLoading data took {elapsed_time} seconds')





# ---------------------------------------------------------------- Split to train and test
st = time.time()
output = functions.split_data(Data, Approach=params['Approach'], kfold=params['kfold'])
et = time.time()
elapsed_time = et - st
print(f'\nSplitting data into K folds took {elapsed_time} seconds')






# --------------------------------- Iterate over K folds
Results = [None] * params['kfold']    
for fold in range( params['kfold'] ):
    st = time.time()
    print(f'\n\n\n\n\n\n\n\n\n\n------------------------------------------------------------------------ Fold number {fold + 1} out of {params["kfold"]} is running...\n')


    # ------------------------------ extract data of this fold
    (train, test, others, _) = output[fold]
    X_train = train['X_train']
    y_train = train['y_train']
    X_test = test['X_test']
    y_test = test['y_test']
    print(f'{Task} data size: {X_train.shape}  -- {X_test.shape}')

    # ------------------------------ Normalize features
    sca = StandardScaler()
    X_train = sca.fit_transform(X_train)
    X_test = sca.transform(X_test)
    

    # ------------------------------ run T-test across conditions for feature selection
    # prepare data format
    time_vec = np.tile(Time, int(y_train.size / params['last_N_seconds']))
    df = pd.DataFrame([y_train, others['sub_label_train'], others['trial_label_train'], time_vec]).transpose()
    df.columns = ['condition', 'subject', 'trial', 'time']
    FC = {cond: np.array([]) for cond in Subjects[0].conditions.keys()} # 'condition': all_trials * ROI * time
    for condition in FC.keys():
        temp = []
        for t in Time:
            inds = np.where( (df.condition == Subjects[0].conditions[condition]) & (df.time == t) )[0]
            temp.append( X_train[inds, :] )
        temp = np.stack(temp, axis=-1)
        FC[condition] = temp

    # Run the t-test
    signal_ds = []
    target_ds = []
    for t in Time:
        signal_this_time = np.array([])
        target_this_time = np.array([])
        for condition in FC.keys():
            temp = FC[condition][:, :, t]
            target = np.repeat(Subjects[0].conditions[condition], temp.shape[0], axis=0)
            signal_this_time = np.concatenate( (signal_this_time, temp), axis=0) if signal_this_time.size else temp
            target_this_time = np.concatenate( (target_this_time, target), axis=0) if target_this_time.size else target
        signal_ds.append( signal_this_time )
        target_ds.append( target_this_time )
    pvals = functions.compare_across_conditions(signal_ds, target_ds, Measure='sklearn', time=Time, q=0.05, plot_flag=0)





    # ---------------------------------------------------------------- loop overal KBEST options for this fold to find the best accuracy
    accuracy_previous = 0
    for  KBEST_threshold in params['KBEST_threshold']:
        params['chosen_kbest'] = KBEST_threshold
        print(f'\n\n\n\n------------------ KBEST_threshold =  {KBEST_threshold} of {params["KBEST_threshold"]} options: \n')



        # extract statistically significant edges
        sklearn = 1
        if sklearn == 1:
            effect_sizes_agg = np.array([])
            for t in range( len(pvals) ):
                effect_sizes = pvals[t]['effect_sizes'].reshape(1, -1)
                effect_sizes_agg = np.vstack((effect_sizes_agg, effect_sizes)) if effect_sizes_agg.size else effect_sizes
            effect_sizes_agg = effect_sizes_agg.max(axis=0)
            # good_edges_inds = np.where( effect_sizes_agg >= KBEST_threshold )[0] # anything greater than threshold should be selected (not greater or equal)
            good_edges_inds = np.argsort(effect_sizes_agg)[-KBEST_threshold:]
        else:
            good_edges_inds = functions.extract_good_edges_inds(pvals, Time, Time[ Time <= 1 ], Measure='bootstrap')

        if good_edges_inds.size == 0:
            print(f'With Kbest option of {KBEST_threshold} no features could be selected... Ignoring this option!')
            break


        # select features
        X_train_select = X_train[:, good_edges_inds]
        X_test_select = X_test[:, good_edges_inds]
        print(f'Number of total features selected: {good_edges_inds.size}')

        # Resample train data
        if params['resample'] == -1:
            from imblearn.under_sampling import RandomUnderSampler
            X_train_select_resampled, y_train_resampled = RandomUnderSampler(sampling_strategy=1, random_state=0).fit_resample(X_train_select, y_train)
        elif params['resample'] == 0:
            X_train_select_resampled = X_train_select
            y_train_resampled = y_train
        elif params['resample'] == 1:
            from imblearn.over_sampling import KMeansSMOTE
            mote_s = time.time()
            sm = KMeansSMOTE(sampling_strategy=1, random_state=0, n_jobs=-1)
            X_train_select_resampled, y_train_resampled = sm.fit_resample(X_train_select, y_train)
            mote_e = time.time()
            elapsed_time = mote_e - mote_s
            print(f'SMOTE took {elapsed_time} seconds')


        # Train model
        estimator, scaler, Confusion, accuracy = functions.build_SVM(X_train_select_resampled, X_test_select, y_train_resampled, y_test, params['target_labels'])
        Results_temp = {'params': params, 'SVM': estimator, 'Scaler': scaler, 'Confusion': Confusion, 'Accuracy': accuracy, 'good_edges_inds': good_edges_inds}
        Results_temp['Test_data'] = (X_test_select, y_test)
        
        et = time.time()
        elapsed_time = et - st
        print(f'Analysis took {elapsed_time} seconds')

        if accuracy > accuracy_previous:
            print(f'Kfold Option adopted ----> Current KBEST option [Accu:{accuracy:.2f}] > Previous KBEST option [Accu:{accuracy_previous:.2f}]')
            Results[fold] = deepcopy(Results_temp)
            accuracy_previous = accuracy
        else:
            print(f'Kfold Option ignored ----> Current KBEST option [Accu:{accuracy:.2f}] < Previous KBEST option [Accu:{accuracy_previous:.2f}]')



# ---------------------------------------------------------------- save results
filename = os.path.join(Path['Results'], 'Results_%s_%s_%s_timeresolvedFS_sklearn_kfold.pkl' %(params['Task'], params['Approach'], params['data_mode']) )
# with open(filename, 'wb') as f: 
#     pickle.dump(Results, f)

se_total = time.time()
elapsed_total = (se_total - st_total)/60
print(f'\n\n\n\n\nFinished after {elapsed_total} minutes!!!!!!!')