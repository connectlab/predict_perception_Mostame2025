# ------------------------------------------------------- Initialize
from copy import deepcopy

import h5py
import os
import numpy as np
import scipy as sp
from sklearn.utils import shuffle
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn import svm, metrics, ensemble
from sklearn.feature_selection import f_classif, mutual_info_classif, chi2, GenericUnivariateSelect
import matplotlib.pyplot as plt
from sklearn.metrics import explained_variance_score, accuracy_score, balanced_accuracy_score, roc_auc_score, recall_score, precision_score
import seaborn as sns
from sklearn.model_selection import GridSearchCV
import pickle
import warnings
import pandas as pd
import networkx as nx
import scipy.interpolate as interpolate
from matplotlib.collections import LineCollection
import matplotlib.colors as colors
from scipy.stats import ttest_ind
import matplotlib.gridspec as gridspec
from  copy import deepcopy as deepcopy

FMRI_PERCEPTION_DATA_ROOT = os.environ.get("FMRI_PERCEPTION_DATA_ROOT")
if FMRI_PERCEPTION_DATA_ROOT is None:
    FMRI_PERCEPTION_DATA_ROOT = ""  # set local study root if env FMRI_PERCEPTION_DATA_ROOT is not used


# -------------------------------------------------------------------------------------------------------------- Define a class for subjects
class Subject():
    def __init__(self, i_sub, task):
        self.i_sub = i_sub
        self.subject_name = 'subject' + str(i_sub)
        self.sessions = (1, 2)

        if not FMRI_PERCEPTION_DATA_ROOT:
            raise ValueError(
                "FMRI_PERCEPTION_DATA_ROOT is unset. Set the environment variable or assign "
                "FMRI_PERCEPTION_DATA_ROOT in functions.py to the folder that contains "
                "analysis_fMRI_prestimconn_* directories."
            )

        if task == 'Rubin':
            self.conditions = {'Vases': np.int8(0), 'Faces': np.int8(1)} # dict for condition target number
            self.data_path = os.path.join(FMRI_PERCEPTION_DATA_ROOT, 'analysis_fMRI_prestimconn_rubin_2016', self.subject_name)
            self.filename = []
            self.filename_activity = []
            for session in self.sessions:
                self.filename.append( 'FC_%s_session%d_Pre(5)_Post(10).mat' % (self.subject_name, session) )
                self.filename_activity.append( '%s_session%d_epoched_Pre(5)_Post(10).mat' % (self.subject_name, session) )

        elif task == 'Motion':
            self.conditions = {'threshold_notseen': np.int8(0), 'threshold_seen': np.int8(1)} # dict for condition target number
            self.data_path = os.path.join(FMRI_PERCEPTION_DATA_ROOT, 'analysis_fMRI_prestimconn_motion_2016', self.subject_name)
            self.filename = []
            self.filename_activity = []
            for session in self.sessions:
                self.filename.append( 'FC_%s_session%d_Pre(5)_Post(10).mat' % (self.subject_name, session) )
                self.filename_activity.append( '%s_session%d_epoched_Pre(5)_Post(10).mat' % (self.subject_name, session) )

        elif task == 'Auditory':
            self.conditions = {'Miss': np.int8(0), 'Hit': np.int8(1)} # dict for condition target number
            self.data_path = os.path.join(FMRI_PERCEPTION_DATA_ROOT, 'analysis_fMRI_prestimconn_auditory', self.subject_name)
            self.filename = []
            self.filename_activity = []
            for session in self.sessions:
                self.filename.append( 'FC_%s_session%d_Pre(5)_Post(10).mat' % (self.subject_name, session) )
                self.filename_activity.append( '%s_session%d_epoched_Pre(5)_Post(10).mat' % (self.subject_name, session) )

        self.current_session = None #current session label for further data storage and etc.
        
        self.classification_data = {key: None for key in self.sessions}
        self.selected_frames = {key: None for key in self.conditions}
        self.classification_data_allsessions = {key: None for key in self.conditions}


    def load_activity_data(self, session, N=0, notif=False):
        thisdir = os.getcwd()
        os.chdir( self.data_path )
        data = {}

        f = h5py.File(self.filename_activity[session - 1])
        num_trials = [None] * len(self.conditions.keys())
        num_tossed_trials = [0] * len(self.conditions.keys())
        for ind, condition in enumerate(self.conditions.keys()):
            data_cond = []
            num_trials[ind] = len( f['sys_chopped'][condition] )

            for trial in range( num_trials[ind] ):
                ref = f['sys_chopped'][condition][trial][0]
                try:
                    data_cond.append( np.array(f[ref], dtype='e')[:N, :].transpose( (1, 0) ) ) # region * time
                except:
                    num_tossed_trials[ind] += 1
                    continue

            data[condition] = data_cond
        os.chdir( thisdir )

        # extract features of data
        self.num_elec = data_cond[0].shape[0]
        self.current_session = session

        if notif:
            print(f'{self.subject_name}, session {session}, {tuple(self.conditions.keys())} ----> Total of {num_trials} trials detected, {num_tossed_trials} tossed away!')
        return data

    def load_FC_data(self, session, N=0, notif=False):
        thisdir = os.getcwd()       
        os.chdir( self.data_path )
        data = {}

        f = h5py.File(self.filename[session - 1])
        num_trials = [None] * len(self.conditions.keys())
        num_tossed_trials = [0] * len(self.conditions.keys())
        for ind, condition in enumerate(self.conditions.keys()):
            data_cond = []
            num_trials[ind] = len( f['FC_subject'][condition] )

            for trial in range( num_trials[ind] ):
                ref = f['FC_subject'][condition][trial][0]
                try:
                    data_cond.append( np.array(f[ref], dtype='e')[:N, :, :].transpose( (1, 2, 0) ) )
                except:
                    num_tossed_trials[ind] += 1
                    continue

            data[condition] = data_cond
        os.chdir( thisdir )

        # extract features of data
        self.num_elec = data_cond[0].shape[0]
        self.current_session = session
        
        if notif:
            print(f'{self.subject_name}, session {session}, {tuple(self.conditions.keys())} ----> Total of {num_trials} trials detected, {num_tossed_trials} tossed away!')
        return data

    def vectorize_dFC(self, data):
        # Vectorize dFC data across all conditions and minimum of trials in the two conditions
        dFC_vec_alltrials_allconds = {}
        for condition in self.conditions.keys():
            dFC_vec_alltrials = []
            
            # for trial in np.random.choice( range(len( data[condition] )), N, replace=False):
            for trial in np.arange( len( data[condition] ) ):
                dFC = data[condition][trial]
                # vectorize trial data
                dFC_vec = np.empty( (int( self.num_elec * (self.num_elec - 1) / 2), dFC.shape[-1] ) )
                for i in range( dFC.shape[-1] ):
                    frame = dFC[:,:,i]
                    frame_flat = vectorize_FC(frame)
                    dFC_vec[:, i] = frame_flat
                dFC_vec_alltrials.append( dFC_vec )

            dFC_vec_alltrials_allconds[condition] = dFC_vec_alltrials

        return dFC_vec_alltrials_allconds



    def cat_trials(self, all_data): # Gives frames*edges concatenated across all trials for each condition (Activity | FC; if both exist)
        all_data_cat_allconds = {}
        for condition in self.conditions.keys():
            num_trials = len( all_data[0][condition] )
            this_cond_data = np.array([])
            for trial in range(num_trials):
                this_trial_data = []
                # merge all features included (FC/activity/both)
                for features_component in all_data:
                    this_trial_data.append( features_component[condition][trial] )
                this_trial_data = np.concatenate(this_trial_data, axis=0) # feature * time
                
                this_cond_data = np.concatenate((this_cond_data, this_trial_data), axis = 1) if this_cond_data.size else this_trial_data
            all_data_cat_allconds[condition] = this_cond_data.transpose() # time * feature
        return all_data_cat_allconds



    def cat_sessions(self, params, mode='bypass'):
        # extract minimum number of trials across the two conditions
        N = np.zeros((len(self.sessions), len(self.conditions)), dtype=int)
        for ind1, session in enumerate(self.sessions):
            for ind2, (condition, val) in enumerate(self.conditions.items()):
                N[ind1, ind2] = self.classification_data[session][condition].shape[0] / params['last_N_seconds']
                self.num_trials = N

        N = N.sum(axis=0) # sum over sessions

        # sample trials
        for ind1, condition in enumerate(self.conditions.keys()):
            frames = np.array([], dtype='e')
            
            if mode == 'undersample':

                if N[ind1] > N.min():
                    for session in self.sessions:
                        frames = np.concatenate( (frames, self.classification_data[session][condition]), axis=0, dtype='e') \
                        if frames.size else self.classification_data[session][condition]
                
                    # select N.min() random trials
                    num_trials_this_condition = int(frames.shape[0] / params['last_N_seconds'])
                    self.selected_frames[condition] = np.sort( np.random.choice( np.arange(num_trials_this_condition), N.min(), replace=False) ).reshape(-1, 1).astype(int)

                    # start concatenating those all frames of those trials
                    frames_selected = np.array([], dtype='e').reshape( (0, int( self.num_elec * (self.num_elec - 1) / 2 )) )
                    for this_selected_frame in self.selected_frames[condition]:
                        start_ind = int(this_selected_frame * params['last_N_seconds'])
                        end_ind = int(start_ind + params['last_N_seconds'])
                        frames_selected = np.concatenate( (frames_selected, frames[start_ind:end_ind, :]), axis=0, dtype='e')
                    self.classification_data_allsessions[condition] = frames_selected
                
                else:
                    # include all trials
                    for session in self.sessions:
                        frames = np.concatenate( (frames, self.classification_data[session][condition]), axis=0, dtype='e') \
                        if frames.size else self.classification_data[session][condition]
                    num_trials_this_condition = int(frames.shape[0] / params['last_N_seconds'])
                    self.selected_frames[condition] = np.arange(num_trials_this_condition).reshape(-1, 1)
                    self.classification_data_allsessions[condition] = frames         

            elif mode == 'bypass':
                # include all trials
                for session in self.sessions:
                    frames = np.concatenate( (frames, self.classification_data[session][condition]), axis=0, dtype='e') \
                    if frames.size else self.classification_data[session][condition]
                num_trials_this_condition = int(frames.shape[0] / params['last_N_seconds'])
                self.selected_frames[condition] = np.arange(num_trials_this_condition).reshape(-1, 1)
                self.classification_data_allsessions[condition] = frames                
            
        return self.classification_data_allsessions











# ------------------------------------------------------------------------------------------------ Data preparation analysis
def set_params(Task):
    params = {}
    params['Task'] = Task

    if params['Task'] == 'Rubin':
        params['Last_isub'] = 15
        params['Except'] = [8, 9, 12]

    elif params['Task'] == 'Motion':
        params['Last_isub'] = 17
        params['Except'] = [2, 3, 11, 14, 15]

    elif params['Task'] == 'Auditory': 
        # note that first subject will be removed from the analyses later in the process. (subject fell asleep)
        params['Last_isub'] = 12
        params['Except'] = [1]

    params['i_subs'] = def_subjects(params['Last_isub'], Except=params['Except'])

    return params


def def_subjects(N, Except):
    i_subs = [i for i in range(1, N+1)] # from 1 to the maximum "subject label" (not index) in MATLAB files
    for i in i_subs[::-1]:
        if i in Except:
            i_subs.pop( i_subs.index(i) )
    return i_subs


def read_badelecs(Task, Elec_locs):
    import scipy.io as io
    path_text = []
    if Task == 'Rubin':
        path_text = 'analysis_fMRI_prestimconn_rubin_2016'
    elif Task == 'Motion':
        path_text = 'analysis_fMRI_prestimconn_motion_2016'
    elif Task == 'Auditory':
        path_text = 'analysis_fMRI_prestimconn_auditory'
    if not FMRI_PERCEPTION_DATA_ROOT:
        raise ValueError(
            "FMRI_PERCEPTION_DATA_ROOT is unset. Required for read_badelecs(); set env var or functions.py."
        )
    filename = os.path.join(FMRI_PERCEPTION_DATA_ROOT, path_text, 'badelecs_allsubs.mat')

    # load badelecs
    temp = io.loadmat(filename)['badelecs'] # contains badelecs in cell format of subjects*sessions

    if temp.size:
        # exclude bad subjects from badelecs since it contains even already excluded subjects
        params = set_params(Task)
        remove_inds = [ind-1 for ind in params['Except']]
        temp = np.delete(temp, remove_inds, axis=0)

        # concatenate
        temp = temp.reshape(-1)
        badelecs = np.array([])
        for elec_list in temp:
            elec_list = elec_list.reshape(-1, 1)
            badelecs = np.concatenate((badelecs, elec_list), axis=0) if badelecs.size else elec_list
        badelecs = np.unique( badelecs )

        # ---------------------------- extract clean Elec_locs
        Elec_locs_clean = Elec_locs.drop(badelecs, axis=0)
        return badelecs, Elec_locs_clean
    else:
        return np.array([]), Elec_locs


def extract_badelecs_alltasks(Tasks, Elec_locs, remove_NA_network=0):
    badelecs_alltasks = np.array([])
    if remove_NA_network:
        Elec_locs_alltasks = Elec_locs.loc[Elec_locs['System_abv'] != 'N/A', :]
    else:
        Elec_locs_alltasks = Elec_locs

    for Task in Tasks:
        badelecs, Elec_locs_clean = read_badelecs(Task, Elec_locs)
        if badelecs.size:
            badelecs = badelecs - 1 # use index rather than ROInum
            badelecs_alltasks = np.concatenate( (badelecs_alltasks, badelecs) ) if badelecs_alltasks.size else badelecs
        
        Elec_locs_alltasks = Elec_locs_alltasks.iloc[Elec_locs_alltasks.index.isin(Elec_locs_clean.index) , :]
    badelecs_alltasks = np.unique(badelecs_alltasks)
    return badelecs_alltasks, Elec_locs_alltasks


def pool_classification_data(Subjects, params):
    frames = np.array([])
    targets = np.array([])
    sub_label = np.array([])
    trial_label = np.array([])

    for subject in Subjects:
        # extract FC data of this subject
        frames_this_subject = np.array([])
        for condition in subject.conditions:
            frames_this_subject = np.concatenate( (frames_this_subject, subject.classification_data_allsessions[condition]), axis=0, dtype='e') \
                if frames_this_subject.size else subject.classification_data_allsessions[condition]

        # extract target labels for this subject
        target_this_subject = np.array([])
        for condition in subject.conditions:
            temp = np.repeat( subject.conditions[condition], subject.classification_data_allsessions[condition].shape[0], axis=0).reshape((-1,1)).astype('int8')
            target_this_subject = np.concatenate( (target_this_subject, temp), axis=0, dtype='int8' ) \
                if target_this_subject.size else temp

        # normalize data (no need since FC measure has Zscore embedded in it)
        frames_scaled = frames_this_subject

        # FC data encyclopedia
        frames = np.concatenate( (frames, frames_scaled), axis=0, dtype='e') \
            if frames.size else frames_scaled
        targets = np.concatenate( (targets, target_this_subject), axis=0, dtype='e') \
            if targets.size else target_this_subject
        sub_label = np.concatenate( (sub_label, np.repeat(subject.i_sub, frames_scaled.shape[0], axis=0).reshape((-1,1)).astype('int8')), axis=0, dtype='int8') \
            if sub_label.size else np.repeat(subject.i_sub, frames_scaled.shape[0], axis=0).reshape((-1,1)).astype('int8')

        # add other variables
        for condition in subject.conditions:
            # Trial tag encyclopedia
            temp = np.repeat(subject.selected_frames[condition], params['last_N_seconds'], axis=0)
            trial_label = np.concatenate( (trial_label, temp), axis=0, dtype='int8') \
                if trial_label.size else temp

    print('- Classification data of all subjects & sessions is pooled!\n')
    return frames, targets.ravel(), sub_label.ravel(), trial_label.ravel()


def Preprocess_data(data_exist, params, Data_path = os.getcwd(), mode='FC_only'):
    print(f'Selected mode for features: {mode}')
    if not data_exist:
        # extract preprocessed data from all subjects
        Subjects = []
        for i_sub in params['i_subs']:

            # define a subject
            subject = Subject(i_sub, params['Task'])
            # append to subjects list as an object for later reference
            Subjects.append( subject )

            # Prepare classification data
            for session in subject.sessions:
                this_session_data = []
                if 'Activity' in mode:
                    signal = subject.load_activity_data(session, N=params['last_N_seconds'], notif=True)
                    this_session_data.append(signal)
                if 'FC' in mode:
                    FC = subject.load_FC_data(session, N=params['last_N_seconds'], notif=True)
                    FC_vec = subject.vectorize_dFC(FC)
                    this_session_data.append(FC_vec)

                subject.classification_data[session] = subject.cat_trials(this_session_data)
            subject.cat_sessions(params, mode='bypass')

        # pool data across subjects and sessions
        frames, targets, sub_label, trial_label = pool_classification_data(Subjects, params)

        # save data
        Data = {'frames': frames, 'targets': targets, 'sub_label': sub_label, 'trial_label': trial_label}
        filename = os.path.join(Data_path, '%s_%s_Data.pkl' %(params['Task'], mode) )
        with open(filename, 'wb') as f:
            pickle.dump(Data, f)
        f.close()
        filename = os.path.join(Data_path, '%s_%s_Subjects_objects.pkl' %(params['Task'], mode) )
        with open(filename, 'wb') as f:
            pickle.dump(Subjects, f)
        f.close()

    else:
        Data, Subjects = load_data(params['Task'], mode, Data_path)
    return Data, Subjects













# ------------------------------------------------------------------------------------------------ raw data reading/plotting
def collect_activity_data(Subjects, params, notif=False):
    signal = {cond: np.array([]) for cond in Subjects[0].conditions.keys()} # 'condition': all_trials * ROI * time 

    for subject in Subjects:
        for session in subject.sessions:
            this_session_signal = subject.load_activity_data(session, N=params['last_N_seconds'], notif=notif)
            for cond_ind, condition in enumerate(subject.conditions):
                this_cond_signal = this_session_signal[condition] 
                try:
                    this_cond_signal = np.stack(this_cond_signal, axis=-1).transpose([-1, 0, 1]) # trials * ROI * time
                    signal[condition] = np.concatenate( (signal[condition], this_cond_signal), axis=0) if signal[condition].size else this_cond_signal
                except:
                    continue
    print('done!') 
    return signal

def collect_FC_data(Subjects, params, notif=False):
    signal = {cond: np.array([]) for cond in Subjects[0].conditions.keys()} # 'condition': all_trials * ROI * time 

    for subject in Subjects:
        for session in subject.sessions:
            this_session_signal = subject.load_FC_data(session, N=params['last_N_seconds'], notif=notif)
            this_session_signal_vec = subject.vectorize_dFC(this_session_signal)
            for cond_ind, condition in enumerate(subject.conditions):
                this_cond_signal = this_session_signal_vec[condition] 
                try:
                    this_cond_signal = np.stack(this_cond_signal, axis=-1).transpose([-1, 0, 1]) # trials * ROI * time
                    signal[condition] = np.concatenate( (signal[condition], this_cond_signal), axis=0) if signal[condition].size else this_cond_signal
                except:
                    continue
    print('done!') 
    return signal

def randomize_activity_data(signal):
    # data
    data = np.concatenate(list(signal.values()), axis=0)
    # num of trials per condition
    N = np.array( [signal[key].shape[0] for key in signal.keys()] )
    # create random selections
    inds = np.arange( N.sum() )
    np.random.shuffle(inds)
    cond_inds = [None] * 2
    cond_inds[0] = inds[:N[0]]
    cond_inds[1] = inds[N[0]:]
    # separate data
    signal_random = {key: data[cond_inds[ind], :, :] for ind, key in enumerate(signal.keys())}
    return signal_random

def plot_activity_data(signal, time, networks, signal_random=[], figsize=(15, 12)):
    if len(signal_random) > 0:
        has_null = 1
    else:
        has_null = 0

    # find ROIs
    elec_locs = load_Elec_locs()
    ROI = np.where( elec_locs['System_abv'].isin(networks) )[0]

    # plot
    plt.rcParams.update({'font.size':6})
    nrows = np.ceil( np.sqrt(ROI.size) ).astype(int)
    ncols = np.ceil(ROI.size/nrows).astype(int)
    clrs = ['b', 'r']
    fig, axes = plt.subplots(nrows, ncols, figsize=(15,12))
    fig.tight_layout()
    axes = axes.ravel()
    for ind, ax in enumerate(axes):
        if ind < ROI.size:
            for cond_ind, condition in enumerate(signal.keys()):
                temp = signal[condition][:, ROI[ind], :].squeeze()
                temp = temp - np.tile( temp[:, :].mean(axis=-1, keepdims=True), (1,temp.shape[-1]))
                ax.errorbar(x=time, y=np.mean(temp, axis=0), yerr=np.std(temp, axis=0) / np.sqrt(temp.shape[0]), capsize=3, alpha=1, label=condition, color=clrs[cond_ind])

                # plot null data
                if has_null:
                    temp = signal_random[condition][:, ROI[ind], :].squeeze()
                    temp = temp - np.tile( temp[:, :].mean(axis=-1, keepdims=True), (1,temp.shape[-1]))
                    ax.errorbar(x=time, y=np.mean(temp, axis=0), yerr=np.std(temp, axis=0) / np.sqrt(signal[condition].shape[0]), capsize=1, alpha=0.2, color=clrs[cond_ind])

            ax.set_title(f'{elec_locs.iloc[ROI[ind], -1]}: {ROI[ind]}')

    axes[0].legend()
    return axes




# ------------------------------------------------------------------------------------------------ Cross-condition comparisons 
# used for:
# I) feature selection in prediction analysis
# II) extraction of subject level tmaps for network analysis

def compare_across_conditions(signal_ds, target_ds, Measure='ttest', sklearn_nfeatures=100, time=[], q=0.05, plot_flag=0):
    if len(time) == 0:
        time = np.arange(len(signal_ds)) if isinstance(signal_ds, list) else np.arange(1)
    
    output = []
    plot_data = []

    for t, _ in enumerate(time):

        if Measure == 'sklearn':
            # ------------ sklearn feature selection
            _, _, KBEST_estimator = KBEST(signal_ds[t], target_ds[t], sklearn_nfeatures)
            effect_sizes = KBEST_estimator.scores_
            pvals = effect_sizes
            out = {'effect_sizes': effect_sizes, 'pvals': pvals}

        else:
            if Measure in ['montecarlo', 'bootstrap']:
                effect_sizes, pvals, _, _ =  Run_permutation_test(signal_ds[t], target_ds[t], measure=Measure)
                # significant features
                good_features_inds = np.where( Benjamini_hochberg_correction(pvals, q=q) == 1)[0]

            elif Measure == 'ttest':                # ------------ two sample t test (run separate for negative and positive edges because t and p won't have a monotonic relationship; find edges for each tail at q<0.05 separately)
                temp_hits = signal_ds[t][target_ds[t].reshape(-1) == 1, :]
                temp_misses = signal_ds[t][target_ds[t].reshape(-1) == 0, :]
                effect_sizes, pvals = ttest_ind(temp_hits, temp_misses, axis=0, equal_var=False, alternative='two-sided')
                good_features_inds = np.where( Benjamini_hochberg_correction(pvals, q=q) == 1)[0].reshape(-1, 1)

            out = {'effect_sizes': effect_sizes, 'pvals':pvals, 'sig': good_features_inds}
            plot_data.append( good_features_inds.size )
        output.append( out )

    # plot
    if (plot_flag == 1) & (Measure != 'sklearn'):
        plt.figure(figsize=(12,3))
        plt.plot(time, plot_data)
        plt.title(f'Method: {Measure}')
        plt.xlabel('Time(s)')
    
    return output


def Run_permutation_test(signal, targets, measure='montecarlo'):
    import pandas as pd
    df_indices = pd.DataFrame(targets, columns=['targets'])
    df = pd.DataFrame(signal)

    cond0_inds = np.where( df_indices.loc[:, 'targets'] == 0 )[0]
    cond1_inds = np.where( df_indices.loc[:, 'targets'] == 1 )[0]

    cond0_df = df.iloc[cond0_inds, :]
    cond1_df = df.iloc[cond1_inds, :]
    if measure == 'montecarlo':
        zscore, pvals, mean, mean_null = montecarlo(np.array(cond1_df), np.array(cond0_df))
    elif measure == 'bootstrap':
        zscore, pvals, mean, mean_null = bootstrap(np.array(cond1_df), np.array(cond0_df))

    return zscore, pvals, mean, mean_null


def montecarlo(a, b, mode='two-sided', Repeat=500): # observation on dim0; dim1 is variables
    Na = a.shape[0]
    Nb = b.shape[0]
    Nc = Na + Nb

    mean_null = np.empty( (Repeat, a.shape[1]) )
    for repeat in range(Repeat):
        c = np.vstack((a, b))
        inds = np.random.randint(0, Nc, Na)
        a_null = c[inds, :]
        b_null = np.delete(c, inds, axis=0)
        mean_null[repeat, :] = a_null.mean(axis=0) - b_null.mean(axis=0)

    mean = a.mean(axis=0) - b.mean(axis=0)
    zscore = (mean - mean_null.mean(axis=0) ) / mean_null.std(axis=0)

    if mode == 'two-sided':
        exceeding = ( np.abs(mean_null) > np.abs( np.tile(mean, [Repeat, 1]) ) ).sum(axis=0)
    elif mode == 'one-sided':
        exceeding = ( mean_null > np.tile(mean, [Repeat, 1]) ).sum(axis=0)
    pvals = exceeding / Repeat

    return zscore, pvals, mean, mean_null


def bootstrap(a, b, mode='two-sided', Repeat=500): # observation on dim0; dim1 is variables;
    # a is real data
    # b is null data; to be resampled

    Na = a.shape[0]
    Nb = b.shape[0]

    mean = a.mean(axis=0)

    mean_null = np.empty( (Repeat, a.shape[1]) )
    for repeat in range(Repeat):
        inds = np.random.randint(0, Nb, Nb)
        b_resampled = b[inds]
        mean_null[repeat, :] = b_resampled.mean(axis=0)
    
    zscore = (mean - mean_null.mean(axis=0) ) / mean_null.std(axis=0)

    if mode == 'two-sided':
        exceeding = ( np.abs(mean_null) > np.abs( np.tile(mean, [Repeat, 1]) ) ).sum(axis=0)
    elif mode == 'one-sided':
        exceeding = ( mean_null > np.tile(mean, [Repeat, 1]) ).sum(axis=0)
    pvals = exceeding / Repeat

    return zscore, pvals, mean, mean_null


def extract_good_edges_inds(pvals, Time, target_times):
    good_edges_inds = []
    for time in target_times:
        ind = int( np.where(Time == time)[0] )
        good_edges_inds.append( pvals[ind]['sig'] )
    good_edges_inds = np.unique(np.concatenate(good_edges_inds, axis=0))
    print( f'Size of total good edges: {good_edges_inds.shape}' )
    return good_edges_inds











# ------------------------------------------------------------------------------------------------ Machine learning analysis

def split_data(Data, Approach ='pooled', test_trial=0, kfold=5, Test_size = 0.2, selected_sub = 1):
    frames = Data['frames']
    targets = Data['targets']
    sub_label = Data['sub_label']
    trial_label = Data['trial_label']
    
    if Approach == 'pooled': 
        # split data manually
        output = split_pooled_data(frames, targets, sub_label, trial_label, kfold=kfold, test_size=Test_size)
        print('- Data has been split into %d folds!\n' % (kfold))


    # elif Approach == 'LOOM':
    #     X_train = frames[ np.where(sub_label != selected_sub)[0], : ]
    #     X_test = frames[ np.where(sub_label == selected_sub)[0], : ]
    #     y_train = targets[ np.where(sub_label != selected_sub)[0] ]
    #     y_test = targets[ np.where(sub_label == selected_sub)[0] ]
    #     print('- Subject %d has been left out as a test set!\n' % selected_sub)
    #     others = {}

    # elif Approach == 'individual':
    #     X = frames[ np.where( sub_label == selected_sub )[0], : ]
    #     y = targets[ np.where( sub_label == selected_sub )[0] ]
    #     trial_label_this_individual = trial_label[ np.where( sub_label == selected_sub )[0] ]
    #     # pick a random frame from each trial as the test frame
    #     trial_label_this_individual_sorted = np.unique(np.sort(trial_label_this_individual)) # This is the list of indices of this subject trials in the main dataset
    #     test_trial_ind = trial_label_this_individual_sorted[test_trial] # extract the actual index of desired trial in the whole dataset knowing which trial of this subject is needed.
    #     inds = np.where(trial_label_this_individual == test_trial_ind)[0] # extract what row of data should be extracted knowing what is the trial index in the data 
    #     X_test = X[inds, :]
    #     y_test = y[inds].reshape(-1)
    #     X_train = np.delete(X, inds, axis=0)
    #     y_train = np.delete(y, inds, axis=0)
    #     others = {}

    return output


def split_pooled_data(frames, targets, sub_label, trial_label, kfold=5, test_size=0.2):
    df = pd.DataFrame([targets, sub_label, trial_label]).transpose()
    df.columns = ['targets', 'sub_label', 'trial_label']
    df['inds'] = df.index

    # separate train data, find inds per group, unstack
    df1 = df.groupby(['targets', 'sub_label']).apply(find_indices_for_split, kfold=kfold).unstack()
    
    output = [None] * kfold
    for this_fold in range(kfold):

        # pool together all inds of all groups for this fold
        inds = np.array([])
        for i in range( df1.shape[0] ):
            for j in range( df1.shape[1] ):
                temp_inds = df1.iloc[i, j][this_fold].reshape(-1, 1)
                inds = np.concatenate((inds, temp_inds), axis=0) if inds.size else temp_inds
        inds = inds.flatten()

        X_test = frames[inds, :]
        X_train = np.delete(frames, inds, axis=0)
        y_test = targets[inds]
        y_train = np.delete(targets, inds)
        sub_label_test = sub_label[inds]
        sub_label_train = np.delete(sub_label, inds)
        trial_label_test = trial_label[inds]
        trial_label_train = np.delete(trial_label, inds)

        train = {'X_train': X_train, 'y_train': y_train}
        test = {'X_test': X_test, 'y_test': y_test}
        others = {'sub_label_train': sub_label_train, 'sub_label_test': sub_label_test, 'trial_label_train': trial_label_train, 'trial_label_test': trial_label_test}

        output[this_fold] = (train, test, others, inds)

    # # fact check
    # for fold1 in range(kfold):
    #     print( f'size of {fold1+1} fold is {output[fold1][3].shape}' )
    #     for fold2 in range(kfold):
    #         if fold1 < fold2:
    #             print(f'Overlap of indices between folds {1+fold1} and {1+fold2} is {np.intersect1d(output[fold1][3], output[fold2][3])}')

    return output


def find_indices_for_split(grp, kfold=5, frac=0.2):
    num_trials = grp['trial_label'].unique().size
    fold_size = np.floor(num_trials / kfold).astype(int)
    extra_trials = num_trials - kfold * fold_size
    trials = np.arange(num_trials).reshape(-1)
    np.random.shuffle(trials)

    sample_inds = [None] * kfold
    for this_fold in np.arange(kfold):
        if extra_trials > 0:
            add_one = 1
            extra_trials -= 1
        else:
            add_one = 0
        trials_this_fold = trials[:fold_size + add_one]
        trials = np.delete(trials, np.arange(fold_size))
            
        sample_inds[this_fold] = grp.loc[grp['trial_label'].isin(trials_this_fold), 'inds'].to_numpy()

    # shuffle order of folds to remove imbalances in number of samples when aggregated over subjects
    # np.random.shuffle(sample_inds)
    return sample_inds



def build_SVM(X_train, X_test, y_train, y_test, target_labels, plot=0, Verbose=0):
    svc = svm.SVC(verbose=False, random_state=0, class_weight='balanced')
    param_grid = {'C': np.logspace(-1, 4, 8), 'gamma': np.logspace(-5, 1, 8), 'kernel': ['rbf']}
    clf = GridSearchCV(svc, param_grid, verbose=Verbose, n_jobs=-1, cv=3)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf.fit(X_train_scaled, y_train)
    predicted = clf.predict(X_test_scaled)
    
    Confusion_Mat = metrics.confusion_matrix(y_test, predicted)
    accuracy = accuracy_score(y_test, predicted)

    if plot:
        fig, ax = plt.subplots(1, 1, figsize=(6,5))
        h1 = plt.imshow( Confusion_Mat / Confusion_Mat.sum(), cmap='gray', aspect= 'auto', interpolation='None')
        for i in range(Confusion_Mat.shape[0] - 1, -1, -1):
            for j in range( Confusion_Mat.shape[1] ):
                plt.text(j - 0.1, i, str(Confusion_Mat[i, j]), color='r', fontsize=20)
        cbar = fig.colorbar(h1, ax=ax)
        cbar.ax.set_ylabel('Percentage of all occurences')
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.xticks([0, 1], target_labels)
        plt.yticks([0, 1], target_labels)
        plt.title( 'Accuracy = ' + str(np.round(accuracy * 100)) + '%' )
        plt.savefig('Confusion_Matrix_pooled.png')

    return clf, scaler, Confusion_Mat, accuracy


def KBEST(X_train, y_train, KBEST, X_test=None):
    estimator = GenericUnivariateSelect(f_classif, mode='k_best', param=KBEST).fit(X_train, y_train)
    X_train_kbest = estimator.transform(X_train)
    if X_test != None:
        X_test_kbest = estimator.transform(X_test)
    else:
        X_test_kbest = None
    return X_train_kbest, X_test_kbest, estimator


def extract_metric(Results, Measure, target_labels=None, Repeat=100):
    np.random.seed(42)
    
    if Measure in ['recall_score', 'precision_score']:        
        real_scores = {label: np.empty((len(Results), 1)) for label in target_labels}
        null_scores = {label: np.empty((len(Results), Repeat)) for label in target_labels}
    else:
        real_scores = np.empty((len(Results), 1))
        null_scores = np.empty((len(Results), Repeat))

    for epoch, Results_temp in enumerate(Results):
        # extract estimator and predict output
        X_test, y_test = Results_temp['Test_data']
        estimator = Results_temp['SVM']
        scaler = Results_temp['Scaler']
        predicted = estimator.predict( scaler.transform(X_test) )
        
        # calculate metrics
        if Measure in ['recall_score', 'precision_score']:
            for pos_label, label in enumerate(target_labels):
                real_scores[label][epoch] = eval(Measure)(y_test, predicted, pos_label=pos_label)
                for repeat in range(Repeat):
                    y_test_null = np.array(y_test)
                    np.random.shuffle(y_test_null)
                    null_scores[label][epoch, repeat] = eval(Measure)(y_test_null, predicted, pos_label=pos_label)

        else:
            real_scores[epoch] = eval(Measure)(y_test, predicted)
            for repeat in range(Repeat):
                y_test_null = np.array(y_test)
                np.random.shuffle(y_test_null)
                null_scores[epoch, repeat] =  eval(Measure)(y_test_null, predicted)
    
    return real_scores, null_scores




# ------------------------------------------------------------------------------------------------ network analysis of predictive edges (predictiveness)
def extract_predictiveness(Data, Subjects, params, q=0.05, Measure='ttest'):
    conds = Subjects[0].conditions
    Time = np.arange(-5, params['last_N_seconds'] - 5)
    N_subs = len(Subjects)
    predictiveness = [ np.array([]) ] * N_subs
    predictiveness_pvals = [ np.array([]) ] * N_subs
    predictiveness_sign = [ np.array([]) ] * N_subs

    for subject_counter, subject in enumerate(Subjects):

        # create data tags
        time_vec = np.tile(Time, int(Data['targets'].size / params['last_N_seconds']))
        df = pd.DataFrame([Data['targets'], Data['sub_label'], Data['trial_label'], time_vec]).transpose()
        df.columns = ['condition', 'subject', 'trial', 'time']

        # prepare data for t-test in each timepoint separately
        signal_ds = []
        target_ds = []
        for time in Time:
            signal_this_time = np.array([])
            target_this_time = np.array([])
            for condition in conds.keys():
                inds = np.where( (df['subject'] == subject.i_sub) & (df['time'] == time) & (df['condition'] == Subjects[0].conditions[condition]) )[0]
                temp = Data['frames'][inds, :]
                target = np.repeat(conds[condition], temp.shape[0], axis=0)
                signal_this_time = np.concatenate( (signal_this_time, temp), axis=0) if signal_this_time.size else temp
                target_this_time = np.concatenate( (target_this_time, target), axis=0) if target_this_time.size else target
            signal_ds.append( signal_this_time )
            target_ds.append( target_this_time )

        # run t-test for this timepoint
        output = compare_across_conditions(signal_ds, target_ds, time=Time, q=q, Measure=Measure)

        # merge results across timepoints
        for time_ind, _ in enumerate(Time):
            temp = np.abs( output[time_ind]['effect_sizes'].reshape(-1,1) )
            predictiveness[subject_counter] = np.concatenate( (predictiveness[subject_counter], temp), axis=-1) if predictiveness[subject_counter].size else temp

            temp = output[time_ind]['pvals'].reshape(-1,1)
            predictiveness_pvals[subject_counter] = np.concatenate( (predictiveness_pvals[subject_counter], temp), axis=-1) if predictiveness_pvals[subject_counter].size else temp

        # for an edge, select best predictiveness (largest absolute effect size) across all time points of baseline
        predictiveness[subject_counter] = predictiveness[subject_counter].max(axis=-1)
        predictiveness_pvals[subject_counter] = predictiveness_pvals[subject_counter].min(axis=-1)
        
    # stack all remaining subjects
    predictiveness = np.squeeze( np.stack(predictiveness, axis=1) )
    predictiveness_pvals = np.squeeze( np.stack(predictiveness_pvals, axis=1) )

    return predictiveness, predictiveness_pvals



def extract_predictiveness_sign(Subjects, Elec_locs_clean, params, plot=0):
    conds = Subjects[0].conditions

    Signal = collect_FC_data(Subjects, params, notif=False)

    for (condition, condition_val) in conds.items():
        if condition_val:
            FC_vec_targets = Signal[condition][:, :, :7].mean(-1).mean(0).reshape(-1, 1)
            FC_hit = de_vectorize_FC(FC_vec_targets, N=Elec_locs_clean.shape[0])
            title_hit = condition
        else:
            FC_vec_nontargets = Signal[condition][:, :, :7].mean(-1).mean(0).reshape(-1, 1)
            FC_miss = de_vectorize_FC(FC_vec_nontargets, N=Elec_locs_clean.shape[0])
            title_miss = condition

    predictiveness_sign = np.sign( FC_vec_targets - FC_vec_nontargets ).flatten()

    if plot:
        fig, ax = plt.subplots(1, 3, figsize=(20, 8))
        ax = ax.ravel()
        _ = plot_connectome(FC_hit, Elec_locs_clean, ax[0], sorted=1, zscored=0, title=title_hit)
        _ = plot_connectome(FC_miss, Elec_locs_clean, ax[1], sorted=1, zscored=0, title=title_miss)
        _ = plot_connectome(FC_hit - FC_miss, Elec_locs_clean, ax[2], sorted=1, zscored=0, title='Target - NonTarget')

    return predictiveness_sign


def match_features_alltasks(vector, Task, Elec_locs, badelecs_alltasks):
    badelecs, _ = read_badelecs(Task, Elec_locs)
    if badelecs.size:
        badelecs = badelecs - 1 # use index rather than ROInum
    
    # build fake FC with marked to_be_removed electrodes
    temp = np.ones((Elec_locs.shape[0], 1))
    temp[ badelecs_alltasks.astype(int) ] = 0
    FC_temp = temp @ temp.transpose()

    # drop what is already dropped
    already_removed_indices = badelecs_alltasks[ np.isin(badelecs_alltasks, badelecs, invert=False) ].astype(int)
    print_temp = already_removed_indices.size
    print( f'{print_temp} edges were already removed from {Task} task' )
    FC_temp = np.delete(FC_temp, already_removed_indices, axis=0)
    FC_temp = np.delete(FC_temp, already_removed_indices, axis=1)

    # mark what is needed to be dropped
    FC_temp_vec = vectorize_FC(FC_temp)
    to_be_removed_indices = np.where( FC_temp_vec == 0 )[0]

    # drop predictiveness rows
    if vector.ndim == 1:
        vector = np.delete(vector, to_be_removed_indices)
    else:
        vector = np.delete(vector, to_be_removed_indices, axis=0)

    return vector







# ------------------------------------------------------------------------------------------------ Save/load analysis
def save_Elec_locs():
    df = pd.read_excel('dosenbach_coords.xls')
    df = pd.DataFrame(df)
    df = df.iloc[1:, 2:7]
    df.columns = ['X', 'Y', 'Z', 'Color', 'System']
    df = df.rename_axis(index='ROInum', columns='Position')
    df.loc[ df.Color == 'Pale blue', 'Color'] = 'Peru'
    # df = df.sort_values(by='Color')

    # create network abbreviation for plotting purposes
    abv_dict = {'Uncertain':'N/A', 'Sensory/somatomotor Hand':'Hand', 'Sensory/somatomotor Mouth':'Mouth', 'Cingulo-opercular Task Control':'CO', 'Auditory':'Aud', 'Default mode':'DM', 'Memory retrieval?':'Mem', 'Ventral attention':'VA', 'Visual':'Vis', 'Fronto-parietal Task Control':'FP',  'Salience':'Sal',  'Subcortical':'Sub', 'Cerebellar': 'Cer', 'Dorsal attention':'DA'}
    df['System_abv'] = df['System'].map(abv_dict)

    with open('Elec_locs.pkl', 'wb') as f:
        pickle.dump(df, f)    
    f.close()

    print(len(df))

    print( df.loc[217, 'X'] )

    df.head(5)


def load_Elec_locs():
    with open('Elec_locs.pkl', 'rb') as f:
        Elec_locs = pickle.load(f)    
    f.close()        
    return Elec_locs


def load_results(Path, Task, Approach='pooled', mode='FC_only'):
    warning_flag = 1
    txt = 'Results_%s_%s_%s_timeresolvedFS_sklearn_kfold.pkl' %(Task, Approach, mode) 

    files = os.listdir( Path['Results'] )
    for file in files:
        if file == txt:
            with open(os.path.join(Path['Results'], file), 'rb') as f:
                results = pickle.load( f )
            f.close()
            warning_flag = 0

    if warning_flag:
        print( Task + ' results was NOT loaded!' )
    else:            
        print( Task + ' results was loaded!' )

    if Task == 'Motion':
        for ind in range(len(results)):
            results[ind]['params']['target_labels'] = ['Miss', 'Hit']
    return results


def load_data(Task, mode, Data_path=os.getcwd()):       
    filename = os.path.join(Data_path, '%s_%s_Data.pkl' %(Task, mode) )
    with open(filename, 'rb') as f:
        Data = pickle.load(f)
    f.close()

    filename = os.path.join(Data_path, '%s_%s_Subjects_objects.pkl' %(Task, mode) )
    with open(filename, 'rb') as f:
        Subjects = pickle.load(f)
    f.close()

    return Data, Subjects







# ------------------------------------------------------------------------------------------------ NetworkX Graph analysis
def initialize_plotting_options(Mode='large'):
    if Mode == 'large':
        options = {
        'node_size': 60,
        'label_size': 14,
        'edge_width_scaler': 5,
        'with_labels': False,
        'edge_color': 'gray'
        }
    elif Mode == 'medium':
        options = {
        'node_size': 40,
        'label_size': 12,
        'edge_width_scaler': 2.5,
        'with_labels': False,
        'edge_color': 'gray'
        }
    elif Mode == 'small':
        options = {
        'node_size': 10,
        'label_size': 8,
        'edge_width_scaler': 0.5,
        'with_labels': False,
        'edge_color': 'gray'
    }
    return options



def plot_connectome(FC, Elec_locs_clean, ax, sorted=1, zscored=0, title=''):
    plt.sca(ax)
    ax.set_aspect(1)
    
    if zscored:
        mu = np.nanmean(FC)
        sigma = np.nanstd(FC)
        FC = (FC - mu) / sigma
    
    if sorted:    
        Elec_locs_clean['FC_indices'] = np.arange(Elec_locs_clean.shape[0])
        
        # list of networks
        sorter = list( pd.unique( Elec_locs_clean.System_abv ) )
        Elec_locs_clean = Elec_locs_clean.sort_values(by=['System_abv', 'ROInum'], key=lambda column: column if column.name != 'System_abv' else column.map(lambda e: sorter.index(e)))
        # Elec_locs_clean = Elec_locs_clean.sort_values(by=['Color', 'ROInum'])

        Elec_locs_clean['tick_indices'] = np.arange(Elec_locs_clean.shape[0])

        sorting_inds = Elec_locs_clean['FC_indices'].to_numpy()
        FC_sorted = deepcopy(FC)
        FC_sorted = FC[sorting_inds, :]
        FC_sorted = FC_sorted[:, sorting_inds]
    
        tcks = Elec_locs_clean.groupby(by='System_abv')['tick_indices'].median().astype(int)
        lines = Elec_locs_clean.groupby(by='System_abv')['tick_indices'].max().astype(int)

        sns.heatmap(FC_sorted, ax=ax, cmap='seismic', cbar_kws={"shrink": .5})

        _ = plt.xticks(ticks=tcks, labels=tcks.index.to_numpy(), rotation=90)
        _ = plt.yticks(ticks=tcks, labels=tcks.index.to_numpy(), rotation=0)
        for network_ind in range( lines.shape[0]):
            if lines[network_ind]< lines.max():
                plt.axhline(y = lines[network_ind], color = 'k', linestyle = '-', linewidth = 2)
                plt.axvline(x = lines[network_ind], color = 'k', linestyle = '-', linewidth = 2)

    else:
        sns.heatmap(FC, ax=ax, cmap='seismic', cbar_kws={"shrink": .5})

        tcks = np.arange(0, FC.shape[0], 20)
        _ = plt.xticks(ticks=tcks, labels=tcks, rotation=90)
        _ = plt.yticks(ticks=tcks, labels=tcks, rotation=0)
    return ax 



def create_graph(FC, Elec_locs, sorted=1):    
    # make sure you add the network nodes in order for color and index
    Elec_locs = Elec_locs.reset_index()

    if sorted:        
        Elec_locs_Sorted_by_Color = Elec_locs.sort_values(by=['Color', 'ROInum'])
        Nodes = np.array(Elec_locs_Sorted_by_Color.ROInum.values )
        Nodes_FC_inds = np.array( Elec_locs_Sorted_by_Color.index )

        # mark some nodes as with_label to plot the network labels in the graph
        node_with_label = {} 
        for network in Elec_locs.System.unique():
            inds = Elec_locs.loc[ Elec_locs.System == network, 'ROInum' ].to_numpy() # get Nodes names not indices
            inds = np.sort( inds )
            node_with_label[network] = inds[ np.floor( inds.size / 2 ).astype(np.int8) ] # pick the name in the middle
    
    else:
        Nodes = np.array( Elec_locs['ROInum'] )
        Nodes_FC_inds = np.arange(Nodes.size)

    # construct graphs of the connectomes
    G = nx.Graph()
    for node in Nodes:
        clr = Elec_locs.loc[Elec_locs['ROInum'] == node, 'Color'].to_numpy()[0]

        if sorted:
            node_with_label_flag = ( node in list(node_with_label.values()) )
            if node_with_label_flag:
                G.add_node( node, Color=clr, label=Elec_locs.loc[Elec_locs['ROInum'] == node, 'System_abv'].to_numpy()[0]) 
            else:
                G.add_node( node, Color=clr, label='') 

        else:
            G.add_node( node, Color=clr, label='') 

    for node1, node1_FC_ind in zip(Nodes, Nodes_FC_inds):
        for node2, node2_FC_ind in zip(Nodes, Nodes_FC_inds):
            weight = FC[node1_FC_ind, node2_FC_ind]
            if (node1_FC_ind < node2_FC_ind) & (weight != 0):
                G.add_edge(node1, node2, weight=weight)

    return G 



def draw_network(G, ax=None, options=None, curved_edges=False, edge_contrast=1):
    # is the network edges signed
    edges = np.array( [G[u][v]['weight'] for u,v in list(G.edges())] )
    if edges.min() > 0:
        Network_is_signed = 0
    else:
        Network_is_signed = 1

    # extract position of the nodes
    pos = nx.layout.circular_layout(G)
    if ax == None:
        ax = plt.gca()
    # plot the nodes only
    Colormap = nx.get_node_attributes(G, 'Color') 
    Node_colors = [Colormap.get(key) for key in Colormap.keys()]
    Node_sizes = np.array( [np.abs( G.degree(node, weight='weight') ) for node in G.nodes()] )
    Node_sizes = (Node_sizes - Node_sizes.min()) / (Node_sizes.max() - Node_sizes.min()) 
    Node_sizes = np.clip(Node_sizes, 0.2, 1)
    Node_alphas = Node_sizes
    Node_sizes = Node_sizes * options['node_size']
    nx.draw_networkx_nodes(G, ax=ax, pos=pos, node_color=Node_colors, node_size=Node_sizes, alpha=Node_alphas)

    if curved_edges:
        # extract the center of mass for each community
        com_center = {}
        color_set = set( Node_colors )
        for clr in color_set:
            node_subset = [node for node in G.nodes() if (Colormap[node] == clr)]
            # average the positions (more robust than using the label node)
            com_center[clr] = np.concatenate([[pos[node]] for node in node_subset], axis=0).mean(axis=0) * 0.7
        
        # plot curved edges
        edge_dict = {'edge_lines': [], 'edge_colors': [], 'edge_weights': [], 'edge_alphas': []}
        for node1, node2 in list(G.edges()):
            if Network_is_signed & (G[node1][node2]['weight'] > 0):
                edge_dict['edge_colors'].append( colors.to_rgb('red') )
            elif Network_is_signed & (G[node1][node2]['weight'] < 0):
                edge_dict['edge_colors'].append( colors.to_rgb('blue') )
            else:
                edge_dict['edge_colors'].append( colors.to_rgb('gray') )

            # is the node between-network or within-network
            if Colormap[node1] ==  Colormap[node2]:
                # edge_dict['edge_colors'].append( colors.to_rgb(Colormap[node1]) )
                # determine knots for the curvy line of the edge
                x = np.array( [pos[node1][0], com_center[ Colormap[node1] ][0], pos[node2][0]] )
                y = np.array( [pos[node1][1], com_center[ Colormap[node1] ][1], pos[node2][1]] )
                k_degree = 2 # degree of polynomial fit
            else:
                # determine knots for the curvy line of the edge
                c_temp = (com_center[ Colormap[node1] ] + com_center[ Colormap[node2] ]) / 2
                c_temp = c_temp / np.linalg.norm(c_temp) * 0.3
                x = np.array( [pos[node1][0], com_center[ Colormap[node1] ][0], c_temp[0], com_center[ Colormap[node2] ][0], pos[node2][0]] )
                y = np.array( [pos[node1][1], com_center[ Colormap[node1] ][1], c_temp[1], com_center[ Colormap[node2] ][1], pos[node2][1]] )
                k_degree = 3 # degree of polynomial fit

            # extract the curvy line
            cv = np.vstack((x, y)).transpose()
            count = cv.shape[0]
            degree = np.clip(k_degree,1,count-1)
            kv = np.clip(np.arange(count+degree+1)-degree,0,count-degree)
            max_param = count - degree
            spline = interpolate.BSpline(kv, cv, degree)
            edge_dict['edge_lines'].append( spline(np.linspace(0,max_param,100)) )
            # determine the weight of edge
            edge_dict['edge_weights'].append( G[node1][node2]['weight'] )

        # normalize absolute strength of edges between 0 and 1 
        edge_dict['edge_weights'] = np.abs( np.array( edge_dict['edge_weights'] ) )
        edge_dict['edge_weights'] = np.clip( ( edge_dict['edge_weights'] - edge_dict['edge_weights'].min() ) / (edge_dict['edge_weights'].max() - edge_dict['edge_weights'].min()), 0.05, 1) ** edge_contrast
        # determine the alpha of edge
        edge_dict['edge_alphas'] = np.clip( edge_dict['edge_weights'], 0.4, 0.8) ** edge_contrast

        # plot all edges
        edge_collection = LineCollection(edge_dict['edge_lines'], color=edge_dict['edge_colors'], linewidth=edge_dict['edge_weights'] * options['edge_width_scaler'], linestyle='solid', alpha=edge_dict['edge_alphas'])
        ax.add_collection(edge_collection)
    
    else:
        if Network_is_signed:
            edge_color = np.array( [colors.to_rgb('red') if (G[u][v]['weight'] > 0) else 
                                    colors.to_rgb('blue') if (G[u][v]['weight'] < 0) else 
                                    colors.to_rgb('gray') 
                                    for u,v in list(G.edges())] )
        else:
            edge_color = colors.to_rgb('gray')
        edge_width = np.array( [np.abs( G[u][v]['weight'] ) for u,v in list(G.edges())] )
        edge_width = np.clip( ( edge_width - edge_width.min() ) / ( edge_width.max() - edge_width.min() ), 0, 1) ** edge_contrast
        edge_alpha = np.clip(edge_width, 0, 0.8) ** edge_contrast
        nx.draw_networkx_edges(G, ax=ax, pos=pos, width=edge_width * options['edge_width_scaler'], edge_color = edge_color, alpha = edge_alpha)
    
    ax.set_aspect(1)
    ax.axis(False)
    draw_network_labels(G, ax, options)


def draw_network_labels(G, ax, options):
    if 'label_size' in options.keys():
        label_size = options['label_size']
    else:
        label_size = 7

    pos = nx.layout.circular_layout(G)
    center_x = np.array([pos[node][0] for node in G]).mean()
    center_y = np.array([pos[node][1] for node in G]).mean()
    
    rotation = {}
    for node in G.nodes():
        x = (pos[node][0] - center_x) * 1.25 + center_x
        y = (pos[node][1] - center_y) * 1.25 + center_y
        angle = np.arctan(pos[node][1] / pos[node][0]) / np.pi * 180
        text = G.nodes[node]['label']
        if x > center_x:
            rotation = (angle - 90) + ( pos[node][0] < 0 ) * 180 + 90
            ax.text(x, y, text.ljust(10), rotation=rotation, fontsize=label_size, ha='center', va='center')
        else:
            rotation = (angle - 90) + ( pos[node][0] < 0 ) * 180 - 90
            ax.text(x, y, text.rjust(10), rotation=rotation, fontsize=label_size, ha='center', va='center')



def count_edges_per_RSN(G, Elec_locs):
    weights = list( nx.get_edge_attributes(G,'weight').values() )
    
    RSN = {key: Elec_locs.loc(Elec_locs.System == key).sum() for key in pd.unique(Elec_locs.System)}

    Counter = {key: 0 for key in RSN.keys()}
    for ind, edge in enumerate(G.edges):
        Counter[ Elec_locs.loc[edge[0], 'System'] ] = Counter[ Elec_locs.loc[edge[0], 'System'] ] + weights[ind]
        Counter[ Elec_locs.loc[edge[1], 'System'] ] = Counter[ Elec_locs.loc[edge[1], 'System'] ] + weights[ind]

    Counter = {key: Counter[key] / RSN[key] for key in Counter.keys()}

    return Counter








# ------------------------------------------------------------------------------------------------ NBS analysis
def extract_communities_from_dataframe(Elec_locs):
    networks = list( pd.unique( Elec_locs.System_abv ) )
    indices = np.array( Elec_locs.index.values )
    comms = []
    for net in networks:
        this_net_inds = np.where(Elec_locs['System_abv'] == net)[0]
        node_set = set( indices[ this_net_inds ] )
        comms.append( node_set )
    return comms

def prep_comms_for_BrainX(comms):
    # reset node indices in communities to start from 0
    for k, comm in enumerate(comms):
        comm = list(comm)
        for ind, element in enumerate(comm):
            comm[ind] = element - 1
        comm = set(comm)
        comms[ k ] = comm
    return comms

def extract_collective_graphs(Data, Elec_locs):
    # create a dataframe from the data
    df = pd.DataFrame(Data['frames'])
    i_subs = np.sort( np.unique(Data['sub_label']) )

    FC_target = [None] * len(i_subs)
    FC_nontarget = [None] * len(i_subs)
    G_target = [None] * len(i_subs)
    G_nontarget = [None] * len(i_subs)
    for i_sub, sub_label in enumerate(i_subs):
        # calculate cross-label difference for each edge
        target_inds = np.where( (Data['targets'] == 1) & (Data['sub_label'] == sub_label) )[0]
        nontarget_inds = np.where( (Data['targets'] == 0)  & (Data['sub_label'] == sub_label) )[0]

        # extract vectorized frames
        FCvec_target = df.iloc[target_inds, :].mean(axis=0).to_numpy()
        FCvec_nontarget = df.iloc[nontarget_inds, :].mean(axis=0).to_numpy()

        # extract FCs
        FC_target[i_sub] = normalize_FC( de_vectorize_FC(FCvec_target, len(Elec_locs)) )
        FC_nontarget[i_sub] = normalize_FC( de_vectorize_FC(FCvec_nontarget, len(Elec_locs)) )

        # create graphs
        G_target[i_sub] = create_graph(FC_target[i_sub], Elec_locs, sorted=0)
        G_nontarget[i_sub] = create_graph(FC_nontarget[i_sub], Elec_locs, sorted=0)

    out = {}
    out['FCs'] = (FC_target, FC_nontarget)
    out['Graphs'] = (G_target, G_nontarget)
    return out

def normalize_FC(FC):
    FC = np.where(FC < 0, 0, FC)
    FC = FC / np.nanmax( FC.flatten() )
    return FC


def extract_modularity(out, comms):
    N_subs = len( out['Graphs'][0] )
    N_comms = len(comms)
    temp_target = np.empty( (N_subs, N_comms) )
    temp_nontarget = np.empty( (N_subs, N_comms) )
    for i_sub in range( N_subs ):
        temp_target[i_sub, :] = calculate_modularity_metric(out['Graphs'][0][i_sub], comms)
        temp_nontarget[i_sub, :] = calculate_modularity_metric(out['Graphs'][1][i_sub], comms)
    return (temp_nontarget, temp_target)

def calculate_modularity_metric(G, comms, gamma=1):
    modularity = np.empty(len(comms))
    for ind, comm in enumerate(comms):
        m = G.size(weight='weight') # / (len(comm) / len(G.nodes()))
        WD = np.array( [G[u][v]['weight'] for u,v in G.edges() if (u in comm) & (v in comm) & (G[u][v]['weight'] > 0)] ).sum()
        total_D = np.array( [G.degree(weight='weight')[u] for u in G.nodes() if (u in comm)] ).sum()
        modularity[ind] = WD/m - gamma * ( total_D/(2*m) )**2
    return modularity


# def extract_global_Eff(out):
#     N = len( out['Graphs'][0] )
#     temp_target = []
#     temp_nontarget = []
#     for i_sub in range( N ):
#         temp_target.append( nx.global_efficiency(out['Graphs'][0][i_sub]) )
#         temp_nontarget.append( nx.global_efficiency(out['Graphs'][1][i_sub]) )
#     return (temp_target, temp_nontarget)








# ------------------------------------------------------------------------------------------------ Miscellaneous tools
def shuffle_across_rows_independently(matrix):
    df = pd.DataFrame(matrix)
    out = df.apply(lambda x: np.random.permutation(x), axis=0, raw=True)
    return out


def Benjamini_hochberg_correction(pvals, q=0.05, alternative='one_sided'):
    if alternative == 'two_sided':
        q = q/2

    # for postive tail
    pvals = pvals.reshape(-1)
    pvals_sorted = np.sort(pvals)
    pvals_sorted = pvals_sorted / np.arange(1, 1 + pvals.size) * pvals.size
    threshold_ind = np.where( pvals_sorted > q)[0]
    if len(threshold_ind) == 0:
        out_pos = np.ones_like(pvals)
    else:
        threshold_ind = threshold_ind.min() - 1
        if threshold_ind < 0:
            out_pos = np.zeros_like(pvals)
        else:
            out_pos = (pvals <= pvals_sorted[threshold_ind]).astype(int)

    # for negative tail
    if alternative == 'two_sided':
        pvals = 1 - pvals
        pvals_sorted = np.sort(pvals)
        pvals_sorted = pvals_sorted / np.arange(1, 1 + pvals.size) * pvals.size
        threshold_ind = np.where( pvals_sorted > q)[0]
        if len(threshold_ind) == 0:
            out_neg = np.ones_like(pvals)
        else:
            threshold_ind = threshold_ind.min() - 1
            if threshold_ind < 0:
                out_neg = np.zeros_like(pvals)
            else:
                out_neg = (pvals <= pvals_sorted[threshold_ind]).astype(int)
        # merge two sides
        out = out_pos + out_neg
    else:
        out = out_pos
    return out


def vectorize_FC(frame):
    frame = np.triu(frame) + np.tril(np.nan* frame)
    frame_flat = np.matrix.flatten( frame )
    frame_flat = np.delete( frame_flat, np.isnan(frame_flat) )
    return frame_flat


def de_vectorize_FC(FC_vec, N):
    FC_vec = FC_vec.reshape(-1)

    if FC_vec.size == N * (N-1) / 2:
        FC_vec.astype(float)
        FC = np.empty([N, N])
        for i in range(N):
            nans = np.zeros([1, i + 1])
            
            vals = FC_vec[0: N - i - 1].reshape(1, -1)
            FC_vec = np.delete(FC_vec, np.s_[:N - i - 1])

            FC[i, :] = np.hstack((nans, vals))
        # mirror FC
        FC = FC + FC.transpose()
        np.fill_diagonal(FC, np.nan)
        return FC
    else:
        print('Number of electrodes mismatch while de-vectorizing FC!!!')