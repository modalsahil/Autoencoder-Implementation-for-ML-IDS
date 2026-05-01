import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures, MinMaxScaler
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
from sklearn.metrics import recall_score, confusion_matrix, matthews_corrcoef, f1_score, roc_auc_score, roc_curve
#import matplotlib.pyplot as plt
from statistics import mean


COLUMNS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot",
          "num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations",
          "num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count",
          "serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate",
          "dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
          "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
          "label","difficulty_level"]

print(os.getcwd())

df_train = pd.read_csv("/home/sahil/Capstone/KDDTrain+.txt", names=COLUMNS)
df_test = pd.read_csv("/home/sahil/Capstone/KDDTest+.txt", names=COLUMNS)


#NSL-KDD PREPROCESSING: HOT-ONE ENCODING CATEGORICAL FEATURES

df_train.fillna(df_train.mean(numeric_only=True), inplace=True)
df_train = df_train.drop_duplicates()

df_test.fillna(df_train.mean(numeric_only=True), inplace=True)
df_test = df_test.drop_duplicates()

categorical_cols = ["protocol_type", "service", "flag"]

# get_dummies() hot one encodes the cateogirical collums
df_train = pd.get_dummies(df_train, columns=categorical_cols)
df_test = pd.get_dummies(df_test, columns=categorical_cols)

df_train, df_test = df_train.align(df_test, join='left', axis=1, fill_value=0)


#NSL-KDD PREPROCESSING: MULTI CLASS MAPPING 'LABEL' FEATURE

attack_map = {
    'normal': 'normal',
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS', 'smurf': 'DoS',
    'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS', 'processtable': 'DoS', 'udpstorm': 'DoS',
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe', 'satan': 'Probe', 'mscan': 'Probe', 'saint': 'Probe',
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L', 'multihop': 'R2L', 'phf': 'R2L',
    'spy': 'R2L', 'warezclient': 'R2L', 'warezmaster': 'R2L', 'sendmail': 'R2L', 'named': 'R2L',
    'snmpgetattack': 'R2L', 'snmpguess': 'R2L', 'xlock': 'R2L', 'xsnoop': 'R2L', 'worm': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R', 'rootkit': 'U2R', 'httptunnel': 'U2R',
    'ps': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R'
}

df_train["label"] = df_train["label"].map(attack_map)
df_test["label"] = df_test["label"].map(attack_map)

df_train_attack_cols = df_train["label"]
df_test_attack_cols = df_test["label"]

#NSL-KDD PREPROCESSING: NUMERICAL PROCESSING

cols_to_scale=["duration", "src_bytes", "dst_bytes"]

# get every feature suffixed with count
count_cols = [col for col in df_train.columns if "count" in col.lower()]
cols_to_scale += count_cols

#remove statistical outliers
for col in cols_to_scale:
    q1 = df_train[col].quantile(0.25)
    q3 = df_train[col].quantile(0.75)
    iqr = q3 - q1
    
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

scaler = MinMaxScaler()
df_train[cols_to_scale] = scaler.fit_transform(df_train[cols_to_scale])
df_test[cols_to_scale] = scaler.transform(df_test[cols_to_scale])


#the column we are checking
y_train = df_train["label"]
y_test = df_test["label"]

x_train = df_train.drop(["label", "difficulty_level"], axis=1)
x_test = df_test.drop(["label", "difficulty_level"], axis=1)

#this df to train model
x_train_normal = x_train[y_train == "normal"]

x_train_normal, x_val_normal = train_test_split(
    x_train_normal,
    test_size=0.1,
    random_state=42
)


df_results = [] 
df_results = pd.DataFrame(df_results)


#MODEL IMPLMENTATION: Model Setup

def build_model(input_dim, hid_dims, latent_dim):
    #encoder
    inputs = layers.Input(shape=(input_dim,))
    x = inputs

    for h in hid_dims:
        x = layers.Dense(h, activation='relu')(x)

    latent = layers.Dense(latent_dim, activation='relu')(x)
    
    #decoder
    x = latent
    for h in reversed(hid_dims):
        x = layers.Dense(h, activation='relu')(x)

    outputs = layers.Dense(input_dim, activation='linear')(x)

    # Full model
    autoencoder = Model(inputs, outputs)

    return autoencoder


#MODEL IMPLMENTATION: Run 20 tests

#20 tests
for i in range(20):

    #model test for (5,64) model configuration
    input_dim = 122
    hid_dims = [64, 32]
    latent_dim = 3
    
    model = build_model(input_dim, hid_dims, latent_dim)
    model.summary()
    
    model.compile(
        optimizer='adam',
        loss='mse'
    )
    
    #validation split
    x_train_split, x_val, y_train_split, y_val = train_test_split(
        x_train, y_train, test_size=0.1, random_state=42
    )
    
    history = model.fit(
        x_train_normal,
        x_train_normal,
        epochs=100, #same as Song 
        batch_size=512,
        validation_split=0.1,
        shuffle=True
    )
    
    #test against attack dataset
    recons = model.predict(x_test)
    errors = np.mean((x_test - recons) ** 2, axis=1)
    
    val_recon = model.predict(x_val)
    val_errors = np.mean((x_val - val_recon)**2, axis=1)
    
    y_val_binary = (y_val != "normal").astype(int)
    
    
    best_thresh = None
    best_f1 = -1
    

    #find best threshold via validation error score that maximizes f1
    for t in np.arange(val_errors.min(), val_errors.max(), 0.001):
        y_pred = (val_errors > t).astype(int)
    
        score = f1_score(y_val_binary, y_pred)
    
        if score > best_f1:
            best_f1 = score
            best_thresh = t
    
    print("Best Threshold:", best_thresh)
    
    #EVALUTION: Metric gathering
    
    #real and predicted data
    y_true = (y_test != "normal").astype(int)
    y_pred = (errors > best_thresh).astype(int) 
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    tpr = tp / (tp + fn)
    fpr = fp / (fp + tn)
    
    accuracy = (tp + tn) / (tp + fp + tn + fn)
    
    print("Accuracy:", accuracy)
    
    print("TPR:", tpr)
    print("FPR:", fpr)
    
    f1 = f1_score(y_true, y_pred)
    
    print("F1 Score:", f1)
    
    
    
    print("Normal mean error:", np.mean(errors[y_test == "normal"]))
    print("Attack mean error:", np.mean(errors[y_test != "normal"]))
    
    #MCC calculation
    mcc = matthews_corrcoef(y_true, y_pred)
    print("MCC:", mcc)
    
    #auc of roc scores
    y_scores = errors
    auc = roc_auc_score(y_true, y_scores)
    
    print("AUC:", auc)
    
    results = {"threshhold": best_thresh,
               "tpr": tpr,
               "fpr": fpr,
               "mcc": mcc,
               "f1": f1,
               "accuracy": accuracy,
        }
    print(results)
    s = pd.Series(results)
    print(s)
    df_results = pd.concat([df_results, s.to_frame().T], ignore_index=True)
    
print(df_results)



#print 20 run average stats
thresh_mean = np.mean(df_results["threshhold"])
print("Threshold:", thresh_mean)

accuracy_mean = np.mean(df_results["accuracy"])
print("Accuracy:", accuracy_mean)

tpr_mean = np.mean(df_results["tpr"])
print("TPR:", tpr_mean)

fpr_mean = np.mean(df_results["fpr"])
print("FPR:", fpr_mean)

mcc_mean = np.mean(df_results["mcc"])
print("MCC:", mcc_mean)

f1_mean = np.mean(df_results["f1"])
print("F1:", f1_mean)
