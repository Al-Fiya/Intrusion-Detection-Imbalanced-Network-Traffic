
# Importing Required Libraries

import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder

# Define NSL-KDD Dataset Column Names

column_names = """
duration
protocol_type
service
flag
src_bytes
dst_bytes
land
wrong_fragment
urgent
hot
num_failed_logins
logged_in
num_compromised
root_shell
su_attempted
num_root
num_file_creations
num_shells
num_access_files
num_outbound_cmds
is_host_login
is_guest_login
count
srv_count
serror_rate
srv_serror_rate
rerror_rate
srv_rerror_rate
same_srv_rate
diff_srv_rate
srv_diff_host_rate
dst_host_count
dst_host_srv_count
dst_host_same_srv_rate
dst_host_diff_srv_rate
dst_host_same_src_port_rate
dst_host_srv_diff_host_rate
dst_host_serror_rate
dst_host_srv_serror_rate
dst_host_rerror_rate
dst_host_srv_rerror_rate
class
diff
""".strip().splitlines()


# Load and Prepare the Dataset

df = pd.read_csv("KDDTrain+.txt", header=None)

# Assign column names to the dataset
df.columns = column_names

# Remove the difficulty level column
df.drop(columns=["diff"], inplace=True)


# Encode Categorical Features

categorical_columns = [
    "protocol_type",
    "service",
    "flag"
]

# Create and save a separate encoder for each feature
for column in categorical_columns:

    encoder = LabelEncoder()

    df[column] = encoder.fit_transform(df[column])

    with open(f"{column}_encoder.pickle", "wb") as file:
        pickle.dump(encoder, file)


# Convert Attack Labels into Five Classes

# Class 0: Normal traffic
# Class 1: Denial of Service (DoS)
# Class 2: Probe attacks
# Class 3: Remote to Local (R2L) attacks
# Class 4: User to Root (U2R) attacks

class_mapping = {
    "normal": 0,

    "neptune": 1,
    "back": 1,
    "land": 1,
    "pod": 1,
    "smurf": 1,
    "teardrop": 1,
    "mailbomb": 1,
    "apache2": 1,
    "processtable": 1,
    "udpstorm": 1,
    "worm": 1,

    "ipsweep": 2,
    "nmap": 2,
    "portsweep": 2,
    "satan": 2,
    "mscan": 2,
    "saint": 2,

    "ftp_write": 3,
    "guess_passwd": 3,
    "imap": 3,
    "multihop": 3,
    "phf": 3,
    "spy": 3,
    "warezclient": 3,
    "warezmaster": 3,
    "sendmail": 3,
    "named": 3,
    "snmpgetattack": 3,
    "snmpguess": 3,
    "xlock": 3,
    "xsnoop": 3,
    "httptunnel": 3,

    "buffer_overflow": 4,
    "loadmodule": 4,
    "perl": 4,
    "rootkit": 4,
    "ps": 4,
    "sqlattack": 4,
    "xterm": 4
}

# Convert individual attack names into their corresponding classes
df["class"] = df["class"].map(class_mapping)

if df["class"].isna().any():
    raise ValueError("Some attack labels are missing from the class mapping.")

df["class"] = df["class"].astype(int)


# Prepare the Final Dataset

# Use 'label' as the target column for compatibility with DSSTE
df.rename(columns={"class": "label"}, inplace=True)

# Saving the processed dataset
df.to_csv("final_dataset.csv", index=False)
