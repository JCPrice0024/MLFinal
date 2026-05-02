import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



jobs_df = pd.read_csv('fake_job_postings.csv')

real_or_fake_jobs_arr = np.array(jobs_df.get("fraudulent"))
_, counts = np.unique(real_or_fake_jobs_arr, return_counts=True)


labels = ['Legitimate', 'Fraudulent']


fig, ax = plt.subplots()
bar_container = ax.bar(labels, counts)
ax.set(title='Real Postings vs Fake Postings')
ax.bar_label(bar_container, fmt='{:,.0f}')

plt.show()
plt.close()

nullable_features = np.array([])
null_count = np.array([])

for col in jobs_df:
    count = jobs_df[col].isnull().sum()
    if count > 1:
        null_count = np.append(null_count, count)
        nullable_features = np.append(nullable_features, col)
fig, ax = plt.subplots()

hbars = ax.barh(nullable_features, null_count, align='center')
ax.set_title('Features With Null Values')


plt.show()
plt.close()

legitimate_jobs = jobs_df.loc[jobs_df['fraudulent'] == 0]
fraudulent_jobs = jobs_df.loc[jobs_df['fraudulent'] == 1]

legit_null_percent = np.array([])
fraud_null_percent = np.array([])

for col in nullable_features:
    total_legit_count: int = len(legitimate_jobs[col])
    legit_count: int = legitimate_jobs[col].isnull().sum()
    total_fraud_count: int = len(fraudulent_jobs[col])
    fraud_count: int = fraudulent_jobs[col].isnull().sum()
    
    legit_null_percent = np.append(legit_null_percent, (legit_count/total_legit_count)*100)
    fraud_null_percent = np.append(fraud_null_percent, (fraud_count/total_fraud_count)*100)



x = np.arange(len(nullable_features))
width = 0.4
multiplier = 0

fig, ax = plt.subplots(figsize=(12, 5))


ax.bar(x-0.2, legit_null_percent, width)
ax.bar(x+0.2, fraud_null_percent, width)

ax.set_ylabel('Percentage')
ax.set_title('Null Rate Per Feature by Class')
ax.set_xticks(x)
ax.set_xticklabels(nullable_features)
ax.legend(['Legitimate', 'Fraudulent'], loc='upper left', ncols=2)
plt.show()


long_text_features = np.array(['description', 'company_profile', 'requirements', 'benefits'])

legit_avg_lens = np.array([])
fraud_avg_lens = np.array([])
for col in long_text_features:
    legit_non_null = legitimate_jobs[legitimate_jobs[col].notnull()]
    fraud_non_null = fraudulent_jobs[fraudulent_jobs[col].notnull()]

    legit_avg_len = legit_non_null[col].str.len().mean()
    fraud_avg_len = fraud_non_null[col].str.len().mean()

    legit_avg_lens = np.append(legit_avg_lens, legit_avg_len)
    fraud_avg_lens = np.append(fraud_avg_lens, fraud_avg_len)


x = np.arange(len(long_text_features))
width = 0.4

fig, ax = plt.subplots(figsize=(12, 5))


ax.bar(x-0.2, legit_avg_lens, width)
ax.bar(x+0.2, fraud_avg_lens, width)

ax.set_ylabel('Avg Text Length')
ax.set_title('Average Text Lengths Per Feature by Class')
ax.set_xticks(x)
ax.set_xticklabels(long_text_features)
ax.legend(['Legitimate', 'Fraudulent'], loc='upper left', ncols=2)
plt.show()