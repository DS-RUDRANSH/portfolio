import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# 1. GENERATE SYNTHETIC NETWORK TRAFFIC DATA
# We are simulating 500 seconds of network traffic.
np.random.seed(42)
time_seconds = np.arange(500)
# Normal traffic: around 50-100 MBps
normal_traffic = np.random.normal(loc=75, scale=10, size=500)

# Inject Anomalies (Cyber Attacks / DDoS) at specific times
normal_traffic[150:160] += np.random.normal(loc=150, scale=20, size=10) # Huge spike
normal_traffic[350:355] -= 60 # Sudden drop (e.g., server crash / blackhole)

# Create a DataFrame
df = pd.DataFrame({'Time': time_seconds, 'Traffic_MBps': normal_traffic})

# 2. BUILD THE MACHINE LEARNING MODEL
# Isolation Forest is an Unsupervised Learning algorithm perfect for finding anomalies
model = IsolationForest(contamination=0.03, random_state=42) 
# Contamination=0.03 means we expect about 3% of the data to be anomalies
df['Anomaly'] = model.fit_predict(df[['Traffic_MBps']])

# 3. VISUALIZE THE RESULTS (Dark Command Center Theme)
plt.figure(figsize=(12, 5))
plt.style.use('dark_background')

# Plot normal traffic in Cyan
normal = df[df['Anomaly'] == 1]
plt.scatter(normal['Time'], normal['Traffic_MBps'], color='#38BDF8', label='Normal Traffic', alpha=0.6, s=20)

# Plot anomalies in Red (Threat detected)
anomalies = df[df['Anomaly'] == -1]
plt.scatter(anomalies['Time'], anomalies['Traffic_MBps'], color='#EF4444', label='Anomaly Detected', s=50, marker='X')

# Format the graph
plt.title('Network Traffic Anomaly Detection (Cyber Defense)', fontsize=14, fontfamily='monospace', color='#E2E8F0')
plt.xlabel('Time (Seconds)', fontfamily='monospace')
plt.ylabel('Traffic Volume (MB/s)', fontfamily='monospace')
plt.legend(loc='upper left')
plt.grid(color='#1E293B', linestyle='--', linewidth=0.5)

# Save the image to your computer
plt.savefig('anomaly_detection.png', dpi=300, bbox_inches='tight')
plt.show()

print("Project Complete. Image saved as anomaly_detection.png")