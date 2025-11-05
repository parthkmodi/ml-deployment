import time
import csv
import requests
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Configuration
API_URL = "http://FakeNewsDetector-env.eba-se3afjpp.us-east-2.elasticbeanstalk.com/predict"
NUM_API_CALLS = 100

# Test cases 
TEST_CASES = [
    {
        "name": "Fake News 1",
        "text": "Scientists discover water on Mars, raising hopes for future colonization",
        "expected": "FAKE"
    },
    {
        "name": "Fake News 2",
        "text": "Moon landing was faked by the government, new evidence suggests",
        "expected": "FAKE"
    },
    {
        "name": "Real News 1",
        "text": "New study shows that working out regularly improves mental health",
        "expected": "REAL"
    },
    {
        "name": "Real News 2",
        "text": "Amazon to open new headquarters in New York City, creating thousands of jobs",
        "expected": "REAL"
    },
]

def run_latency_tests():
    """Run latency tests and record results to CSV."""
    
    latency_results = {}
    csv_filename = "latency_results.csv"
    
    with open(csv_filename, 'w', newline='') as csvfile:
        fieldnames = ['test', 'api_call_iteration', 'timestamp', 'latency_ms', 'prediction']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for test_case in TEST_CASES:
            test_name = test_case['name']
            test_text = test_case['text']
            latencies = []
            
            for api_call_iteration in range(1, NUM_API_CALLS + 1):
                try:
                    start_time = time.time()
                    timestamp = datetime.now().isoformat()

                    # API request
                    response = requests.post(
                        API_URL,
                        json={"message": test_text},
                        timeout=10
                    )
                    
                    end_time = time.time()
                    latency_ms = (end_time - start_time) * 1000
                    latencies.append(latency_ms)
                
                    prediction = ""
                    if response.status_code == 200:
                        data = response.json()
                        prediction = data.get('label', 'N/A')
                    
                    # Write to CSV
                    writer.writerow({
                        'test': test_name,
                        'api_call_iteration': api_call_iteration,
                        'timestamp': timestamp,
                        'latency_ms': f"{latency_ms:.2f}",
                        'prediction': prediction
                    })                
                except Exception as e:
                    print(f"Call {api_call_iteration} failed: {e}")
                    writer.writerow({
                        'test': test_name,
                        'api_call_iteration': api_call_iteration,
                        'timestamp': datetime.now().isoformat(),
                        'latency_ms': 'err',
                        'prediction': 'err'
                    })

            latency_results[test_name] = latencies
    return latency_results

def generate_boxplot(latency_results):
    """Generate a boxplot visualization of latency results."""
    
    fig, ax = plt.subplots(figsize=(12, 6))
    test_names = list(latency_results.keys())
    latencies_list = [latency_results[name] for name in test_names]

    # Create boxplot
    bp = ax.boxplot(latencies_list, labels=test_names, patch_artist=True)
    
    # Customize colors
    colors = ["#DD7C7C", "#FC6E4B", "#2CBEB4", "#67BED2"]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    # Customize plot
    ax.set_ylabel('Latency (ms)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Test Case', fontsize=12, fontweight='bold')
    ax.set_title('API Latency Performance for 100 API calls', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    means = [np.mean(latencies) for latencies in latencies_list]
    ax.scatter(range(1, len(test_names) + 1), means, color='red', s=100, zorder=3, label='Mean', marker='D')
    
    ax.legend()
    
    # Save figure
    plt.tight_layout()
    plt.savefig('latency_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    print(f"Beginning latency tests")
    print(f"Running {NUM_API_CALLS} API calls per test case\n")
    
    latencies = run_latency_tests()
    generate_boxplot(latencies)
    
    print("\n✓ Latency testing done. Results saved to 'latency_results.csv' and 'latency_boxplot.png'")