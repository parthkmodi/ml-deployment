# ML Deployment: Fake News Detector
Parth Modi

## Project Overview

This project demonstrates the deployment of a machine learning model as a web service using Flask. The application classifies news articles as either **FAKE** or **REAL** using a pretrained model.

## Testing

### 1. **Functional Testing**
- Created unit tests with pytest
- Tested 4 representative examples (2 fake news, 2 real news)

### 2. **Latency & Performance Testing**
- Conducted 100 API calls per test case
- Recorded timestamps and latency in CSV
- Generated boxplot to compare performance across test cases

## Performance Results

![Latency Boxplot](latency_boxplot.png)

*Results available in `latency_results.csv`*