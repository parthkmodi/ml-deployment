import pytest
import json
from application import application

@pytest.fixture
def client():
    application.config['TESTING'] = True
    with application.test_client() as client:
        yield client

class TestFakeNewsDetector:    
    # Test data: (text, expected_label)
    TEST_CASES = [
        (
            "Scientists discover water on Mars, raising hopes for future colonization",
            "FAKE"
        ),
        (
            "Moon landing was faked by the government, new evidence suggests",
            "FAKE"
        ),
        (
            "New study shows that working out regularly improves mental health",
            "REAL"
        ),
        (
            "Amazon to open new headquarters in New York City, creating thousands of jobs",
            "REAL"
        ),
    ]

    def test_health_endpoint(self, client):
        """Test that health endpoint returns model status."""
        response = client.get('/')
        assert response.status_code == 200
        data = response.get_json()
        assert 'status' in data
        assert data['status'] == 'ok'
        assert 'model_loaded' in data
        print(f"✓ Health check: Model loaded = {data['model_loaded']}")

    @pytest.mark.parametrize("text,expected", TEST_CASES)
    def test_prediction(self, client, text, expected):
        response = client.post(
            '/predict',
            data=json.dumps({'message': text}),
            content_type='application/json'
        )
        assert response.status_code == 200
        data = response.get_json()
        assert 'label' in data
        
        label = data['label']
        assert label == expected