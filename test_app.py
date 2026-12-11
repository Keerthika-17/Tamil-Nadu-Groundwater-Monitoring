from app import app

def test_routes():
    client = app.test_client()
    routes = [
        "/overview",
        "/district-analysis",
        "/monitoring-priorities",
        "/machine-learning",
        "/population-exposure",
    ]
    for route in routes:
        response = client.get(route)
        print(route, response.status_code)
        assert response.status_code == 200

if __name__ == "__main__":
    test_routes()
