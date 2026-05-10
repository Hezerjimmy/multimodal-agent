from fastapi import FastAPI

app = FastAPI()


@app.get('/')
def root():
    return {
        'system': 'Maritime Multimodal Recognition Agent',
        'status': 'running'
    }


@app.post('/warning')
def warning(data: dict):

    return {
        'risk_level': 'HIGH',
        'message': 'Suspicious vessel behavior detected'
    }
