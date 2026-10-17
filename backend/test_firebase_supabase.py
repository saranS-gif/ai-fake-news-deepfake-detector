from pathlib import Path
import subprocess
import sys
import time
import requests

BACKEND_DIR = Path(__file__).resolve().parent

# Firebase Web API key
FIREBASE_API_KEY = "AIzaSyC7s9hkJcYNPV9tO312nTn_f4SASF1RCNM"

# Firebase test account
EMAIL = "mohamedthariq77777@gmail.com"
PASSWORD = "Thariq@123"

# FastAPI endpoint
FASTAPI_URL = "http://127.0.0.1:8000/api/auth/verify"
HEALTH_URL = "http://127.0.0.1:8000/api/health"

# Ensure FastAPI server is reachable; start it automatically if not running
server_process = None
try:
    requests.get(HEALTH_URL, timeout=1)
except requests.RequestException:
    print("FastAPI server not detected on http://127.0.0.1:8000. Starting server...")
    server_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BACKEND_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(12):
        time.sleep(1)
        try:
            if requests.get(HEALTH_URL, timeout=1).status_code == 200:
                print("FastAPI server started successfully.")
                break
        except requests.RequestException:
            pass



# --------------------------------------------------
# 1. Login to Firebase Authentication
# --------------------------------------------------

firebase_login_url = (
    "https://identitytoolkit.googleapis.com/v1/"
    f"accounts:signInWithPassword?key={FIREBASE_API_KEY}"
)

firebase_response = requests.post(
    firebase_login_url,
    json={
        "email": EMAIL,
        "password": PASSWORD,
        "returnSecureToken": True,
    },
)

print("\n========== FIREBASE LOGIN ==========")
print("Status:", firebase_response.status_code)

if firebase_response.status_code != 200:
    print("Firebase login failed:")
    print(firebase_response.json())
    raise SystemExit(1)

firebase_data = firebase_response.json()

id_token = firebase_data["idToken"]
firebase_uid = firebase_data["localId"]

print("Firebase login: SUCCESS")
print("Firebase UID:", firebase_uid)


# --------------------------------------------------
# 2. Send Firebase ID token to FastAPI
# --------------------------------------------------

fastapi_response = requests.post(
    FASTAPI_URL,
    json={
        "id_token": id_token
    },
)

print("\n========== FASTAPI VERIFICATION ==========")
print("Status:", fastapi_response.status_code)
print("Response:")

try:
    print(fastapi_response.json())
except Exception:
    print(fastapi_response.text)


if fastapi_response.status_code != 200:
    print("\nFastAPI verification FAILED.")
    raise SystemExit(1)


# --------------------------------------------------
# 3. Final result
# --------------------------------------------------

print("\n========================================")
print("FIREBASE -> FASTAPI TEST: SUCCESS")
print("========================================")
print("Firebase UID:", firebase_uid)
print("FastAPI response:", fastapi_response.json())

# Clean up spawned test server if started by this script
if server_process is not None:
    server_process.terminate()
    try:
        server_process.wait(timeout=2)
    except Exception:
        pass