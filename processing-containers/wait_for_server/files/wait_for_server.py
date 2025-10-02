import time
import socket
import sys

def wait_for_server(host="flower-server", port=8080, timeout=900):
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection((host, port), timeout=5):
                print("[SUCCESS] Verbindung zum Server erfolgreich hergestellt.")
                return
        except (ConnectionRefusedError, socket.timeout, socket.gaierror) as e:
            print(f"[WARN] Noch kein Zugriff auf Server: {e}")
            time.sleep(2)
    raise TimeoutError("[ERROR] Verbindung zum Server konnte nicht innerhalb des Timeouts hergestellt werden.")

if __name__ == "__main__":
    # Optional: Host und Port aus sys.argv übernehmen
    host = sys.argv[1] if len(sys.argv) > 1 else "flower-server"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    wait_for_server(host, port)
