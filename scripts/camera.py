import threading
import time
import cv2


class LatestFrame:
    """Legge il flusso in un thread e tiene solo l'ultimo frame."""
    def __init__(self, src, backend=None):
        self.cap = cv2.VideoCapture(src) if backend is None else cv2.VideoCapture(src, backend)
        self.lock = threading.Lock()
        self.frame = None
        self.alive = self.cap.isOpened()
        self.running = True
        if self.alive:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                self.alive = False
                break
            with self.lock:
                self.frame = f

    def read(self):
        """Restituisce l'ultimo frame nuovo, oppure None se non ce n'è."""
        with self.lock:
            f, self.frame = self.frame, None
        return f

    def release(self):
        self.running = False
        self.cap.release()


class Camera:
    WIDTH = 640

    def __init__(self):
        self.frame = None

    def update_frame(self):
        """Ritorna True se è arrivato un frame nuovo, False altrimenti."""
        frame = self.cam.read()
        if frame is None:
            if not self.cam.alive:
                raise RuntimeError("Stream video interrotto")
            time.sleep(0.005)
            return False
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (self.WIDTH, int(self.WIDTH * h / w)))
        self.frame = cv2.flip(frame, 1)
        return True

    def release(self):
        self.cam.release()


class ComputerCamera(Camera):
    def __init__(self, index=0):
        super().__init__()
        self.cam = LatestFrame(index, cv2.CAP_DSHOW)
        if not self.cam.alive:
            raise RuntimeError("Impossibile aprire la webcam")


class OutsideCamera(Camera):
    def __init__(self, url="http://192.168.1.166:8080/video"):
        super().__init__()
        self.cam = LatestFrame(url)
        if not self.cam.alive:
            raise RuntimeError("Impossibile aprire lo stream del telefono")